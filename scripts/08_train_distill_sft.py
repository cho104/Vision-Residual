#!/usr/bin/env python3
"""Train Model #2 (Arm 3a): Single-Pass Layered LoRA SFT on Qwen2.5-VL-7B-Instruct.
8-GPU DDP, BF16, gradient checkpointing, max_pixels=262144 (~512x512) -> <18 GB VRAM/GPU.

Launch:
  unset CUDA_VISIBLE_DEVICES
  torchrun --nproc_per_node=8 scripts/08_train_distill_sft.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.pop("CUDA_VISIBLE_DEVICES", None)

from peft import LoraConfig, get_peft_model
from qwen_vl_utils import process_vision_info
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompts import PROMPT_LAYERED_SINGLE_PASS

CFG = yaml.safe_load(open("config.yaml"))


class LayeredSFTDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = [json.loads(l) for l in open(jsonl_path)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def make_collate_fn(processor):
    def collate_fn(batch):
        full_msgs = []
        prompt_msgs = []
        for item in batch:
            pm = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image_path"]},
                    {"type": "text", "text": PROMPT_LAYERED_SINGLE_PASS},
                ],
            }]
            fm = pm + [{"role": "assistant", "content": [{"type": "text", "text": item["chosen_layered"]}]}]
            prompt_msgs.append(pm)
            full_msgs.append(fm)

        texts_full = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in full_msgs]
        texts_prompt = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompt_msgs]

        img_inputs, vid_inputs = process_vision_info(full_msgs)
        inputs = processor(
            text=texts_full,
            images=img_inputs,
            videos=vid_inputs,
            padding=True,
            return_tensors="pt",
        )
        # Compute prompt token lengths per sample (accounting for same visual tokens!)
        prompt_inputs = processor(
            text=texts_prompt,
            images=img_inputs,
            videos=vid_inputs,
            padding=True,
            return_tensors="pt",
        )
        pad_id = processor.tokenizer.pad_token_id
        labels = inputs["input_ids"].clone()
        labels[labels == pad_id] = -100
        for i in range(len(batch)):
            # Non-pad tokens in prompt_inputs[i]
            p_len = int((prompt_inputs["attention_mask"][i] == 1).sum().item())
            # Note: default padding_side is right, so prompt occupies indices [0:p_len]
            labels[i, :p_len] = -100
        inputs["labels"] = labels
        return inputs
    return collate_fn


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    traj_path = Path(CFG["paths"]["outputs_dir"]) / "phase3" / "trajectories_1000.jsonl"
    out_dir = Path(CFG["paths"]["checkpoints_dir"]) / "model2_lora_sft"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = LayeredSFTDataset(str(traj_path))
    if local_rank == 0:
        print(f"[LoRA SFT] Loaded {len(ds)} trajectories. World size={world_size}")

    model_id = CFG["models"]["vlm_main"]
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=128 * 28 * 28,
        max_pixels=CFG["distill"]["max_pixels"],
    )
    processor.tokenizer.padding_side = "right"

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(device)
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=CFG["distill"]["lora_r"],
        lora_alpha=CFG["distill"]["lora_alpha"],
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if local_rank == 0:
        model.print_trainable_parameters()

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    sampler = DistributedSampler(ds, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        ds,
        batch_size=1,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=2,
        collate_fn=make_collate_fn(processor),
        pin_memory=True,
    )

    epochs = CFG["distill"]["sft_epochs"]
    grad_accum = 4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["distill"]["sft_lr"], weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs) // grad_accum)

    def lr_lambda(step):
        warmup = max(5, int(0.05 * total_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_b = 0
        for step_idx, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            ep_loss += out.loss.item()
            n_b += 1

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if local_rank == 0 and global_step % 25 == 0:
                    print(f"[SFT] ep={ep} step={global_step}/{total_steps} loss={ep_loss/n_b:.4f} elapsed={time.time()-t0:.1f}s")

        if local_rank == 0:
            history.append({"epoch": ep, "avg_loss": round(ep_loss / max(1, n_b), 4), "elapsed_sec": round(time.time() - t0, 1)})
            print(f"[SFT] Epoch {ep} avg_loss={history[-1]['avg_loss']}")

    if world_size > 1:
        dist.barrier()
    if local_rank == 0:
        unwrapped = model.module if isinstance(model, DDP) else model
        unwrapped.save_pretrained(str(out_dir))
        processor.save_pretrained(str(out_dir))
        with open(out_dir / "train_history.json", "w") as f:
            json.dump(history, f, indent=2)
        print(f"[LoRA SFT] Saved adapter to {out_dir} in {time.time()-t0:.1f}s")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
