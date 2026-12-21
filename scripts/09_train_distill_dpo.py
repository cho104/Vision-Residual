#!/usr/bin/env python3
"""Train Model #2 (Arm 3b): Single-Pass LoRA DPO on Qwen2.5-VL-7B-Instruct.
Chosen = Round-K layered caption, Rejected = Round-1 caption.
Single-copy 24 GB VRAM safeguard: reference logprobs computed via `with model.disable_adapter():`
with zero second model copy!

Launch:
  unset CUDA_VISIBLE_DEVICES
  torchrun --nproc_per_node=8 scripts/09_train_distill_dpo.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.pop("CUDA_VISIBLE_DEVICES", None)

from peft import PeftModel
from qwen_vl_utils import process_vision_info
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompts import PROMPT_LAYERED_SINGLE_PASS

CFG = yaml.safe_load(open("config.yaml"))


class DPODataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = [json.loads(l) for l in open(jsonl_path)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def make_dpo_collate(processor):
    def encode_side(batch, key: str):
        full_msgs, prompt_msgs = [], []
        for item in batch:
            pm = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image_path"]},
                    {"type": "text", "text": PROMPT_LAYERED_SINGLE_PASS},
                ],
            }]
            fm = pm + [{"role": "assistant", "content": [{"type": "text", "text": item[key]}]}]
            prompt_msgs.append(pm)
            full_msgs.append(fm)
        t_full = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in full_msgs]
        t_prompt = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompt_msgs]
        imgs, vids = process_vision_info(full_msgs)
        inp = processor(text=t_full, images=imgs, videos=vids, padding=True, return_tensors="pt")
        p_inp = processor(text=t_prompt, images=imgs, videos=vids, padding=True, return_tensors="pt")
        pad_id = processor.tokenizer.pad_token_id
        mask = (inp["input_ids"] != pad_id).clone()
        for i in range(len(batch)):
            p_len = int((p_inp["attention_mask"][i] == 1).sum().item())
            mask[i, :p_len] = False
        inp["resp_mask"] = mask
        return inp

    def collate_fn(batch):
        return {
            "chosen": encode_side(batch, "chosen_layered"),
            "rejected": encode_side(batch, "round1_caption"),
        }
    return collate_fn


def seq_logprobs(model, batch_side: dict) -> torch.Tensor:
    """Compute average per-token (or summed) response log-probability per sample."""
    resp_mask = batch_side["resp_mask"]
    fwd_args = {k: v for k, v in batch_side.items() if k != "resp_mask"}
    out = model(**fwd_args)
    logits = out.logits[:, :-1, :]
    targets = batch_side["input_ids"][:, 1:]
    m = resp_mask[:, 1:].float()
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = torch.gather(logp, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    # Length-normalized logp avoids length bias while remaining stable for DPO
    return (tok_logp * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    traj_path = Path(CFG["paths"]["outputs_dir"]) / "phase3" / "trajectories_2500.jsonl"
    sft_dir = Path(CFG["paths"]["checkpoints_dir"]) / "model2_lora_sft"
    out_dir = Path(CFG["paths"]["checkpoints_dir"]) / "model2_lora_dpo"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = DPODataset(str(traj_path))
    model_id = CFG["models"]["vlm_main"]
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=128 * 28 * 28, max_pixels=CFG["distill"]["max_pixels"]
    )
    processor.tokenizer.padding_side = "right"

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(device)
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Initialize DPO from LoRA SFT adapter (standard Instruct/SFT -> DPO recipe)
    peft_model = PeftModel.from_pretrained(base_model, str(sft_dir), is_trainable=True)
    if local_rank == 0:
        print(f"[LoRA DPO] Initialized from {sft_dir}; single-copy disable_adapter() ref pass active.")

    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else peft_model
    unwrapped = model.module if isinstance(model, DDP) else model

    sampler = DistributedSampler(ds, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        ds,
        batch_size=1,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=2,
        collate_fn=make_dpo_collate(processor),
        pin_memory=True,
    )

    epochs = CFG["distill"]["dpo_epochs"]
    beta = CFG["distill"]["dpo_beta"]
    grad_accum = 4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["distill"]["dpo_lr"], weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    t0 = time.time()
    history = []
    global_step = 0
    run_loss = run_margin = run_acc = 0.0
    n_b = 0

    for ep in range(1, epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        for step_idx, pair in enumerate(loader):
            chosen = {k: v.to(device, non_blocking=True) for k, v in pair["chosen"].items()}
            rejected = {k: v.to(device, non_blocking=True) for k, v in pair["rejected"].items()}

            # 1. Reference policy pass (single model copy, adapter disabled, no grad)
            with torch.no_grad(), unwrapped.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_c = seq_logprobs(unwrapped, chosen)
                ref_r = seq_logprobs(unwrapped, rejected)

            # 2. Active policy pass (LoRA enabled)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pi_c = seq_logprobs(model, chosen)
                pi_r = seq_logprobs(model, rejected)
                margin = (pi_c - ref_c) - (pi_r - ref_r)
                loss = -F.logsigmoid(beta * margin).mean()

            (loss / grad_accum).backward()
            run_loss += loss.item()
            run_margin += margin.mean().item()
            run_acc += (margin > 0).float().mean().item()
            n_b += 1

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if local_rank == 0 and global_step % 15 == 0:
                    rec = {
                        "step": global_step,
                        "loss": round(run_loss / n_b, 4),
                        "margin": round(run_margin / n_b, 4),
                        "acc": round(run_acc / n_b, 3),
                        "sec": round(time.time() - t0, 1),
                    }
                    history.append(rec)
                    print(f"[DPO] step={global_step}/{total_steps} loss={rec['loss']} margin={rec['margin']} acc={rec['acc']} ({rec['sec']}s)")

    if world_size > 1:
        dist.barrier()
    if local_rank == 0:
        unwrapped.save_pretrained(str(out_dir))
        processor.save_pretrained(str(out_dir))
        with open(out_dir / "train_history.json", "w") as f:
            json.dump(history, f, indent=2)
        print(f"[LoRA DPO] Saved adapter to {out_dir} in {time.time()-t0:.1f}s")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
