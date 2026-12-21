#!/usr/bin/env python3
"""Evaluate single-pass distilled Model #2 (LoRA SFT and LoRA DPO) across all 8 GPUs
on the canonical eval pack, logging wall-clock throughput (images/sec).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from peft import PeftModel
from qwen_vl_utils import process_vision_info
import torch
import torch.multiprocessing as mp
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompts import PROMPT_LAYERED_SINGLE_PASS

CFG = yaml.safe_load(open("config.yaml"))


def worker_eval(rank: int, world_size: int, manifest: list, adapter_dir: str, tmp_dir: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    base_id = CFG["models"]["vlm_main"]
    proc = AutoProcessor.from_pretrained(base_id, min_pixels=128 * 28 * 28, max_pixels=CFG["distill"]["max_pixels"])
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(base_id, dtype=torch.bfloat16, device_map={"": rank})
    model = PeftModel.from_pretrained(base, adapter_dir).eval()

    mine = manifest[rank::world_size]
    bs = 8
    out_rows = []
    t0 = time.time()
    for i in range(0, len(mine), bs):
        chunk = mine[i:i + bs]
        msgs_list = [[{
            "role": "user",
            "content": [
                {"type": "image", "image": item["image_path"]},
                {"type": "text", "text": PROMPT_LAYERED_SINGLE_PASS},
            ],
        }] for item in chunk]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        imgs, vids = process_vision_info(msgs_list)
        inp = proc(text=texts, images=imgs, videos=vids, padding=True, padding_side="left", return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=450, do_sample=False)
        trimmed = [g[len(x):] for x, g in zip(inp.input_ids, gen)]
        decs = proc.batch_decode(trimmed, skip_special_tokens=True)
        for item, cap in zip(chunk, decs):
            cap = cap.strip()
            out_rows.append({
                "sample_id": item["sample_id"],
                "dataset": item["dataset"],
                "orig_id": item.get("orig_id"),
                "caption": cap,
                "word_count": len(cap.split()),
            })
    elapsed = time.time() - t0
    with open(Path(tmp_dir) / f"rank_{rank}.json", "w") as f:
        json.dump({"elapsed": elapsed, "rows": out_rows}, f)


def run_one(adapter_dir: str, out_path: Path, mode_name: str, manifest: list):
    tmp_dir = Path(CFG["paths"]["outputs_dir"]) / "phase3" / f"tmp_{mode_name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    world_size = torch.cuda.device_count()
    t0 = time.time()
    mp.spawn(worker_eval, args=(world_size, manifest, adapter_dir, str(tmp_dir)), nprocs=world_size, join=True)
    wall = time.time() - t0
    all_rows = []
    for r in range(world_size):
        d = json.load(open(tmp_dir / f"rank_{r}.json"))
        all_rows.extend(d["rows"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in all_rows:
            row["mode"] = mode_name
            row["latency_sec"] = wall / len(all_rows)
            f.write(json.dumps(row) + "\n")
    print(f"[{mode_name}] {len(all_rows)} imgs in {wall:.1f}s ({len(all_rows)/wall:.2f} img/s) -> {out_path}")


def main():
    manifest = [json.loads(l) for l in open(Path(CFG["paths"]["eval_pack_dir"]) / "manifest_fast350.jsonl")]
    ckpts = Path(CFG["paths"]["checkpoints_dir"])
    out_dir = Path(CFG["paths"]["outputs_dir"]) / "phase3"
    run_one(str(ckpts / "model2_lora_sft"), out_dir / "model2_lora_sft.jsonl", "model2_lora_sft", manifest)


if __name__ == "__main__":
    main()
