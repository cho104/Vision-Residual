#!/usr/bin/env python3
"""Phase 3 Step 1: Generate 2,500 closed-loop layered trajectories (L1..L4)
across all 8 warm Qwen2.5-VL-7B vLLM servers.
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import yaml

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompts import build_reformat_layered_prompt
from src.vllm_client import VLLMPoolClient, build_vlm_messages, encode_path_base64

CFG = yaml.safe_load(open("config.yaml"))


def has_all_layers(text: str) -> bool:
    return all(h in text for h in ("L1_scene:", "L2_objects:", "L3_fine_details_OCR:", "L4_relations:"))


async def reformat_trajectories(raw_traj_path: Path, out_path: Path, ports: list[int]):
    rows = [json.loads(l) for l in open(raw_traj_path)]
    manifest = {r["sample_id"]: r for r in (json.loads(l) for l in open(Path(CFG["paths"]["phase3_train_dir"]) / "manifest_1000.jsonl"))}
    client = VLLMPoolClient(ports=ports, model_name=CFG["models"]["vlm_main"], max_concurrent_per_server=16)
    await client.wait_ready()

    reqs = []
    for r in rows:
        img_path = manifest[r["sample_id"]]["image_path"]
        b64 = encode_path_base64(img_path, max_side=768)
        reqs.append(build_vlm_messages(build_reformat_layered_prompt(r["caption"]), [b64]))

    print(f"[Phase 3] Reformatting {len(reqs)} closed-loop captions into L1-L4 orthogonal layers...")
    t0 = time.time()
    layered = await client.generate_batch(reqs, max_tokens=480, temperature=0.0)
    print(f"[Phase 3] Reformatting completed in {time.time()-t0:.1f}s.")

    valid = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r, lay in zip(rows, layered):
            if not has_all_layers(lay):
                continue
            r1 = r["rounds"][0]["caption"]
            if len(r1.split()) < 8:
                continue
            f.write(json.dumps({
                "sample_id": r["sample_id"],
                "image_path": manifest[r["sample_id"]]["image_path"],
                "round1_caption": r1,
                "chosen_layered": lay.strip(),
                "selected_round": r["selected_round"],
            }) + "\n")
            valid += 1
    print(f"[Phase 3] Saved {valid}/{len(rows)} valid layered trajectories -> {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-mode", default="ours_analytic")
    p.add_argument("--ports", default="18100,18101,18102,18103,18104,18105,18106,18107")
    args = p.parse_args()

    raw_out = Path(CFG["paths"]["outputs_dir"]) / "phase3" / "raw_teacher_1000.jsonl"
    final_out = Path(CFG["paths"]["outputs_dir"]) / "phase3" / "trajectories_1000.jsonl"

    if not raw_out.exists():
        cmd = [
            sys.executable,
            "scripts/04_residual_engine.py",
            "--mode", args.teacher_mode,
            "--manifest", str(Path(CFG["paths"]["phase3_train_dir"]) / "manifest_1000.jsonl"),
            "--features-dir", CFG["paths"]["phase3_features_dir"],
            "--output", str(raw_out),
            "--ports", args.ports,
            "--siglip-device", "cuda:0",
        ]
        subprocess.run(cmd, check=True)

    ports = [int(x) for x in args.ports.split(",")]
    asyncio.run(reformat_trajectories(raw_out, final_out, ports))


if __name__ == "__main__":
    main()
