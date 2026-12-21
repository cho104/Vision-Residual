#!/usr/bin/env python3
"""Ablation E Sidecar (GPUs 6-7): Qwen2.5-VL-3B-Instruct (Single-Pass Long vs Ours-Analytic)
launched on ports 8006-8007 without disturbing GPUs 0-5 vLLM servers, then cleans up HF cache.
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import yaml

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
CFG = yaml.safe_load(open("config.yaml"))
VENV_BIN = str(Path(sys.executable).parent)


def main():
    model_id = CFG["models"]["vlm_small"]
    log_dir = Path(CFG["paths"]["root"]) / "logs"
    procs = []
    for gpu_id, port in [(6, 18106), (7, 18107)]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        logf = open(log_dir / f"vllm_3b_gpu{gpu_id}.log", "w")
        p = subprocess.Popen(
            [
                f"{VENV_BIN}/vllm", "serve", model_id,
                "--port", str(port), "--host", "127.0.0.1",
                "--dtype", "bfloat16", "--enable-prefix-caching",
                "--gpu-memory-utilization", "0.80", "--max-model-len", "4096",
                "--limit-mm-per-prompt", '{"image":4}', "--disable-log-requests",
            ],
            env=env, stdout=logf, stderr=subprocess.STDOUT,
        )
        procs.append((p, logf))

    try:
        # Wait for health on 8006 & 8007
        deadline = time.time() + 240
        while time.time() < deadline:
            ok = True
            for port in (18106, 18107):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status != 200:
                            ok = False
                except Exception:
                    ok = False
            if ok:
                break
            time.sleep(2)
        else:
            raise RuntimeError("Qwen2.5-VL-3B vLLM servers failed to become ready.")

        out_dir = Path(CFG["paths"]["outputs_dir"]) / "phase2"
        for mode, fname in [("single_pass_long", "qwen3b_long.jsonl"), ("ours_analytic", "qwen3b_ours.jsonl")]:
            subprocess.run(
                [
                    f"{VENV_BIN}/python",
                    "scripts/04_residual_engine.py",
                    "--mode", mode,
                    "--output", str(out_dir / fname),
                    "--ports", "18106,18107",
                    "--vllm-model", model_id,
                    "--siglip-device", "cuda:6",
                ],
                check=True,
            )
    finally:
        for p, logf in procs:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
            logf.close()
        slug = "models--" + model_id.replace("/", "--")
        shutil.rmtree(Path.home() / ".cache/huggingface/hub" / slug, ignore_errors=True)
        print(f"Cleaned up HF cache for {model_id}.")


if __name__ == "__main__":
    main()
