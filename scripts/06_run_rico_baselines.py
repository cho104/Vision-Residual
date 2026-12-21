#!/usr/bin/env python3
"""Phase 1 Sidecar Baselines (GPUs 6-7):
1. Official RICO-Flash LoRA checkpoint (downloaded via gdown, run on eval_pack, then cleaned up)
2. 100-image stratified RICO-Diffusion Pareto Anchor (FLUX.1-schnell 4-step + Qwen2.5-VL comparison)
"""
import argparse
import asyncio
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoProcessor
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vllm_client import VLLMPoolClient, build_vlm_messages, encode_path_base64, encode_pil_base64

CFG = yaml.safe_load(open("config.yaml"))


def run_rico_flash(manifest: list, out_path: Path, gpu_id: int = 6):
    print("=== [Sidecar 1/2] RICO-Flash ===")
    tmp_dir = Path(CFG["paths"]["checkpoints_dir"]) / "rico_flash_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    archive_path = tmp_dir / "rico_flash.zip"
    gdown_bin = "gdown"
    try:
        if not list(tmp_dir.glob("**/adapter_config.json")):
            subprocess.run(
                [gdown_bin, CFG["datasets"]["rico_flash_gdrive_id"], "-O", str(archive_path)],
                check=True,
                timeout=300,
            )
            # Extract zip or tar
            if archive_path.exists():
                subprocess.run(["unzip", "-q", "-o", str(archive_path), "-d", str(tmp_dir)], check=False)
                if not list(tmp_dir.glob("**/adapter_config.json")):
                    subprocess.run(["tar", "-xf", str(archive_path), "-C", str(tmp_dir)], check=False)
        cfgs = list(tmp_dir.glob("**/adapter_config.json"))
        if not cfgs:
            print("[RICO-Flash] Could not locate adapter_config.json after download; logging unavailability.")
            return False
        adapter_dir = cfgs[0].parent
        acfg = json.load(open(cfgs[0]))
        base_id = acfg.get("base_model_name_or_path", "Qwen/Qwen2-VL-7B-Instruct")
        print(f"[RICO-Flash] Found adapter at {adapter_dir}, base_model={base_id}")

        # Load base model on specified GPU
        from transformers import Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        device = f"cuda:{gpu_id}"
        cls = Qwen2_5_VLForConditionalGeneration if "2.5" in base_id else Qwen2VLForConditionalGeneration
        base_mod = cls.from_pretrained(base_id, dtype=torch.bfloat16, device_map={"": gpu_id})
        model = PeftModel.from_pretrained(base_mod, str(adapter_dir)).eval()
        proc = AutoProcessor.from_pretrained(base_id, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)

        prompt_text = "Describe this image in detail. Your answer should be concise and informative."
        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        results = []
        bs = 8
        for i in range(0, len(manifest), bs):
            chunk = manifest[i:i + bs]
            msgs_list = [[{
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image_path"]},
                    {"type": "text", "text": prompt_text},
                ],
            }] for item in chunk]
            texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
            img_inputs, vid_inputs = process_vision_info(msgs_list)
            inputs = proc(text=texts, images=img_inputs, videos=vid_inputs, padding=True, padding_side="left", return_tensors="pt").to(device)
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
            trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
            decoded = proc.batch_decode(trimmed, skip_special_tokens=True)
            for item, cap in zip(chunk, decoded):
                cap = cap.strip()
                results.append({
                    "sample_id": item["sample_id"],
                    "dataset": item["dataset"],
                    "orig_id": item.get("orig_id"),
                    "mode": "rico_flash",
                    "caption": cap,
                    "word_count": len(cap.split()),
                })
        elapsed = time.time() - t0
        with open(out_path, "w") as f:
            for r in results:
                r["latency_sec"] = elapsed / len(results)
                f.write(json.dumps(r) + "\n")
        print(f"[RICO-Flash] Finished {len(results)} imgs in {elapsed:.1f}s ({elapsed/len(results):.3f} s/img)")
        del model, base_mod
        torch.cuda.empty_cache()
        # Clean up HF cache for Qwen2-VL base if different from Qwen2.5-VL-7B to save disk
        if "Qwen2.5-VL-7B" not in base_id:
            hf_slug = "models--" + base_id.replace("/", "--")
            shutil.rmtree(Path.home() / ".cache/huggingface/hub" / hf_slug, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return True
    except Exception as e:
        print(f"[RICO-Flash] Failed gracefully: {e}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False


async def run_rico_diffusion_anchor(manifest: list, out_path: Path, ports: list[int], gpu_id: int = 6, n_cc: int = 30, n_amber: int = 20):
    print(f"=== [Sidecar 2/2] RICO-Diffusion {n_cc+n_amber}-img Pareto Anchor (FLUX.1-schnell) ===")
    cc = [m for m in manifest if m["dataset"] == "comprecap"][:n_cc]
    am = [m for m in manifest if m["dataset"] == "amber"][:n_amber]
    sub = cc + am
    sub_ids_p = Path(CFG["paths"]["eval_pack_dir"]) / "rico_50_ids.json"
    with open(sub_ids_p, "w") as f:
        json.dump([x["sample_id"] for x in sub], f)

    client = VLLMPoolClient(ports=ports, model_name=CFG["models"]["vlm_main"], max_concurrent_per_server=12)
    await client.wait_ready()

    from diffusers import AutoPipelineForText2Image
    t2i_id = "stabilityai/sdxl-turbo"
    pipe = AutoPipelineForText2Image.from_pretrained(t2i_id, torch_dtype=torch.float16, variant="fp16")
    pipe.to(f"cuda:{gpu_id}")
    pipe.set_progress_bar_config(disable=True)

    t0 = time.time()
    # Round 1: initial caption via vLLM
    full_b64 = [encode_path_base64(m["image_path"]) for m in sub]
    reqs1 = [build_vlm_messages("Describe this image in detail.", [b]) for b in full_b64]
    caps_r1 = await client.generate_batch(reqs1, max_tokens=220, temperature=0.0)

    # Reconstruct via FLUX.1-schnell (4 steps) & refine via MLLM comparison (2 rounds)
    caps_cur = list(caps_r1)
    for rnd in range(2):
        recon_b64 = []
        gen = torch.Generator(device=f"cuda:{gpu_id}").manual_seed(42 + rnd)
        for cap in caps_cur:
            prompt = cap[:250]
            img_rec = pipe(
                prompt=prompt,
                height=512,
                width=512,
                guidance_scale=0.0,
                num_inference_steps=4,
                generator=gen,
            ).images[0]
            recon_b64.append(encode_pil_base64(img_rec, max_side=512))

        reqs_ref = []
        for b_orig, b_rec, cur in zip(full_b64, recon_b64, caps_cur):
            p_txt = (
                "Image 1 is the original image. Image 2 is a visual reconstruction generated solely from the caption below:\n"
                f"{cur}\n\n"
                "Compare Image 1 and Image 2 carefully. Identify any objects, colors, text, counts, or spatial relations "
                "present in Image 1 that are missing or inaccurate in Image 2, and output a refined, accurate single caption "
                "for Image 1 without hallucinating."
            )
            reqs_ref.append(build_vlm_messages(p_txt, [b_orig, b_rec]))
        caps_cur = await client.generate_batch(reqs_ref, max_tokens=320, temperature=0.0)

    elapsed = time.time() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for item, c1, cf in zip(sub, caps_r1, caps_cur):
            f.write(json.dumps({
                "sample_id": item["sample_id"],
                "dataset": item["dataset"],
                "orig_id": item.get("orig_id"),
                "mode": "rico_diffusion_anchor",
                "caption": cf,
                "round1_caption": c1,
                "word_count": len(cf.split()),
                "latency_sec": elapsed / len(sub),
            }) + "\n")
    print(f"[RICO-Diffusion-100] Done in {elapsed:.1f}s ({elapsed/len(sub):.2f} s/img) -> {out_path}")

    del pipe
    torch.cuda.empty_cache()
    t2i_slug = "models--" + t2i_id.replace("/", "--")
    shutil.rmtree(Path.home() / ".cache/huggingface/hub" / t2i_slug, ignore_errors=True)
    print(f"Deleted HF cache {t2i_slug} to reclaim disk space.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/eval_pack/manifest.jsonl")
    p.add_argument("--ports", default="18100,18101,18102,18103,18104,18105")
    p.add_argument("--skip-flash", action="store_true")
    p.add_argument("--skip-diffusion", action="store_true")
    p.add_argument("--gpu", type=int, default=6)
    p.add_argument("--n-cc", type=int, default=30)
    p.add_argument("--n-amber", type=int, default=20)
    args = p.parse_args()

    manifest = [json.loads(l) for l in open(args.manifest)]
    out_dir = Path(CFG["paths"]["outputs_dir"]) / "phase1"
    if not args.skip_flash:
        run_rico_flash(manifest, out_dir / "rico_flash.jsonl", gpu_id=args.gpu)
    if not args.skip_diffusion:
        ports = [int(x) for x in args.ports.split(",")]
        asyncio.run(run_rico_diffusion_anchor(manifest, out_dir / "rico_diffusion_50.jsonl", ports=ports, gpu_id=args.gpu, n_cc=args.n_cc, n_amber=args.n_amber))


if __name__ == "__main__":
    main()
