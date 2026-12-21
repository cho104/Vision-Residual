#!/usr/bin/env python3
"""One-Time 8-GPU Stage-1 Feature Store:
- FastSAM-s region proposals (NMS + area filtered, fallback 4x4 grid)
- DINOv2-Large last-layer CLS-to-patch saliency map weighting w_m
- SigLIP2-SO400M region embeddings (L2-normalized), full-image v0, and (for eval_pack) raw 6x6 patches
- Saves .npz per image for eval_pack & phase3_train, and .pt shards for DOCCI f_theta training.
"""
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoProcessor
from ultralytics import FastSAM
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.residual_math import split_sentences

CFG = yaml.safe_load(open("config.yaml"))


def box_iou_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-8)


def extract_dino_saliency(img: Image.Image, dino_proc, dino_mod, device: torch.device) -> np.ndarray:
    """Return [H, W] normalized saliency map in [0, 1] using DINOv2-Large CLS-to-patch attention."""
    w, h = img.size
    inp = dino_proc(images=img, return_tensors="pt").to(device)
    inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
    with torch.no_grad():
        out = dino_mod(**inp, output_attentions=True)
    # Last layer attn: [1, heads, 1+N_p, 1+N_p]
    attn = out.attentions[-1][0, :, 0, 1:].mean(dim=0).float()  # [N_p]
    n_p = attn.shape[0]
    side = int(round(n_p ** 0.5))
    attn_map = attn.reshape(1, 1, side, side)
    sal = F.interpolate(attn_map, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    sal = sal.cpu().numpy()
    smin, smax = float(sal.min()), float(sal.max())
    if smax > smin + 1e-8:
        sal = (sal - smin) / (smax - smin)
    else:
        sal = np.ones((h, w), dtype=np.float32) * 0.5
    return sal.astype(np.float32)


def get_regions_and_saliency(
    img: Image.Image,
    fastsam: FastSAM,
    sal_map: np.ndarray,
    device_str: str,
    max_regions: int = 24,
    min_area: float = 0.005,
    max_area: float = 0.65,
    nms_iou: float = 0.55,
):
    """Return normalized [M, 4] bboxes (xyxy in [0,1]), [M] saliency weights, and PIL crops."""
    w, h = img.size
    res = fastsam(img, device=device_str, retina_masks=False, imgsz=640, conf=0.35, iou=0.7, verbose=False)
    candidates = []
    if len(res) > 0 and res[0].boxes is not None and len(res[0].boxes) > 0:
        xyxy = res[0].boxes.xyxy.cpu().numpy()
        confs = res[0].boxes.conf.cpu().numpy() if res[0].boxes.conf is not None else np.ones(len(xyxy))
        order = np.argsort(-confs)
        img_area = float(w * h)
        kept_norm_boxes = []
        for idx in order:
            x1, y1, x2, y2 = xyxy[idx]
            x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
            x2, y2 = min(float(w), float(x2)), min(float(h), float(y2))
            if x2 <= x1 + 8 or y2 <= y1 + 8:
                continue
            area_frac = ((x2 - x1) * (y2 - y1)) / img_area
            if area_frac < min_area or area_frac > max_area:
                continue
            nbox = np.array([x1 / w, y1 / h, x2 / w, y2 / h], dtype=np.float32)
            if kept_norm_boxes:
                ious = box_iou_np(nbox, np.stack(kept_norm_boxes))
                if ious.max() > nms_iou:
                    continue
            kept_norm_boxes.append(nbox)
            # Mean saliency inside box (boost slightly by peak saliency so small salient objects survive)
            ix1, iy1, ix2, iy2 = int(x1), int(y1), max(int(x1) + 1, int(x2)), max(int(y1) + 1, int(y2))
            patch_sal = sal_map[iy1:iy2, ix1:ix2]
            sal_score = float(0.6 * patch_sal.mean() + 0.4 * np.percentile(patch_sal, 90))
            candidates.append((nbox, sal_score, (ix1, iy1, ix2, iy2)))

    # Fallback / supplement with 3x3 grid tiles if too few regions
    if len(candidates) < 4:
        for gy in range(3):
            for gx in range(3):
                nx1, ny1 = gx / 3.0, gy / 3.0
                nx2, ny2 = (gx + 1) / 3.0, (gy + 1) / 3.0
                nbox = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
                ix1, iy1 = int(nx1 * w), int(ny1 * h)
                ix2, iy2 = int(nx2 * w), int(ny2 * h)
                patch_sal = sal_map[iy1:iy2, ix1:ix2]
                sal_score = float(patch_sal.mean())
                candidates.append((nbox, sal_score, (ix1, iy1, ix2, iy2)))

    # Rank by saliency & take top max_regions
    candidates.sort(key=lambda x: -x[1])
    candidates = candidates[:max_regions]

    bboxes = np.stack([c[0] for c in candidates], axis=0).astype(np.float32)
    saliency = np.array([c[1] for c in candidates], dtype=np.float32)
    # Pad crop slightly (8%) for clean semantic context around object boundaries
    crops = []
    for _, _, (ix1, iy1, ix2, iy2) in candidates:
        pw = int(0.08 * (ix2 - ix1))
        ph = int(0.08 * (iy2 - iy1))
        cx1, cy1 = max(0, ix1 - pw), max(0, iy1 - ph)
        cx2, cy2 = min(w, ix2 + pw), min(h, iy2 + ph)
        crops.append(img.crop((cx1, cy1, cx2, cy2)))
    return bboxes, saliency, crops


def get_raw_grid_crops(img: Image.Image, grid_size: int = 6):
    w, h = img.size
    bboxes = []
    crops = []
    for gy in range(grid_size):
        for gx in range(grid_size):
            nx1, ny1 = gx / grid_size, gy / grid_size
            nx2, ny2 = (gx + 1) / grid_size, (gy + 1) / grid_size
            bboxes.append([nx1, ny1, nx2, ny2])
            crops.append(img.crop((int(nx1 * w), int(ny1 * h), int(nx2 * w), int(ny2 * h))))
    return np.array(bboxes, dtype=np.float32), crops


def encode_images_siglip(pils: list[Image.Image], sig_proc, sig_mod, device: torch.device, batch_size: int = 32) -> np.ndarray:
    feats = []
    with torch.no_grad():
        for i in range(0, len(pils), batch_size):
            chunk = pils[i:i + batch_size]
            inp = sig_proc(images=chunk, return_tensors="pt").to(device)
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            emb = sig_mod.get_image_features(**inp).float()
            emb = F.normalize(emb, dim=-1)
            feats.append(emb.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float16)


def encode_texts_siglip(texts: list[str], sig_proc, sig_mod, device: torch.device, batch_size: int = 64) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, 1152), dtype=torch.float16)
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            inp = sig_proc(text=chunk, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
            emb = sig_mod.get_text_features(**inp).float()
            emb = F.normalize(emb, dim=-1)
            feats.append(emb.cpu().to(torch.float16))
    return torch.cat(feats, dim=0)


def worker_fn(rank: int, world_size: int, eval_items: list, p3_items: list, docci_jobs: list):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dev_str = f"cuda:{rank}"

    fastsam = FastSAM(str(Path(CFG["paths"]["cache_dir"]) / "FastSAM-s.pt"))
    dino_proc = AutoImageProcessor.from_pretrained(CFG["models"]["dino"])
    dino_mod = AutoModel.from_pretrained(
        CFG["models"]["dino"], attn_implementation="eager", dtype=torch.bfloat16
    ).to(device).eval()
    sig_proc = AutoProcessor.from_pretrained(CFG["models"]["siglip"])
    sig_mod = AutoModel.from_pretrained(CFG["models"]["siglip"], dtype=torch.bfloat16).to(device).eval()

    if rank == 0:
        calib = {
            "logit_scale": float(sig_mod.logit_scale.exp().item()),
            "logit_bias": float(sig_mod.logit_bias.item()),
            "embed_dim": int(sig_mod.config.text_config.hidden_size),
        }
        with open(Path(CFG["paths"]["cache_dir"]) / "siglip_calib.json", "w") as f:
            json.dump(calib, f, indent=2)
        print(f"[Worker 0] Saved siglip_calib.json: {calib}")

    t0 = time.time()

    # 1. Eval pack (+ raw grid patches for Ablation A1)
    eval_feat_dir = Path(CFG["paths"]["eval_features_dir"])
    my_eval = eval_items[rank::world_size]
    for idx, item in enumerate(my_eval):
        out_p = eval_feat_dir / f"{item['sample_id']}.npz"
        if out_p.exists():
            continue
        with Image.open(item["image_path"]) as im:
            img = im.convert("RGB")
        sal_map = extract_dino_saliency(img, dino_proc, dino_mod, device)
        bboxes, saliency, crops = get_regions_and_saliency(
            img, fastsam, sal_map, dev_str,
            max_regions=CFG["stage1"]["max_regions"],
            min_area=CFG["stage1"]["min_area_frac"],
            max_area=CFG["stage1"]["max_area_frac"],
            nms_iou=CFG["stage1"]["nms_iou"],
        )
        raw_bboxes, raw_crops = get_raw_grid_crops(img, grid_size=CFG["stage1"]["raw_grid_size"])
        all_pils = [img] + crops + raw_crops
        embs = encode_images_siglip(all_pils, sig_proc, sig_mod, device)
        n_reg = len(crops)
        np.savez_compressed(
            out_p,
            full_emb=embs[0],
            reg_embs=embs[1:1 + n_reg],
            bboxes=bboxes,
            saliency=saliency,
            raw_embs=embs[1 + n_reg:],
            raw_bboxes=raw_bboxes,
        )
    if rank == 0:
        print(f"[Worker 0] Eval pack extraction finished ({len(my_eval)} imgs/gpu) in {time.time()-t0:.1f}s")

    # 2. Phase 3 training images (regions only, skip raw 6x6 grid)
    p3_feat_dir = Path(CFG["paths"]["phase3_features_dir"])
    my_p3 = p3_items[rank::world_size]
    for item in my_p3:
        out_p = p3_feat_dir / f"{item['sample_id']}.npz"
        if out_p.exists():
            continue
        with Image.open(item["image_path"]) as im:
            img = im.convert("RGB")
        sal_map = extract_dino_saliency(img, dino_proc, dino_mod, device)
        bboxes, saliency, crops = get_regions_and_saliency(
            img, fastsam, sal_map, dev_str,
            max_regions=CFG["stage1"]["max_regions"],
            min_area=CFG["stage1"]["min_area_frac"],
            max_area=CFG["stage1"]["max_area_frac"],
            nms_iou=CFG["stage1"]["nms_iou"],
        )
        embs = encode_images_siglip([img] + crops, sig_proc, sig_mod, device)
        np.savez_compressed(
            out_p,
            full_emb=embs[0],
            reg_embs=embs[1:],
            bboxes=bboxes,
            saliency=saliency,
        )
    if rank == 0:
        print(f"[Worker 0] Phase 3 extraction finished in {time.time()-t0:.1f}s")

    # 3. f_theta training shards from DOCCI parquets (disjoint from Phase 3)
    ft_dir = Path(CFG["paths"]["ftheta_features_dir"])
    my_jobs = docci_jobs[rank::world_size]
    shard_samples = []
    shard_idx = 0
    # Group jobs by parquet path for fast sequential IO
    jobs_by_pq = {}
    for pq_path, rg, row_idx in my_jobs:
        jobs_by_pq.setdefault(pq_path, {}).setdefault(rg, set()).add(row_idx)

    for pq_path, rg_map in jobs_by_pq.items():
        pf = pq.ParquetFile(pq_path)
        for rg, wanted_rows in rg_map.items():
            tbl = pf.read_row_group(rg)
            cols = tbl.to_pydict()
            for r in wanted_rows:
                ans = cols["answer"][r] or ""
                sents = split_sentences(ans)
                if len(sents) < 3:
                    continue
                img_dict = cols["image"][r]
                img_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else None
                if img_bytes is None:
                    continue
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                # Resize large images once before DINO/FastSAM
                w, h = img.size
                if max(w, h) > 1024:
                    sc = 1024.0 / max(w, h)
                    img = img.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)
                sal_map = extract_dino_saliency(img, dino_proc, dino_mod, device)
                bboxes, saliency, crops = get_regions_and_saliency(
                    img, fastsam, sal_map, dev_str,
                    max_regions=CFG["stage1"]["max_regions"],
                    min_area=CFG["stage1"]["min_area_frac"],
                    max_area=CFG["stage1"]["max_area_frac"],
                    nms_iou=CFG["stage1"]["nms_iou"],
                )
                reg_embs = encode_images_siglip(crops, sig_proc, sig_mod, device)
                sent_embs = encode_texts_siglip(sents[:24], sig_proc, sig_mod, device)
                shard_samples.append({
                    "reg_embs": torch.from_numpy(reg_embs),
                    "bboxes": torch.from_numpy(bboxes),
                    "saliency": torch.from_numpy(saliency),
                    "sent_embs": sent_embs,
                })
                if len(shard_samples) >= 500:
                    torch.save(shard_samples, ft_dir / f"shard_r{rank}_{shard_idx:03d}.pt")
                    shard_samples = []
                    shard_idx += 1
                    if rank == 0:
                        print(f"[Worker 0] f_theta shard {shard_idx} saved ({time.time()-t0:.1f}s)")
    if shard_samples:
        torch.save(shard_samples, ft_dir / f"shard_r{rank}_{shard_idx:03d}.pt")


def main():
    eval_items = [json.loads(l) for l in open(Path(CFG["paths"]["eval_pack_dir"]) / "manifest.jsonl")]
    p3_items = [json.loads(l) for l in open(Path(CFG["paths"]["phase3_train_dir"]) / "manifest.jsonl")]
    sources = json.load(open(Path(CFG["paths"]["data_dir"]) / "stage1_sources.json"))

    # Clean up unused COCO parquet if present
    coco_dir = Path(CFG["paths"]["data_dir"]) / "coco_parquet"
    if coco_dir.exists():
        import shutil
        shutil.rmtree(coco_dir, ignore_errors=True)

    # Enumerate DOCCI jobs disjoint from Phase 3 (skip first 2500 valid test rows used in phase3_train)
    docci_jobs = []
    n_p3_target = CFG["counts"]["phase3_train"]
    p3_seen = 0
    for pq_file in sorted(sources["docci_parquets"]):
        pf = pq.ParquetFile(pq_file)
        is_test = "/test-" in pq_file
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["answer"])
            answers = tbl.column("answer").to_pylist()
            for r, ans in enumerate(answers):
                if not ans or len(ans.split()) < 25:
                    continue
                if is_test and p3_seen < n_p3_target:
                    p3_seen += 1
                    continue
                docci_jobs.append((pq_file, rg, r))

    print(f"Stage-1 Plan: eval={len(eval_items)}, phase3={len(p3_items)}, ftheta_docci={len(docci_jobs)}")
    world_size = torch.cuda.device_count()
    assert world_size == 8, f"Expected 8 GPUs, got {world_size}"
    mp.spawn(worker_fn, args=(world_size, eval_items, p3_items, docci_jobs), nprocs=world_size, join=True)

    # Verify outputs
    n_eval_done = len(list(Path(CFG["paths"]["eval_features_dir"]).glob("*.npz")))
    n_p3_done = len(list(Path(CFG["paths"]["phase3_features_dir"]).glob("*.npz")))
    ft_shards = sorted(Path(CFG["paths"]["ftheta_features_dir"]).glob("shard_*.pt"))
    n_ft = sum(len(torch.load(p, map_location="cpu", weights_only=False)) for p in ft_shards)
    print(f"Stage-1 COMPLETE: eval={n_eval_done}/{len(eval_items)}, p3={n_p3_done}/{len(p3_items)}, ftheta={n_ft} across {len(ft_shards)} shards")

    # Delete raw DOCCI parquet directory to save ~7.5 GB disk
    docci_dir = Path(CFG["paths"]["data_dir"]) / "docci_parquet"
    if n_ft >= 10000 and docci_dir.exists():
        import shutil
        shutil.rmtree(docci_dir, ignore_errors=True)
        print("Cleaned up data/docci_parquet/ to conserve NVMe space.")


if __name__ == "__main__":
    main()
