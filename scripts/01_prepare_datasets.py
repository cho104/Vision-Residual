#!/usr/bin/env python3
"""Prepare canonical eval_pack (CompreCap 560 + AMBER 300 + CapsBench 200),
Phase 3 training images (2,500 DOCCI), and DOCCI+COCO parquet index for f_theta Stage-1 extraction.
"""
import json
import os
import random
from pathlib import Path
from PIL import Image
import yaml
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
import pyarrow.parquet as pq
import io

CFG = yaml.safe_load(open("config.yaml"))
ROOT = Path(CFG["paths"]["root"])
EVAL_DIR = Path(CFG["paths"]["eval_pack_dir"])
PHASE3_DIR = Path(CFG["paths"]["phase3_train_dir"])
DATA_DIR = Path(CFG["paths"]["data_dir"])
EXT_DIR = Path(CFG["paths"]["external_dir"])

MAX_SIDE = CFG["stage1"]["max_image_side"]


def save_resized_jpeg(pil_img: Image.Image, out_path: Path, max_side: int = MAX_SIDE):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = pil_img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    img.save(out_path, format="JPEG", quality=92)
    return img.size


def prepare_comprecap(manifest: list):
    print("[1/5] Preparing CompreCap...")
    raw_dir = DATA_DIR / "comprecap_raw"
    snapshot_download(
        repo_id=CFG["datasets"]["comprecap_hf"],
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["anno.json", "images/*"],
    )
    anno = json.load(open(raw_dir / "anno.json"))
    n_target = CFG["counts"]["comprecap_eval"]
    comprecap_ids = set()
    added = 0
    for item in anno[:n_target]:
        img_name = item["image"]
        src_path = raw_dir / "images" / img_name
        if not src_path.exists():
            continue
        dst_path = EVAL_DIR / "images" / f"comprecap_{img_name}"
        if not dst_path.exists():
            with Image.open(src_path) as im:
                save_resized_jpeg(im, dst_path)
        comprecap_ids.add(img_name)
        manifest.append({
            "sample_id": f"comprecap_{Path(img_name).stem}",
            "dataset": "comprecap",
            "orig_id": img_name,
            "image_path": str(dst_path),
            "gt_objects": [x["category"] for x in item["info"]],
            "gt_descriptions": [x["short_description"] for x in item["info"]],
            "gt_relations": [x.get("relation", []) for x in item["info"]],
        })
        added += 1
    print(f"  Added {added} CompreCap items.")
    return comprecap_ids


def prepare_amber(manifest: list):
    print("[2/5] Preparing AMBER (300 stratified generative)...")
    q_gen = json.load(open(EXT_DIR / "AMBER/data/query/query_generative.json"))
    a_ann = json.load(open(EXT_DIR / "AMBER/data/annotations.json"))
    ann_by_id = {x["id"]: x for x in a_ann}
    rng = random.Random(42)
    # Stratified sampling across sorted IDs
    q_sorted = sorted(q_gen, key=lambda x: x["id"])
    n_target = CFG["counts"]["amber_eval"]
    step = len(q_sorted) / n_target
    chosen = [q_sorted[int(i * step)] for i in range(n_target)]
    amber_img_dir = DATA_DIR / "amber_raw/image"
    added = 0
    for q in chosen:
        src = amber_img_dir / q["image"]
        if not src.exists():
            continue
        dst = EVAL_DIR / "images" / f"amber_{q['id']:04d}.jpg"
        if not dst.exists():
            with Image.open(src) as im:
                save_resized_jpeg(im, dst)
        ann = ann_by_id.get(q["id"], {})
        manifest.append({
            "sample_id": f"amber_{q['id']:04d}",
            "dataset": "amber",
            "orig_id": q["id"],
            "image_path": str(dst),
            "truth": ann.get("truth", []),
            "hallu": ann.get("hallu", []),
        })
        added += 1
    print(f"  Added {added} AMBER items.")


def prepare_capsbench(manifest: list):
    print("[3/5] Preparing CapsBench (200 stratified)...")
    pq_path = hf_hub_download(
        repo_id=CFG["datasets"]["capsbench_hf"],
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(pq_path)
    n_rows = table.num_rows
    n_target = min(CFG["counts"]["capsbench_eval"], n_rows)
    step = n_rows / n_target
    indices = [int(i * step) for i in range(n_target)]
    sub = table.take(indices).to_pydict()
    added = 0
    for idx, i in enumerate(indices):
        img_obj = sub["image"][idx]
        if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
            im = Image.open(io.BytesIO(img_obj["bytes"]))
        elif isinstance(img_obj, dict) and img_obj.get("path"):
            im = Image.open(img_obj["path"])
        else:
            continue
        dst = EVAL_DIR / "images" / f"capsbench_{i:04d}.jpg"
        if not dst.exists():
            save_resized_jpeg(im, dst)
        qs = sub["questions"][idx]
        manifest.append({
            "sample_id": f"capsbench_{i:04d}",
            "dataset": "capsbench",
            "orig_id": i,
            "image_path": str(dst),
            "questions": qs,
        })
        added += 1
    print(f"  Added {added} CapsBench items (out of {n_rows} total).")


def prepare_docci_and_coco():
    print("[4/5] Downloading DOCCI parquet shards & preparing 2,500 Phase-3 images...")
    docci_dir = DATA_DIR / "docci_parquet"
    docci_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    docci_files = sorted([f for f in api.list_repo_files(CFG["datasets"]["docci_hf"], repo_type="dataset") if f.endswith(".parquet")])
    local_parquets = []
    for f in docci_files:
        lp = hf_hub_download(repo_id=CFG["datasets"]["docci_hf"], filename=f, repo_type="dataset", local_dir=str(docci_dir))
        local_parquets.append(lp)

    # Phase 3 uses test shards first (2,500 images); f_theta uses train shards + remaining test shards
    test_pqs = [p for p in local_parquets if "/test-" in p]
    train_pqs = [p for p in local_parquets if "/train-" in p]

    p3_manifest_path = PHASE3_DIR / "manifest.jsonl"
    p3_records = []
    ftheta_sources = []
    n_p3_target = CFG["counts"]["phase3_train"]

    idx_global = 0
    for pq_file in test_pqs + train_pqs:
        pf = pq.ParquetFile(pq_file)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            cols = tbl.to_pydict()
            n_r = len(cols["answer"])
            for r in range(n_r):
                ans = cols["answer"][r] or ""
                if len(ans.split()) < 25:
                    continue
                if len(p3_records) < n_p3_target and "/test-" in pq_file:
                    img_dict = cols["image"][r]
                    img_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else None
                    if img_bytes is None:
                        continue
                    im = Image.open(io.BytesIO(img_bytes))
                    sid = f"docci_p3_{len(p3_records):05d}"
                    dst = PHASE3_DIR / "images" / f"{sid}.jpg"
                    if not dst.exists():
                        save_resized_jpeg(im, dst)
                    p3_records.append({
                        "sample_id": sid,
                        "dataset": "docci",
                        "image_path": str(dst),
                        "ref_caption": ans,
                    })
                else:
                    ftheta_sources.append({
                        "parquet": pq_file,
                        "row_group": rg,
                        "row_in_rg": r,
                        "idx": idx_global,
                    })
                idx_global += 1

    with open(p3_manifest_path, "w") as f:
        for rec in p3_records:
            f.write(json.dumps(rec) + "\n")
    print(f"  Phase 3 manifest saved: {len(p3_records)} images.")
    print(f"  DOCCI f_theta candidates available: {len(ftheta_sources)}.")

    # Also grab 1 COCO shard if we want >= 16,000 f_theta training samples
    ftheta_target = CFG["counts"]["ftheta_train"]
    coco_dir = DATA_DIR / "coco_parquet"
    if len(ftheta_sources) < ftheta_target:
        coco_dir.mkdir(parents=True, exist_ok=True)
        coco_files = sorted([f for f in api.list_repo_files(CFG["datasets"]["coco_hf"], repo_type="dataset") if f.endswith(".parquet")])
        # Take first 4 shards (~3k+ COCO images, 5 captions each)
        for cf in coco_files[:4]:
            hf_hub_download(repo_id=CFG["datasets"]["coco_hf"], filename=cf, repo_type="dataset", local_dir=str(coco_dir))
        print(f"  Downloaded {min(4, len(coco_files))} COCO-Caption2017 parquet shards for supplemental multi-sentence samples.")

    # Save index metadata for Stage-1 feature extraction
    index_meta = {
        "docci_parquets": local_parquets,
        "coco_parquets": sorted([str(p) for p in coco_dir.glob("**/*.parquet")]) if coco_dir.exists() else [],
        "n_p3": len(p3_records),
        "n_docci_ftheta": len(ftheta_sources),
    }
    with open(DATA_DIR / "stage1_sources.json", "w") as f:
        json.dump(index_meta, f, indent=2)


def main():
    manifest = []
    comprecap_ids = prepare_comprecap(manifest)
    prepare_amber(manifest)
    prepare_capsbench(manifest)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_DIR / "manifest.jsonl", "w") as f:
        for rec in manifest:
            f.write(json.dumps(rec) + "\n")
    print(f"[5/5] Saved canonical eval manifest: {len(manifest)} total images -> {EVAL_DIR / 'manifest.jsonl'}")

    prepare_docci_and_coco()


if __name__ == "__main__":
    main()
