#!/usr/bin/env python3
"""Round-synchronized closed-loop visual residual recaptioning engine.
Supports all Phase 0-3 modes across persistent vLLM servers + disk-cached Stage-1 features.
"""
import argparse
import asyncio
import glob
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.residual_math import (
    compute_gram_schmidt_residual,
    compute_ridge_residual,
    compute_textual_residual,
    select_top_k_regions,
    split_sentences,
)
from src.prompts import (
    PROMPT_LONG,
    PROMPT_ROUND1_BASE,
    PROMPT_STD,
    build_bbox_overlay_prompt,
    build_blind_multiturn_prompt,
    build_focal_crop_prompt,
    build_open_loop_tags_prompt,
)
from src.ftheta_model import LatentResidualPredictor
from src.vllm_client import VLLMPoolClient, build_vlm_messages, encode_path_base64, encode_pil_base64


COMMON_CONCEPTS = [
    "person", "man", "woman", "child", "boy", "girl", "crowd", "dog", "cat", "bird", "horse", "cow", "sheep",
    "car", "truck", "bus", "motorcycle", "bicycle", "train", "airplane", "boat", "traffic light", "stop sign",
    "street sign", "license plate", "road", "sidewalk", "crosswalk", "building", "house", "skyscraper", "window",
    "door", "roof", "bridge", "fence", "wall", "brick wall", "stairs", "bench", "chair", "table", "desk", "couch",
    "bed", "lamp", "mirror", "clock", "television", "laptop", "computer monitor", "keyboard", "mouse", "phone",
    "camera", "book", "newspaper", "magazine", "poster", "menu", "whiteboard", "blackboard", "chart", "graph",
    "bottle", "cup", "mug", "glass", "plate", "bowl", "fork", "knife", "spoon", "food", "pizza", "sandwich",
    "cake", "fruit", "apple", "banana", "orange", "vegetable", "plant", "flower", "tree", "grass", "bush",
    "mountain", "hill", "rock", "river", "lake", "ocean", "beach", "sand", "snow", "sky", "cloud", "sun",
    "umbrella", "backpack", "handbag", "suitcase", "hat", "glasses", "sunglasses", "jacket", "shirt", "dress",
    "shoes", "sneakers", "watch", "helmet", "ball", "tennis racket", "skateboard", "surfboard", "guitar",
    "piano", "microphone", "flag", "painting", "statue", "fountain", "trash can", "fire hydrant", "storefront",
    "awning", "neon sign", "handwritten text", "printed text", "price tag", "logo", "shadow", "reflection",
]


class SigLIPTextScorer:
    """Lightweight text-only SigLIP2 encoder (~0.9 GB VRAM BF16) for round-synchronized scoring."""

    def __init__(self, model_id: str, cache_dir: Path, device: str):
        self.device = torch.device(device)
        self.proc = AutoProcessor.from_pretrained(model_id)
        full_mod = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16)
        calib_p = cache_dir / "siglip_calib.json"
        if calib_p.exists():
            calib = json.load(open(calib_p))
            self.logit_scale = float(calib["logit_scale"])
            self.logit_bias = float(calib["logit_bias"])
        else:
            self.logit_scale = float(full_mod.logit_scale.exp().item())
            self.logit_bias = float(full_mod.logit_bias.item())
        self.text_model = full_mod.text_model.to(self.device).eval()
        del full_mod
        torch.cuda.empty_cache()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 128) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, 1152), dtype=torch.float32)
        outs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            inp = self.proc(
                text=chunk, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
            ).to(self.device)
            out = self.text_model(**inp)
            emb = out.pooler_output.float() if hasattr(out, "pooler_output") and out.pooler_output is not None else out[1].float()
            emb = F.normalize(emb, dim=-1)
            outs.append(emb.cpu())
        return torch.cat(outs, dim=0)


def fit_ridge_from_shards(ft_dir: Path, lam: float = 10.0) -> torch.Tensor:
    """Closed-form Ridge predictor W: mean_text_emb -> mean_salient_region_emb (~2s fit)."""
    shards = sorted(glob.glob(str(ft_dir / "shard_*.pt")))[:6]
    xs, ys = [], []
    for sp in shards:
        data = torch.load(sp, map_location="cpu", weights_only=False)
        for s in data:
            u = F.normalize(s["sent_embs"].float().mean(dim=0, keepdim=True), dim=-1)
            w = s["saliency"].float().clamp(min=1e-4)
            w = w / w.sum()
            v = F.normalize((s["reg_embs"].float() * w.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1)
            xs.append(u)
            ys.append(v)
    X = torch.cat(xs, dim=0)  # [N, D]
    Y = torch.cat(ys, dim=0)  # [N, D]
    D = X.shape[1]
    A = X.T @ X + lam * torch.eye(D)
    B = X.T @ Y
    W = torch.linalg.solve(A, B)
    return W


def crop_region_b64(img_path: str, norm_box: np.ndarray, pad_frac: float = 0.25, max_side: int = 448) -> str:
    with Image.open(img_path) as im:
        img = im.convert("RGB")
        w, h = img.size
        x1, y1, x2, y2 = norm_box * np.array([w, h, w, h])
        bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
        # Ensure minimum 20% context span so small objects keep scene identity
        target_w = max(bw * (1.0 + 2 * pad_frac), 0.20 * w)
        target_h = max(bh * (1.0 + 2 * pad_frac), 0.20 * h)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        cx1 = max(0, int(round(cx - 0.5 * target_w)))
        cy1 = max(0, int(round(cy - 0.5 * target_h)))
        cx2 = min(w, max(cx1 + 16, int(round(cx + 0.5 * target_w))))
        cy2 = min(h, max(cy1 + 16, int(round(cy + 0.5 * target_h))))
        crop = img.crop((cx1, cy1, cx2, cy2))
        return encode_pil_base64(crop, max_side=max_side)


def draw_bbox_overlay_b64(img_path: str, boxes: List[np.ndarray]) -> str:
    colors = [(235, 45, 45), (45, 110, 245)]
    with Image.open(img_path) as im:
        img = im.convert("RGB")
        w, h = img.size
        draw = ImageDraw.Draw(img)
        thick = max(3, int(round(min(w, h) * 0.006)))
        for idx, nb in enumerate(boxes):
            col = colors[idx % len(colors)]
            x1, y1, x2, y2 = [int(round(v)) for v in (nb * np.array([w, h, w, h]))]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=thick)
            draw.rectangle([x1, max(0, y1 - 22), min(w, x1 + 42), y1], fill=col)
            draw.text((x1 + 4, max(0, y1 - 18)), f"#{idx+1}", fill=(255, 255, 255))
        return encode_pil_base64(img, max_side=1024)


_META_RE = re.compile(
    r"^(?:in (?:image|the (?:second|third|first|zoomed|cropped)) \d*,?\s*|in the (?:zoomed-in )?(?:crop|region),?\s*)",
    re.IGNORECASE,
)


def parse_prune_and_add(reply: str, current_sents: List[str], flagged_sents: List[str]) -> List[str]:
    """Apply T \\ I pruning (REMOVE:) and append newly verified sentences (ADD:)."""
    if "ADD:" in reply:
        before, after = reply.split("ADD:", 1)
        rem_text = before.replace("REMOVE:", "").strip()
        if rem_text and rem_text.upper() != "NONE":
            rem_low = rem_text.lower()
            kept = []
            for s in current_sents:
                if s in flagged_sents and (s.lower()[:35] in rem_low):
                    continue
                kept.append(s)
            current_sents = kept
        add_text = after.strip()
    else:
        add_text = reply.strip()
    if add_text.upper() != "NONE":
        for ns in split_sentences(add_text):
            ns = _META_RE.sub("", ns).strip()
            if ns:
                ns = ns[0].upper() + ns[1:]
                if ns not in current_sents:
                    current_sents.append(ns)
    return current_sents


async def run_engine(args):
    cfg = yaml.safe_load(open("config.yaml"))
    manifest = [json.loads(l) for l in open(args.manifest)]
    if args.limit > 0:
        manifest = manifest[:args.limit]

    feat_dir = Path(args.features_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ports = [int(p) for p in args.ports.split(",")]
    client = VLLMPoolClient(
        ports=ports,
        model_name=args.vllm_model,
        max_concurrent_per_server=cfg["vllm"]["max_concurrent_per_server"],
    )
    await client.wait_ready()

    t_start = time.time()

    # Load full image base64 cache (fast IO)
    full_b64 = [encode_path_base64(item["image_path"]) for item in manifest]
    r2p_full_b64 = (
        [encode_path_base64(item["image_path"], max_side=args.round2p_full_max_side) for item in manifest]
        if args.round2p_full_max_side != 1024
        else full_b64
    )

    # Single-pass baselines
    if args.mode in ("single_pass_std", "single_pass_long"):
        prompt = PROMPT_STD if args.mode == "single_pass_std" else PROMPT_LONG
        reqs = [build_vlm_messages(prompt, [b64]) for b64 in full_b64]
        replies = await client.generate_batch(reqs, max_tokens=512 if args.mode == "single_pass_long" else 192, temperature=0.0)
        elapsed = time.time() - t_start
        with open(out_path, "w") as f:
            for item, cap in zip(manifest, replies):
                f.write(json.dumps({
                    "sample_id": item["sample_id"],
                    "dataset": item["dataset"],
                    "orig_id": item.get("orig_id"),
                    "mode": args.mode,
                    "caption": cap,
                    "word_count": len(cap.split()),
                    "latency_sec": elapsed / len(manifest),
                }) + "\n")
        print(f"[{args.mode}] Finished {len(manifest)} imgs in {elapsed:.1f}s ({len(manifest)/elapsed:.2f} img/s)")
        return

    # Load SigLIP2 text scorer for open_loop_tags & all residual modes
    scorer = SigLIPTextScorer(cfg["models"]["siglip"], Path(cfg["paths"]["cache_dir"]), device=args.siglip_device)

    # Load pre-extracted Stage-1 features
    feats = {}
    for item in manifest:
        npz = np.load(feat_dir / f"{item['sample_id']}.npz")
        feats[item["sample_id"]] = {
            "full_emb": torch.from_numpy(npz["full_emb"]).float(),
            "reg_embs": torch.from_numpy(npz["reg_embs"]).float(),
            "bboxes": npz["bboxes"],
            "saliency": torch.from_numpy(npz["saliency"]).float(),
            "raw_embs": torch.from_numpy(npz["raw_embs"]).float() if "raw_embs" in npz else None,
            "raw_bboxes": npz["raw_bboxes"] if "raw_bboxes" in npz else None,
        }

    # Open-Loop Tags baseline (DataConcept fast proxy)
    if args.mode == "open_loop_tags":
        concept_embs = scorer.encode(COMMON_CONCEPTS)  # [C, D]
        reqs = []
        for item, b64 in zip(manifest, full_b64):
            f = feats[item["sample_id"]]
            sims = f["reg_embs"] @ concept_embs.T  # [M, C]
            sal_boost = f["saliency"].unsqueeze(-1)
            scores = (sims * sal_boost).max(dim=0).values
            top_idx = torch.topk(scores, k=min(8, len(COMMON_CONCEPTS))).indices.tolist()
            tags = [COMMON_CONCEPTS[i] for i in top_idx]
            reqs.append(build_vlm_messages(build_open_loop_tags_prompt(tags), [b64]))
        replies = await client.generate_batch(reqs, max_tokens=450, temperature=0.0)
        elapsed = time.time() - t_start
        with open(out_path, "w") as f:
            for item, cap in zip(manifest, replies):
                f.write(json.dumps({
                    "sample_id": item["sample_id"],
                    "dataset": item["dataset"],
                    "orig_id": item.get("orig_id"),
                    "mode": args.mode,
                    "caption": cap,
                    "word_count": len(cap.split()),
                    "latency_sec": elapsed / len(manifest),
                }) + "\n")
        print(f"[{args.mode}] Finished {len(manifest)} imgs in {elapsed:.1f}s")
        return

    # Optional learned f_theta or ridge weights
    ftheta = None
    W_ridge = None
    if args.mode == "ours_learned":
        ckpt = torch.load(
            Path(cfg["paths"]["checkpoints_dir"]) / "model1_ftheta/best.pt",
            map_location="cpu",
            weights_only=False,
        )
        ftheta = LatentResidualPredictor(
            embed_dim=ckpt["embed_dim"],
            d_model=ckpt["d_model"],
            n_heads=ckpt["n_heads"],
            n_layers=ckpt["n_layers"],
        ).to(scorer.device).eval()
        ftheta.load_state_dict(ckpt["state_dict"])
        print(f"[ours_learned] Loaded f_theta checkpoint (AUROC={ckpt.get('best_auroc', 0):.4f})")
    elif args.mode == "ridge":
        W_ridge = fit_ridge_from_shards(Path(cfg["paths"]["ftheta_features_dir"]))
        print("[ridge] Fitted closed-form Ridge predictor.")

    # Multi-round execution (round-synchronized across all images)
    max_rounds = 3 if args.mode == "blind_multiturn" else cfg["residual"]["max_rounds"]
    tau_hall = args.tau_hall
    top_k = cfg["residual"]["top_k_crops"]
    use_ti_guard = args.mode not in ("blind_multiturn", "no_ti_guard")
    rng = random.Random(42)

    state = []
    for item in manifest:
        state.append({
            "sample_id": item["sample_id"],
            "dataset": item["dataset"],
            "orig_id": item.get("orig_id"),
            "image_path": item["image_path"],
            "sents": [],
            "selected_regions": set(),
            "rounds": [],
        })

    for rnd in range(1, max_rounds + 1):
        t_rnd = time.time()
        if rnd == 1:
            reqs = [build_vlm_messages(PROMPT_LONG, [b64]) for b64 in full_b64]
            replies = await client.generate_batch(reqs, max_tokens=420, temperature=0.0)
            for st, rep in zip(state, replies):
                st["sents"] = split_sentences(rep)
        else:
            # Batch score all current sentences on GPU cleanly
            all_sents_flat = []
            offsets = []
            cur = 0
            for st in state:
                n = len(st["sents"])
                all_sents_flat.extend(st["sents"])
                offsets.append((cur, cur + n))
                cur += n
            sent_embs_all = scorer.encode(all_sents_flat)

            reqs = []
            meta_per_item = []
            for idx, (st, b64) in enumerate(zip(state, r2p_full_b64)):
                s_lo, s_hi = offsets[idx]
                u_emb = sent_embs_all[s_lo:s_hi]
                f = feats[st["sample_id"]]
                cur_cap = " ".join(st["sents"])

                if args.mode == "blind_multiturn":
                    reqs.append(build_vlm_messages(build_blind_multiturn_prompt(cur_cap), [b64]))
                    meta_per_item.append({"flagged_sents": [], "chosen_boxes": [], "res_sum": 0.0})
                    continue

                if args.mode == "raw_patch" and f["raw_embs"] is not None:
                    reg_embs = f["raw_embs"]
                    bboxes = f["raw_bboxes"]
                    sal = torch.ones(reg_embs.shape[0], dtype=torch.float32)
                else:
                    reg_embs = f["reg_embs"]
                    bboxes = f["bboxes"]
                    sal = f["saliency"]

                # Compute Visual Residual (I \ T)
                if args.mode == "ours_learned":
                    res = ftheta.score_regions(
                        reg_embs.to(scorer.device),
                        torch.from_numpy(bboxes).to(scorer.device),
                        sal.to(scorer.device),
                        u_emb.to(scorer.device),
                    ).cpu()
                elif args.mode == "ridge":
                    res = compute_ridge_residual(reg_embs, sal, u_emb, W_ridge)
                elif args.mode == "random_region":
                    perm = list(range(len(bboxes)))
                    rng.shuffle(perm)
                    res = torch.zeros(len(bboxes))
                    for rank_i, ri in enumerate(perm):
                        res[ri] = float(len(bboxes) - rank_i)
                else:
                    res = compute_gram_schmidt_residual(reg_embs, sal, u_emb)

                chosen_idx = select_top_k_regions(res, bboxes, st["selected_regions"], k=top_k)
                if not chosen_idx:
                    chosen_idx = select_top_k_regions(res, bboxes, set(), k=top_k)
                for ci in chosen_idx:
                    st["selected_regions"].add(ci)
                chosen_boxes = [bboxes[ci] for ci in chosen_idx]

                # Textual Residual (T \ I) flagging
                flagged_sents = []
                if use_ti_guard and len(st["sents"]) > 0:
                    _, _, f_idx = compute_textual_residual(
                        u_emb, reg_embs, f["full_emb"], scorer.logit_scale, scorer.logit_bias, tau_hall=tau_hall
                    )
                    flagged_sents = [st["sents"][fi] for fi in f_idx[:2]]

                if args.mode == "bbox_overlay":
                    ov_b64 = draw_bbox_overlay_b64(st["image_path"], chosen_boxes)
                    prompt = build_bbox_overlay_prompt(cur_cap, len(chosen_boxes))
                    reqs.append(build_vlm_messages(prompt, [ov_b64]))
                else:
                    crop_b64s = [crop_region_b64(st["image_path"], nb, max_side=args.crop_max_side) for nb in chosen_boxes]
                    prompt = build_focal_crop_prompt(cur_cap, len(crop_b64s), flagged_sents if use_ti_guard else None)
                    reqs.append(build_vlm_messages(prompt, [b64] + crop_b64s))

                meta_per_item.append({
                    "flagged_sents": flagged_sents,
                    "chosen_boxes": [b.tolist() for b in chosen_boxes],
                    "res_sum": float(res.sum().item()),
                })

            replies = await client.generate_batch(reqs, max_tokens=220, temperature=0.0)
            for st, rep, meta in zip(state, replies, meta_per_item):
                if args.mode == "blind_multiturn":
                    if rep.strip().upper() != "NONE":
                        for ns in split_sentences(rep):
                            if ns not in st["sents"]:
                                st["sents"].append(ns)
                else:
                    st["sents"] = parse_prune_and_add(rep, st["sents"], meta["flagged_sents"])

        # Score post-round residual for Ablation D trajectory logging
        all_sents_flat, offsets, cur = [], [], 0
        for st in state:
            all_sents_flat.extend(st["sents"])
            offsets.append((cur, cur + len(st["sents"])))
            cur += len(st["sents"])
        sent_embs_post = scorer.encode(all_sents_flat)

        for idx, st in enumerate(state):
            s_lo, s_hi = offsets[idx]
            u_emb = sent_embs_post[s_lo:s_hi]
            f = feats[st["sample_id"]]
            reg_embs = f["raw_embs"] if (args.mode == "raw_patch" and f["raw_embs"] is not None) else f["reg_embs"]
            sal = torch.ones(reg_embs.shape[0]) if args.mode == "raw_patch" else f["saliency"]
            if args.mode == "ours_learned" and ftheta is not None:
                res_post = ftheta.score_regions(
                    reg_embs.to(scorer.device),
                    torch.from_numpy(f["bboxes"]).to(scorer.device),
                    sal.to(scorer.device),
                    u_emb.to(scorer.device),
                ).cpu()
            else:
                # Calibrated unexplained saliency mass (smoothly decays across rounds)
                if u_emb.numel() > 0:
                    max_sim = (reg_embs.float() @ u_emb.float().T).max(dim=-1).values
                    unexplained_prob = 1.0 - torch.sigmoid(scorer.logit_scale * max_sim + scorer.logit_bias)
                    res_post = sal.float() * unexplained_prob
                else:
                    res_post = sal.float()
            hall_scores, _, f_idx = compute_textual_residual(
                u_emb, f["reg_embs"], f["full_emb"], scorer.logit_scale, scorer.logit_bias, tau_hall=tau_hall
            )
            cap = " ".join(st["sents"])
            st["rounds"].append({
                "round": rnd,
                "caption": cap,
                "word_count": len(cap.split()),
                "residual_sum": float(res_post.sum().item()),
                "mean_hall_score": float(hall_scores.mean().item()) if hall_scores.numel() > 0 else 0.0,
                "n_flagged": len(f_idx),
                "chosen_boxes": meta_per_item[idx]["chosen_boxes"] if rnd > 1 else [],
            })
        print(f"[{args.mode}] Round {rnd}/{max_rounds} done in {time.time()-t_rnd:.1f}s")

    total_elapsed = time.time() - t_start
    # Adaptive default selection using eps_default for final caption
    eps_def = cfg["residual"]["eps_default"]
    with open(out_path, "w") as f:
        for st in state:
            rounds = st["rounds"]
            if args.mode in ("blind_multiturn", "raw_patch"):
                final_r = rounds[-1]
            else:
                final_r = rounds[-1]
                for idx in range(1, len(rounds)):
                    prev_r = rounds[idx - 1]["residual_sum"]
                    curr_r = rounds[idx]["residual_sum"]
                    if (prev_r - curr_r) / max(prev_r, 1e-6) < eps_def:
                        final_r = rounds[idx - 1]
                        break
            f.write(json.dumps({
                "sample_id": st["sample_id"],
                "dataset": st["dataset"],
                "orig_id": st.get("orig_id"),
                "mode": args.mode,
                "caption": final_r["caption"],
                "selected_round": final_r["round"],
                "word_count": final_r["word_count"],
                "final_caption_maxk": rounds[-1]["caption"],
                "rounds": rounds,
                "latency_sec": total_elapsed / len(state),
            }) + "\n")
    print(f"[{args.mode}] Complete! Total {total_elapsed:.1f}s ({len(state)/total_elapsed:.2f} img/s) -> {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--manifest", default="data/eval_pack/manifest.jsonl")
    p.add_argument("--features-dir", default="cache/eval_features")
    p.add_argument("--output", required=True)
    p.add_argument("--ports", default="18100,18101,18102,18103,18104,18105")
    p.add_argument("--vllm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--siglip-device", default="cuda:0")
    p.add_argument("--tau-hall", type=float, default=0.96)
    p.add_argument("--crop-max-side", type=int, default=448)
    p.add_argument("--round2p-full-max-side", type=int, default=672)
    p.add_argument("--limit", type=int, default=-1)
    args = p.parse_args()
    asyncio.run(run_engine(args))


if __name__ == "__main__":
    main()
