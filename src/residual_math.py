"""Bidirectional latent residual math: Analytic Gram-Schmidt, Ridge, Raw Patch,
Random, Textual Hallucination Guard (T \\ I), and Offline Adaptive-Stop Replay.
"""
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str, min_words: int = 3) -> List[str]:
    """Split caption into clean non-empty factual sentences, stripping tier prefixes."""
    if not text:
        return []
    # Strip optional L1_scene: / L2_objects: / L3_fine_details_OCR: / L4_relations: tags
    cleaned = re.sub(r"\bL[1-4]_[A-Za-z0-9_]+:\s*", "", text)
    raw = _SENT_SPLIT_RE.split(cleaned.strip())
    sents = []
    for s in raw:
        s = s.strip(" -*\t\r\n")
        if len(s.split()) >= min_words:
            sents.append(s)
    if not sents and cleaned.strip():
        sents = [cleaned.strip()]
    return sents


def compute_gram_schmidt_residual(
    region_embs: torch.Tensor,
    saliency: torch.Tensor,
    sent_embs: Optional[torch.Tensor],
) -> torch.Tensor:
    """Visual Residual (I \\ T) via SVD-stabilized Gram-Schmidt orthogonalization.

    Args:
        region_embs: [M, D] L2-normalized visual embeddings.
        saliency: [M] DINOv2 saliency weights >= 0.
        sent_embs: [L, D] L2-normalized sentence text embeddings (or None/empty).
    Returns:
        residuals: [M] residual score per region.
    """
    if sent_embs is None or sent_embs.numel() == 0:
        return saliency.clone()
    # Orthonormal basis U of span(sent_embs) via SVD (safe against collinear sentences)
    U, S, _ = torch.linalg.svd(sent_embs.float().T, full_matrices=False)
    keep = S > 1e-4
    if not torch.any(keep):
        return saliency.clone()
    U = U[:, keep]  # [D, rank]
    V = region_embs.float()
    proj = (V @ U) @ U.T
    perp_norm = torch.norm(V - proj, dim=-1)
    return saliency.float() * perp_norm


def compute_textual_residual(
    sent_embs: torch.Tensor,
    region_embs: torch.Tensor,
    full_img_emb: Optional[torch.Tensor],
    logit_scale: float,
    logit_bias: float,
    tau_hall: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Textual Residual (T \\ I) for hallucination flagging using calibrated SigLIP match probs.

    Returns:
        hall_scores: [L] in [0, 1] where higher = less grounded.
        max_cos: [L] max cosine similarity to full image or any region.
        flagged_indices: indices l where hall_scores[l] > tau_hall.
    """
    if sent_embs is None or sent_embs.numel() == 0:
        empty = torch.zeros(0, device=region_embs.device)
        return empty, empty, []

    visual = region_embs.float()
    if full_img_emb is not None:
        v0 = full_img_emb.float().unsqueeze(0) if full_img_emb.ndim == 1 else full_img_emb.float()
        visual = torch.cat([v0, visual], dim=0)

    cos_sims = sent_embs.float() @ visual.T  # [L, M(+1)]
    max_cos = cos_sims.max(dim=-1).values
    probs = torch.sigmoid(logit_scale * max_cos + logit_bias)
    hall_scores = 1.0 - probs
    flagged = [int(i) for i in torch.where(hall_scores > tau_hall)[0].tolist()]
    return hall_scores, max_cos, flagged


def compute_ridge_residual(
    region_embs: torch.Tensor,
    saliency: torch.Tensor,
    sent_embs: Optional[torch.Tensor],
    W_ridge: torch.Tensor,
) -> torch.Tensor:
    """Closed-form Ridge predictor baseline (Ablation A4).

    W_ridge: [D, D] maps mean normalized text embedding -> predicted visual subspace vector.
    Combines Gram-Schmidt span with Ridge-predicted visual direction z_hat.
    """
    if sent_embs is None or sent_embs.numel() == 0:
        return saliency.clone()
    mean_u = F.normalize(sent_embs.float().mean(dim=0, keepdim=True), dim=-1)
    z_hat = F.normalize(mean_u @ W_ridge.float(), dim=-1)
    basis_vecs = torch.cat([sent_embs.float(), z_hat], dim=0)
    return compute_gram_schmidt_residual(region_embs, saliency, basis_vecs)


def select_top_k_regions(
    residuals: torch.Tensor,
    bboxes: np.ndarray,
    already_selected: Optional[set] = None,
    k: int = 2,
    min_iou_sep: float = 0.5,
) -> List[int]:
    """Select top-K unexplained region indices with spatial diversity (IoU filter)."""
    order = torch.argsort(residuals, descending=True).tolist()
    chosen: List[int] = []
    already_selected = already_selected or set()
    for idx in order:
        if idx in already_selected:
            continue
        if residuals[idx].item() <= 1e-6:
            continue
        box_a = bboxes[idx]
        too_close = False
        for c in chosen:
            if bbox_iou(box_a, bboxes[c]) > min_iou_sep:
                too_close = True
                break
        if not too_close:
            chosen.append(idx)
            if len(chosen) >= k:
                break
    return chosen


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-8 else 0.0


def adaptive_stop_replay(
    trajectories: List[Dict],
    eps_values: List[float],
) -> Dict[str, List[Dict]]:
    """Offline CPU replay of logged k=1..4 trajectories for Ablation D (Rate-Distortion Pareto).

    Each trajectory entry must contain:
        'rounds': list of dicts with {'round': k, 'caption': str, 'residual_sum': float, 'word_count': int}
    """
    out = {"fixed": [], "adaptive": []}
    # Fixed k in 1..4
    max_k = max(len(t["rounds"]) for t in trajectories)
    for k in range(1, max_k + 1):
        caps = []
        words = []
        res_sums = []
        for t in trajectories:
            r = t["rounds"][min(k - 1, len(t["rounds"]) - 1)]
            caps.append({"sample_id": t["sample_id"], "dataset": t["dataset"], "caption": r["caption"]})
            words.append(r["word_count"])
            res_sums.append(r["residual_sum"])
        out["fixed"].append({
            "k": k,
            "avg_words": float(np.mean(words)),
            "avg_residual_sum": float(np.mean(res_sums)),
            "captions": caps,
        })

    # Adaptive epsilon sweep: stop at round k if r_{k-1} - r_k < eps (relative drop or abs drop)
    for eps in eps_values:
        chosen_rounds = []
        words = []
        caps = []
        for t in trajectories:
            rounds = t["rounds"]
            picked = rounds[-1]
            for idx in range(1, len(rounds)):
                prev_r = rounds[idx - 1]["residual_sum"]
                curr_r = rounds[idx]["residual_sum"]
                rel_drop = (prev_r - curr_r) / max(prev_r, 1e-6)
                if rel_drop < eps:
                    picked = rounds[idx - 1]
                    break
            chosen_rounds.append(picked["round"])
            words.append(picked["word_count"])
            caps.append({"sample_id": t["sample_id"], "dataset": t["dataset"], "caption": picked["caption"]})
        out["adaptive"].append({
            "eps": eps,
            "avg_rounds": float(np.mean(chosen_rounds)),
            "avg_words": float(np.mean(words)),
            "captions": caps,
        })
    return out
