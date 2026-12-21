#!/usr/bin/env python3
"""Train Model #1: Compact Cross-Attention Learned Latent-Space Residual Predictor f_theta
("Latent-Space RICO") via self-supervised sentence masking on cached DOCCI embeddings.

Launch on 2 GPUs (GPUs 6-7):
  CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 scripts/05_train_ftheta.py
"""
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if "CUDA_VISIBLE_DEVICES" not in os.environ or os.environ["CUDA_VISIBLE_DEVICES"] == "":
    os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.metrics import roc_auc_score
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ftheta_model import LatentResidualPredictor


class CachedDOCCIDataset(Dataset):
    """Loads pre-extracted SigLIP2 region + DINO saliency + GT sentence embeddings."""

    def __init__(self, shard_paths: list[str]):
        self.samples = []
        for p in shard_paths:
            data = torch.load(p, map_location="cpu", weights_only=False)
            self.samples.extend(data)
        # Keep only samples with >= 3 sentences and >= 2 regions
        self.samples = [
            s for s in self.samples
            if s["sent_embs"].shape[0] >= 3 and s["reg_embs"].shape[0] >= 2
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        return (
            s["reg_embs"].float(),    # [M, D]
            s["bboxes"].float(),      # [M, 4]
            s["saliency"].float(),    # [M]
            s["sent_embs"].float(),   # [L, D]
        )


def collate_mask_batch(batch, max_reg=24, max_sent=24, fixed_seed=None):
    """Collate and apply self-supervised sentence masking (hold out 30-70% of sentences)."""
    rng = random.Random(fixed_seed) if fixed_seed is not None else random
    B = len(batch)
    D = batch[0][0].shape[-1]

    reg_embs = torch.zeros(B, max_reg, D)
    reg_bboxes = torch.zeros(B, max_reg, 4)
    reg_sal = torch.zeros(B, max_reg)
    reg_mask = torch.zeros(B, max_reg, dtype=torch.bool)

    txt_embs = torch.zeros(B, max_sent, D)
    txt_mask = torch.zeros(B, max_sent, dtype=torch.bool)

    target_omit = torch.zeros(B, max_reg)
    target_z = torch.zeros(B, max_reg, D)
    loss_mask = torch.zeros(B, max_reg, dtype=torch.bool)

    for i, (re, bb, sal, se) in enumerate(batch):
        M = min(re.shape[0], max_reg)
        reg_embs[i, :M] = re[:M]
        reg_bboxes[i, :M] = bb[:M]
        reg_sal[i, :M] = sal[:M]
        reg_mask[i, :M] = True

        L = min(se.shape[0], max_sent)
        perm = list(range(L))
        rng.shuffle(perm)
        keep_frac = rng.uniform(0.30, 0.70)
        n_keep = max(1, min(L - 1, int(round(L * keep_frac))))
        kept_idx = perm[:n_keep]
        masked_idx = perm[n_keep:]

        u_kept = se[kept_idx]
        u_masked = se[masked_idx]
        txt_embs[i, :n_keep] = u_kept
        txt_mask[i, :n_keep] = True

        # Self-supervised target: region m is "omitted" (y_m = 1) if its max cosine
        # similarity to masked sentences exceeds its max similarity to kept sentences,
        # and it has non-trivial saliency.
        sim_kept = (re[:M] @ u_kept.T).max(dim=-1).values
        sim_masked_all = re[:M] @ u_masked.T
        sim_masked, best_m_idx = sim_masked_all.max(dim=-1)

        is_omitted = (sim_masked > sim_kept + 0.005) & (sal[:M] > 0.08)
        target_omit[i, :M] = is_omitted.float()
        # Target latent for omitted regions: combination of omitted sentence & region residual direction
        z_dir = F.normalize(re[:M] + 0.5 * u_masked[best_m_idx], dim=-1)
        target_z[i, :M] = z_dir
        loss_mask[i, :M] = True

    return reg_embs, reg_bboxes, reg_sal, reg_mask, txt_embs, txt_mask, target_omit, target_z, loss_mask


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    ft_dir = Path(cfg["paths"]["ftheta_features_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / "model1_ftheta"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    shards = sorted(glob.glob(str(ft_dir / "shard_*.pt")))
    assert len(shards) >= 2, f"Need at least 2 shards in {ft_dir}, found {len(shards)}"
    # Hold out last shard as validation split
    val_shards = shards[-1:]
    train_shards = shards[:-1]

    train_ds = CachedDOCCIDataset(train_shards)
    val_ds = CachedDOCCIDataset(val_shards)
    if local_rank == 0:
        print(f"[f_theta] Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    embed_dim = train_ds[0][0].shape[-1]
    model = LatentResidualPredictor(
        embed_dim=embed_dim,
        d_model=cfg["ftheta"]["d_model"],
        n_heads=cfg["ftheta"]["n_heads"],
        n_layers=cfg["ftheta"]["n_layers"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if local_rank == 0:
        print(f"[f_theta] Parameters: {n_params/1e6:.2f}M | embed_dim={embed_dim}")

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["ftheta"]["batch_size"],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=4,
        collate_fn=collate_mask_batch,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["ftheta"]["batch_size"],
        shuffle=False,
        num_workers=2,
        collate_fn=lambda b: collate_mask_batch(b, fixed_seed=123),
        pin_memory=True,
    )

    epochs = cfg["ftheta"]["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ftheta"]["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(train_loader)))

    best_auc = 0.0
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        ep_loss = 0.0
        steps = 0
        for batch in train_loader:
            reg_embs, reg_bboxes, reg_sal, reg_mask, txt_embs, txt_mask, t_omit, t_z, l_mask = [
                x.to(device, non_blocking=True) for x in batch
            ]
            logits, recon_z = model(reg_embs, reg_bboxes, reg_sal, reg_mask, txt_embs, txt_mask)
            bce = F.binary_cross_entropy_with_logits(logits[l_mask], t_omit[l_mask])
            omit_mask = l_mask & (t_omit > 0.5)
            if omit_mask.any():
                cos_loss = (1.0 - (recon_z[omit_mask] * t_z[omit_mask]).sum(dim=-1)).mean()
            else:
                cos_loss = torch.tensor(0.0, device=device)
            loss = bce + 0.5 * cos_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += loss.item()
            steps += 1

        if local_rank == 0:
            raw_model = model.module if isinstance(model, DDP) else model
            raw_model.eval()
            all_y, all_p = [], []
            top2_recalls = []
            with torch.no_grad():
                for batch in val_loader:
                    reg_embs, reg_bboxes, reg_sal, reg_mask, txt_embs, txt_mask, t_omit, _, l_mask = [
                        x.to(device, non_blocking=True) for x in batch
                    ]
                    logits, _ = raw_model(reg_embs, reg_bboxes, reg_sal, reg_mask, txt_embs, txt_mask)
                    probs = torch.sigmoid(logits)
                    all_y.append(t_omit[l_mask].cpu().numpy())
                    all_p.append(probs[l_mask].cpu().numpy())
                    # Top-2 omitted region recall per image
                    for b in range(reg_embs.shape[0]):
                        m_valid = l_mask[b]
                        y_b = t_omit[b][m_valid]
                        if y_b.sum() >= 1:
                            p_b = (probs[b][m_valid] * reg_sal[b][m_valid])
                            top2 = torch.topk(p_b, k=min(2, p_b.numel())).indices
                            hit = y_b[top2].sum().item() / min(2.0, y_b.sum().item())
                            top2_recalls.append(hit)

            y_cat = np.concatenate(all_y)
            p_cat = np.concatenate(all_p)
            auc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else 0.5
            r2 = float(np.mean(top2_recalls)) if top2_recalls else 0.0
            avg_loss = ep_loss / max(1, steps)
            history.append({"epoch": ep, "loss": avg_loss, "val_auroc": auc, "val_top2_recall": r2})
            print(f"Epoch {ep:02d}/{epochs} | loss={avg_loss:.4f} | val_AUROC={auc:.4f} | val_Top2Rec={r2:.4f} | {time.time()-t0:.1f}s")
            if auc >= best_auc:
                best_auc = auc
                torch.save({
                    "state_dict": raw_model.state_dict(),
                    "embed_dim": embed_dim,
                    "d_model": cfg["ftheta"]["d_model"],
                    "n_heads": cfg["ftheta"]["n_heads"],
                    "n_layers": cfg["ftheta"]["n_layers"],
                    "best_auroc": best_auc,
                    "val_top2_recall": r2,
                }, ckpt_dir / "best.pt")

    if local_rank == 0:
        with open(ckpt_dir / "train_history.json", "w") as f:
            json.dump({"params_m": round(n_params / 1e6, 2), "best_auroc": best_auc, "history": history}, f, indent=2)
        print(f"[f_theta] Done! Best val AUROC={best_auc:.4f}. Saved to {ckpt_dir / 'best.pt'}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
