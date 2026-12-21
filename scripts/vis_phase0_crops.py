#!/usr/bin/env python3
"""Export 30 residual crop + DINO saliency + region bbox visualizations for Phase 0 Go/No-Go inspection."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import yaml

CFG = yaml.safe_load(open("config.yaml"))


def main():
    traj_path = Path(CFG["paths"]["outputs_dir"]) / "phase0" / "ours_analytic_v2.jsonl"
    manifest = {r["sample_id"]: r for r in (json.loads(l) for l in open(Path(CFG["paths"]["eval_pack_dir"]) / "manifest.jsonl"))}
    vis_dir = Path(CFG["paths"]["outputs_dir"]) / "visuals" / "phase0_crops"
    vis_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(traj_path)]
    # Pick 30 diverse images across comprecap / amber / capsbench with multi-round selections
    picked = []
    for ds in ("comprecap", "amber", "capsbench"):
        ds_rows = [r for r in rows if r["dataset"] == ds and len(r["rounds"]) >= 2 and r["rounds"][1].get("chosen_boxes")]
        picked.extend(ds_rows[:10])

    for idx, row in enumerate(picked[:30]):
        sid = row["sample_id"]
        img_path = manifest[sid]["image_path"]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        r2_boxes = row["rounds"][1].get("chosen_boxes", [])
        r3_boxes = row["rounds"][2].get("chosen_boxes", []) if len(row["rounds"]) > 2 else []

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        axes[0].imshow(img)
        axes[0].set_title(f"{sid} (Selected Residual Boxes)", fontsize=9)
        for bi, nb in enumerate(r2_boxes[:2]):
            rect = patches.Rectangle(
                (nb[0] * w, nb[1] * h), (nb[2] - nb[0]) * w, (nb[3] - nb[1]) * h,
                linewidth=2.2, edgecolor="red", facecolor="none"
            )
            axes[0].add_patch(rect)
            axes[0].text(nb[0] * w, max(12, nb[1] * h - 4), f"R2-#{bi+1}", color="yellow", fontsize=8,
                         bbox=dict(facecolor="red", alpha=0.75, pad=1))
        for bi, nb in enumerate(r3_boxes[:2]):
            rect = patches.Rectangle(
                (nb[0] * w, nb[1] * h), (nb[2] - nb[0]) * w, (nb[3] - nb[1]) * h,
                linewidth=2.0, edgecolor="cyan", linestyle="--", facecolor="none"
            )
            axes[0].add_patch(rect)
        axes[0].axis("off")

        for ci in range(2):
            ax = axes[ci + 1]
            if ci < len(r2_boxes):
                nb = r2_boxes[ci]
                crop = img.crop((int(nb[0] * w), int(nb[1] * h), max(int(nb[0] * w) + 4, int(nb[2] * w)), max(int(nb[1] * h) + 4, int(nb[3] * h))))
                ax.imshow(crop)
                ax.set_title(f"Focal Crop #{ci+1} (R2 Target)", fontsize=9)
            else:
                ax.text(0.5, 0.5, "No Crop", ha="center", va="center")
            ax.axis("off")

        r1_w = row["rounds"][0]["word_count"]
        rk_w = row["word_count"]
        r1_res = row["rounds"][0]["residual_sum"]
        rk_res = row["rounds"][-1]["residual_sum"]
        fig.suptitle(f"R1 ({r1_w}w, res={r1_res:.2f}) -> Final R{row['selected_round']} ({rk_w}w, res={rk_res:.2f})", fontsize=9)
        plt.tight_layout()
        plt.savefig(vis_dir / f"{idx:02d}_{sid}.png", dpi=110)
        plt.close(fig)

    print(f"Exported {len(picked[:30])} Phase 0 residual crop visualizations -> {vis_dir}")


if __name__ == "__main__":
    main()
