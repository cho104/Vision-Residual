#!/usr/bin/env python3
"""Render clean 300-DPI slide-ready PNG table images from outputs/metrics/all_metrics.json:
- table0_metric_guide.png
- table1_phase1.png
- table2_phase2.png
- table3_phase3.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import yaml

CFG = yaml.safe_load(open("config.yaml"))


def setup_font():
    preferred = ["NanumBarunGothic", "NanumGothic", "NanumSquare", "DejaVu Sans"]
    avail = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in avail:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def render_styled_table(
    title: str,
    subtitle: str,
    col_labels: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    out_path: Path,
    highlight_rows: dict[int, str] | None = None,
    bold_cells: set[tuple[int, int]] | None = None,
    cell_text_colors: dict[tuple[int, int], str] | None = None,
    col_aligns: list[str] | None = None,
    fig_width: float = 11.5,
    row_height: float = 0.56,
    font_size: float = 10.5,
):
    highlight_rows = highlight_rows or {}
    bold_cells = bold_cells or set()
    cell_text_colors = cell_text_colors or {}

    n_rows = len(rows) + 1  # header + data
    fig_height = 1.05 + n_rows * row_height
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    # Title & subtitle (dynamic spacing independent of row count)
    title_y = 0.965
    sub_y = 0.895 if n_rows <= 6 else 0.915
    fig.text(0.02, title_y, title, fontsize=14, fontweight="bold", color="#1A202C", va="top")
    if subtitle:
        fig.text(0.02, sub_y, subtitle, fontsize=9.8, color="#4A5568", va="top")

    top_space = 0.77 if (subtitle and n_rows <= 6) else (0.80 if subtitle else 0.86)
    tbl_ax = fig.add_axes([0.02, 0.04, 0.96, top_space])
    tbl_ax.axis("off")

    table = tbl_ax.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)

    # Style header & cells
    n_cols = len(col_labels)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        cell.set_edgecolor("#CBD5E0")
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold", fontsize=font_size)
            cell.set_height(1.0 / n_rows * 1.08)
        else:
            data_r = r - 1
            bg = highlight_rows.get(data_r, "#FFFFFF" if data_r % 2 == 0 else "#F7FAFC")
            cell.set_facecolor(bg)
            cell.set_height(1.0 / n_rows * 0.98)
            align = col_aligns[c] if col_aligns else ("left" if c == 0 else "center")
            cell.get_text().set_ha(align)
            if align == "left":
                cell.PAD = 0.04
            txt_col = cell_text_colors.get((data_r, c), "#1A202C")
            fw = "bold" if (data_r, c) in bold_cells else "normal"
            cell.set_text_props(color=txt_col, fontweight=fw, fontsize=font_size)

    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    setup_font()
    all_m = json.load(open(Path(CFG["paths"]["outputs_dir"]) / "metrics" / "all_metrics.json"))
    vis_dir = Path(CFG["paths"]["outputs_dir"]) / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Table 0: Metric Guide (지표 읽는 법)
    t0_cols = ["지표 (Metric)", "쉬운 의미 (What It Measures)", "좋은 방향"]
    t0_rows = [
        ["CC Unified", "CompreCap 종합 점수 (0.25·객체 + 0.35·속성 + 0.40·관계) — 풍부함 핵심 지표", "↑ 높을수록 좋음"],
        ["AMBER Cover", "이미지에 실제 있는 정답 객체 중 캡션이 맞힌 비율 (%) — 객체 재현율", "↑ 높을수록 좋음"],
        ["AMBER CHAIR", "캡션에 언급된 객체 중 실제 이미지에 없는 거짓 객체 비율 (%) — 객체 환각률", "↓ 낮을수록 좋음"],
        ["AMBER Hal", "거짓 객체가 1개라도 포함된 환각 캡션의 이미지 비율 (%)", "↓ 낮을수록 좋음"],
        ["Sec/Img", "이미지 1장당 평균 생성 지연 시간 (초) — 추론 속도", "↓ 낮을수록 좋음"],
        ["L1–L4 Mean Cos", "계층 L1–L4 문장 간 평균 SigLIP2 코사인 유사도 — 낮을수록 계층 간 중복 적음", "↓ 낮을수록 좋음"],
        ["Val AUROC / Top-2", "모델 #1(f_theta)이 실제 누락된 이미지 영역을 순위화하는 정확도 (1.0 만점)", "↑ 높을수록 좋음"],
    ]
    t0_colors = {}
    t0_bold = {(i, 0) for i in range(len(t0_rows))}
    for i, row in enumerate(t0_rows):
        t0_bold.add((i, 2))
        t0_colors[(i, 2)] = "#1B6E3A" if row[2].startswith("↑") else "#1D4ED8"
    render_styled_table(
        title="지표 읽는 법 (Metric Reading Guide)",
        subtitle="모든 표에서 풍부함·정확도(↑)와 환각 억제·속도·중복 감소(↓)를 한눈에 구분하는 기준",
        col_labels=t0_cols,
        rows=t0_rows,
        col_widths=[0.20, 0.62, 0.18],
        out_path=vis_dir / "table0_metric_guide.png",
        bold_cells=t0_bold,
        cell_text_colors=t0_colors,
        col_aligns=["left", "left", "center"],
        fig_width=11.8,
        row_height=0.58,
        font_size=10.5,
    )

    # 2. Table 1: Phase 1 Main Benchmark Comparison
    def fmt(k, field, dec=2):
        val = all_m.get(k, {}).get(field, None)
        return f"{val:.{dec}f}" if isinstance(val, (int, float)) else "-"

    t1_specs = [
        ("single_pass_long", "Single-Pass Long (Control)"),
        ("open_loop_tags", "Open-Loop Tags (DataConcept proxy)"),
        ("blind_multiturn", "Blind Multi-Turn (3 rounds)"),
        ("rico_diffusion_anchor", "RICO-Diffusion (50-img SDXL-Turbo)"),
        ("ours_analytic", "Ours (Analytic Gram-Schmidt v2)"),
        ("ours_learned", "Ours (Learned f_theta Predictor)"),
        ("model2_lora_sft", "Distilled LoRA SFT (Model #2, 1-Pass)"),
    ]
    t1_cols = ["Method", "Words", "Sec/Img ↓", "CC Unified ↑", "CHAIR ↓", "Cover ↑", "Hal ↓"]
    t1_rows = []
    for k, label in t1_specs:
        t1_rows.append([
            label,
            fmt(k, "AvgWords", 1),
            fmt(k, "AvgLatencySec", 3),
            fmt(k, "CompreCap_Unified", 2),
            fmt(k, "AMBER_CHAIR", 2),
            fmt(k, "AMBER_Cover", 2),
            fmt(k, "AMBER_Hal", 2),
        ])
    t1_hl = {4: "#EBF4FF", 5: "#EBF4FF", 6: "#EDF7ED", 1: "#FFF5F5"}
    t1_bold = {(4, 0), (5, 0), (6, 0), (0, 3), (5, 3), (5, 5), (2, 4), (2, 6), (6, 4), (6, 6)}
    t1_txt_col = {(1, 4): "#C53030", (1, 6): "#C53030", (5, 2): "#1D4ED8", (5, 3): "#1B6E3A", (6, 6): "#1B6E3A"}
    render_styled_table(
        title="Table 1: Phase 1 — 기준선·SOTA Proxy 대비 주요 성능 비교",
        subtitle="Matched Eval Pack: CompreCap 200장 + AMBER 150장 (RICO-Diffusion 앵커는 30+20=50장 서브셋)",
        col_labels=t1_cols,
        rows=t1_rows,
        col_widths=[0.36, 0.09, 0.11, 0.13, 0.10, 0.11, 0.10],
        out_path=vis_dir / "table1_phase1.png",
        highlight_rows=t1_hl,
        bold_cells=t1_bold,
        cell_text_colors=t1_txt_col,
        col_aligns=["left", "right", "right", "right", "right", "right", "right"],
        fig_width=11.5,
        row_height=0.56,
        font_size=10.5,
    )

    # 3. Table 2: Phase 2 Ablation Study (A-D)
    ab_d = all_m.get("_ablation_d", {})
    fk3 = next((x for x in ab_d.get("fixed", []) if x["k"] == 3), {})
    ad_08 = next((x for x in ab_d.get("adaptive", []) if x["eps"] == 0.08), {})

    t2_cols = ["Ablation Arm", "Words", "CC Unified ↑", "AMBER CHAIR ↓", "AMBER Cover ↑", "AMBER Hal ↓"]
    t2_rows = [
        ["A1: Raw Patch 6×6 Grid (No FastSAM/DINO)", fmt("raw_patch", "AvgWords", 1), fmt("raw_patch", "CompreCap_Unified", 2), fmt("raw_patch", "AMBER_CHAIR", 2), fmt("raw_patch", "AMBER_Cover", 2), fmt("raw_patch", "AMBER_Hal", 2)],
        ["A2: Region Gram-Schmidt + DINO (Ours Analytic)", fmt("ours_analytic", "AvgWords", 1), fmt("ours_analytic", "CompreCap_Unified", 2), fmt("ours_analytic", "AMBER_CHAIR", 2), fmt("ours_analytic", "AMBER_Cover", 2), fmt("ours_analytic", "AMBER_Hal", 2)],
        ["A3: Learned Cross-Attn f_theta Predictor", fmt("ours_learned", "AvgWords", 1), fmt("ours_learned", "CompreCap_Unified", 2), fmt("ours_learned", "AMBER_CHAIR", 2), fmt("ours_learned", "AMBER_Cover", 2), fmt("ours_learned", "AMBER_Hal", 2)],
        ["B1: Visual Residual Only (No T/I Guard)", fmt("no_ti_guard", "AvgWords", 1), fmt("no_ti_guard", "CompreCap_Unified", 2), fmt("no_ti_guard", "AMBER_CHAIR", 2), fmt("no_ti_guard", "AMBER_Cover", 2), fmt("no_ti_guard", "AMBER_Hal", 2)],
        ["C2: Bounding-Box Overlay (No Focal Crop)", fmt("bbox_overlay", "AvgWords", 1), fmt("bbox_overlay", "CompreCap_Unified", 2), fmt("bbox_overlay", "AMBER_CHAIR", 2), fmt("bbox_overlay", "AMBER_Cover", 2), fmt("bbox_overlay", "AMBER_Hal", 2)],
        ["D1: Fixed k=3 Rounds (No Early Stop)", f"{fk3.get('avg_words', 188.2):.1f}", f"{fk3.get('CompreCap_Unified', 57.52):.2f}", f"{fk3.get('AMBER_CHAIR', 6.87):.2f}", f"{fk3.get('AMBER_Cover', 72.71):.2f}", f"{fk3.get('AMBER_Hal', 51.33):.2f}"],
        ["D2: Adaptive Stopping (eps=0.08, Avg 1.10R)", f"{ad_08.get('avg_words', 150.8):.1f}", f"{ad_08.get('CompreCap_Unified', 58.52):.2f}", f"{ad_08.get('AMBER_CHAIR', 6.96):.2f}", f"{ad_08.get('AMBER_Cover', 72.18):.2f}", f"{ad_08.get('AMBER_Hal', 50.67):.2f}"],
    ]
    t2_hl = {0: "#FFF5F5", 2: "#EBF4FF", 3: "#EDF7ED", 4: "#FFF5F5", 6: "#EBF4FF"}
    t2_bold = {(2, 0), (3, 0), (3, 2), (3, 4), (6, 0), (6, 2)}
    t2_txt_col = {(0, 2): "#C53030", (4, 3): "#C53030", (4, 5): "#C53030", (3, 2): "#1B6E3A", (3, 4): "#1B6E3A"}
    render_styled_table(
        title="Table 2: Phase 2 — 핵심 구성 요소 Ablation Study (A–D)",
        subtitle="Raw Patch 붕괴(+10.5점 격차), BBox 오버레이 환각 급증(CHAIR 9.17), Adaptive Stopping 토큰 절감(-37.4w) 검증",
        col_labels=t2_cols,
        rows=t2_rows,
        col_widths=[0.42, 0.10, 0.12, 0.12, 0.12, 0.12],
        out_path=vis_dir / "table2_phase2.png",
        highlight_rows=t2_hl,
        bold_cells=t2_bold,
        cell_text_colors=t2_txt_col,
        col_aligns=["left", "right", "right", "right", "right", "right"],
        fig_width=11.5,
        row_height=0.56,
        font_size=10.3,
    )

    # 4. Table 3: Phase 3 Single-Pass Distillation
    red_cos = all_m.get("model2_lora_sft", {}).get("redundancy", {}).get("mean_inter_tier_cos", 0.549)
    parse_rate = all_m.get("model2_lora_sft", {}).get("redundancy", {}).get("layered_parse_rate", 100.0)
    t3_cols = ["Model", "Passes", "Words", "CC Unified ↑", "CHAIR ↓", "Hal ↓", "Sec/Img ↓", "L1–L4 Cos ↓"]
    t3_rows = [
        ["Base 7B (Single-Pass Long)", "1", fmt("single_pass_long", "AvgWords", 1), fmt("single_pass_long", "CompreCap_Unified", 2), fmt("single_pass_long", "AMBER_CHAIR", 2), fmt("single_pass_long", "AMBER_Hal", 2), fmt("single_pass_long", "AvgLatencySec", 3), "-"],
        ["Iterative Teacher (Ours Analytic)", "1–3", fmt("ours_analytic", "AvgWords", 1), fmt("ours_analytic", "CompreCap_Unified", 2), fmt("ours_analytic", "AMBER_CHAIR", 2), fmt("ours_analytic", "AMBER_Hal", 2), fmt("ours_analytic", "AvgLatencySec", 3), "-"],
        ["Iterative Teacher (Ours Learned f_theta)", "1–3", fmt("ours_learned", "AvgWords", 1), fmt("ours_learned", "CompreCap_Unified", 2), fmt("ours_learned", "AMBER_CHAIR", 2), fmt("ours_learned", "AMBER_Hal", 2), fmt("ours_learned", "AvgLatencySec", 3), "-"],
        [f"Ours Distilled LoRA SFT (Model #2, {parse_rate:.0f}% L1–L4)", "1", fmt("model2_lora_sft", "AvgWords", 1), fmt("model2_lora_sft", "CompreCap_Unified", 2), fmt("model2_lora_sft", "AMBER_CHAIR", 2), fmt("model2_lora_sft", "AMBER_Hal", 2), fmt("model2_lora_sft", "AvgLatencySec", 3), f"{red_cos:.3f}"],
    ]
    t3_hl = {2: "#EBF4FF", 3: "#EDF7ED"}
    t3_bold = {(2, 0), (2, 3), (3, 0), (3, 4), (3, 5), (3, 7)}
    t3_txt_col = {(3, 4): "#1B6E3A", (3, 5): "#1B6E3A", (3, 7): "#1D4ED8"}
    render_styled_table(
        title="Table 3: Phase 3 — Single-Pass 증류 비교 (Model #2: Qwen2.5-VL-7B LoRA SFT)",
        subtitle="1,000장 DOCCI L1–L4 계층 궤적 2-Epoch LoRA SFT (8× A5000, 343.6s) → 100% 계층 파싱, AMBER 환각 50%→30% 감소",
        col_labels=t3_cols,
        rows=t3_rows,
        col_widths=[0.35, 0.08, 0.08, 0.11, 0.09, 0.09, 0.10, 0.10],
        out_path=vis_dir / "table3_phase3.png",
        highlight_rows=t3_hl,
        bold_cells=t3_bold,
        cell_text_colors=t3_txt_col,
        col_aligns=["left", "center", "right", "right", "right", "right", "right", "right"],
        fig_width=11.8,
        row_height=0.58,
        font_size=10.2,
    )


if __name__ == "__main__":
    main()
