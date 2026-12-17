"""Generate a crisp, slide-ready 300-DPI architecture diagram of how LitBTTR reads a character.

Illustrates the complete 5-stage recognition pipeline:
  1. Crop & Preprocess (YOLO box -> expand 1.2x -> invert -> 128x128)
  2. Visual Encoder (DenseNet + 2D PosEnc, encoded ONCE per crop)
  3. Bidirectional Transformer Decoder (L2R + R2L + Cross-Rescoring)
  4. Deduplication & Reverse IDS Lookup (vocab_ids.txt -> ids_exp.txt)
  5. Unicode Output & Color-Coded Spatial Rendering (Green / Orange / Red)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt


def setup_fonts(nom_ids_root: Path | None) -> None:
    if nom_ids_root is not None:
        assets = nom_ids_root / "assets"
        for fname in ("NomNaTong-Regular.ttf", "HanaMinA.ttf", "HanaMinB.ttf"):
            fpath = assets / fname
            if fpath.is_file():
                fm.fontManager.addfont(str(fpath))
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = ["DejaVu Sans", "HanaMinA", "HanaMinB", "Nom Na Tong"]


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.6,
    radius: float = 0.014,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = "#475569",
    lw: float = 1.8,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def render_pipeline_diagram(out_path: Path, nom_ids_root: Path | None = None) -> None:
    setup_fonts(nom_ids_root)

    fig, ax = plt.subplots(figsize=(16.8, 9.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Palette
    NAVY = "#0F172A"
    SLATE = "#475569"
    BLUE = "#2563EB"
    BLUE_BG = "#EFF6FF"
    INDIGO = "#4F46E5"
    INDIGO_BG = "#EEF2FF"
    PURPLE = "#7C3AED"
    PURPLE_BG = "#F5F3FF"
    TEAL = "#0D9488"
    TEAL_BG = "#F0FDFA"
    GREEN = "#16A34A"
    GREEN_BG = "#F0FDF4"
    AMBER = "#D97706"
    AMBER_BG = "#FFFBEB"
    RED = "#DC2626"
    RED_BG = "#FEF2F2"

    # Header
    ax.text(
        0.5,
        0.955,
        "How Our Model Reads a Hán–Nôm Character — End-to-End IDS Recognition Pipeline",
        ha="center",
        va="top",
        fontsize=17.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.916,
        "Instead of classifying 100,000+ whole characters directly, LitBTTR reads stroke geometry into an IDS 'LEGO formula' (472 tokens) and reverse-looks up Unicode.",
        ha="center",
        va="top",
        fontsize=10.5,
        color=SLATE,
    )

    # =========================================================================
    # STAGE 1: Input & Preprocessing (x: 0.025 -> 0.175)
    # =========================================================================
    s1_x, s1_y, s1_w, s1_h = 0.025, 0.25, 0.155, 0.61
    draw_box(ax, s1_x, s1_y, s1_w, s1_h, fc=BLUE_BG, ec=BLUE, lw=1.8)
    draw_box(ax, s1_x + 0.012, s1_y + s1_h - 0.055, s1_w - 0.024, 0.042, fc=BLUE, ec=BLUE, radius=0.008, zorder=3)
    ax.text(s1_x + s1_w / 2, s1_y + s1_h - 0.034, "1. Input & Preprocess", ha="center", va="center", color="white", fontsize=10.2, fontweight="bold", zorder=4)

    # Mini boxes inside Stage 1
    draw_box(ax, s1_x + 0.014, 0.66, s1_w - 0.028, 0.125, fc="white", ec="#93C5FD", lw=1.2, zorder=3)
    ax.text(s1_x + s1_w / 2, 0.752, "YOLOv11n Box", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(s1_x + s1_w / 2, 0.714, "pixel_box [x1,y1,x2,y2]\nExpand margin ×1.2", ha="center", va="center", fontsize=8.3, color=SLATE, zorder=4)

    draw_arrow(ax, (s1_x + s1_w / 2, 0.655), (s1_x + s1_w / 2, 0.612), color=BLUE, lw=1.5)

    draw_box(ax, s1_x + 0.014, 0.455, s1_w - 0.028, 0.150, fc="white", ec="#93C5FD", lw=1.2, zorder=3)
    ax.text(s1_x + s1_w / 2, 0.575, "Crop Normalization", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s1_x + s1_w / 2,
        0.510,
        "• Grayscale & Invert\n  (white ink on black)\n• Resize → 128 × 128\n• Pixel scale [0, 1]",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
        zorder=4,
    )

    draw_arrow(ax, (s1_x + s1_w / 2, 0.450), (s1_x + s1_w / 2, 0.405), color=BLUE, lw=1.5)

    # Visual mock of inverted crop
    draw_box(ax, s1_x + 0.032, 0.275, s1_w - 0.064, 0.122, fc="#111827", ec=BLUE, lw=1.4, zorder=3)
    ax.text(s1_x + s1_w / 2, 0.348, "彼", ha="center", va="center", fontsize=28, color="white", zorder=4)
    ax.text(s1_x + s1_w / 2, 0.292, "128×128 tensor", ha="center", va="center", fontsize=7.8, color="#93C5FD", fontweight="bold", zorder=4)

    # =========================================================================
    # STAGE 2: Visual Encoder (x: 0.210 -> 0.365)
    # =========================================================================
    s2_x, s2_y, s2_w, s2_h = 0.210, 0.25, 0.155, 0.61
    draw_box(ax, s2_x, s2_y, s2_w, s2_h, fc=INDIGO_BG, ec=INDIGO, lw=1.8)
    draw_box(ax, s2_x + 0.012, s2_y + s2_h - 0.055, s2_w - 0.024, 0.042, fc=INDIGO, ec=INDIGO, radius=0.008, zorder=3)
    ax.text(s2_x + s2_w / 2, s2_y + s2_h - 0.034, "2. Visual Encoder", ha="center", va="center", color="white", fontsize=10.2, fontweight="bold", zorder=4)

    draw_box(ax, s2_x + 0.014, 0.625, s2_w - 0.028, 0.160, fc="white", ec="#A5B4FC", lw=1.2, zorder=3)
    ax.text(s2_x + s2_w / 2, 0.752, "DenseNet Backbone", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s2_x + s2_w / 2,
        0.682,
        "• 16 layers, growth=24\n• Extracts strokes,\n  corners & radicals\n• Output: d_model=256",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
        zorder=4,
    )

    draw_arrow(ax, (s2_x + s2_w / 2, 0.620), (s2_x + s2_w / 2, 0.575), color=INDIGO, lw=1.5)

    draw_box(ax, s2_x + 0.014, 0.435, s2_w - 0.028, 0.132, fc="white", ec="#A5B4FC", lw=1.2, zorder=3)
    ax.text(s2_x + s2_w / 2, 0.535, "2D Positional Enc.", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s2_x + s2_w / 2,
        0.478,
        "Tags spatial layout:\nleft / right / top / bottom\n(for ⿰, ⿱, ⿴ ...)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
        zorder=4,
    )

    # Optimization badge
    draw_box(ax, s2_x + 0.014, 0.275, s2_w - 0.028, 0.125, fc="#312E81", ec="#312E81", lw=1.2, zorder=3)
    ax.text(s2_x + s2_w / 2, 0.362, "GPU Optimization", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#C7D2FE", zorder=4)
    ax.text(
        s2_x + s2_w / 2,
        0.312,
        "Encoded ONCE per crop\nReused by all 4 decoder\npasses (640 boxes/s)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="white",
        zorder=4,
    )

    # Arrow Stage 1 -> Stage 2
    draw_arrow(ax, (s1_x + s1_w + 0.004, 0.55), (s2_x - 0.004, 0.55), color=NAVY, lw=2.1)

    # =========================================================================
    # STAGE 3: Bidirectional Transformer Decoder (x: 0.395 -> 0.655)
    # =========================================================================
    s3_x, s3_y, s3_w, s3_h = 0.395, 0.25, 0.260, 0.61
    draw_box(ax, s3_x, s3_y, s3_w, s3_h, fc=PURPLE_BG, ec=PURPLE, lw=1.8)
    draw_box(ax, s3_x + 0.012, s3_y + s3_h - 0.055, s3_w - 0.024, 0.042, fc=PURPLE, ec=PURPLE, radius=0.008, zorder=3)
    ax.text(s3_x + s3_w / 2, s3_y + s3_h - 0.034, "3. Bidirectional Decoder (LitBTTR)", ha="center", va="center", color="white", fontsize=10.0, fontweight="bold", zorder=4)

    # Cross-Attention subtitle
    ax.text(
        s3_x + s3_w / 2,
        0.782,
        "3 layers · 8 heads · 472-token logits · Cross-Attention",
        ha="center",
        va="center",
        fontsize=8.0,
        color=PURPLE,
        fontweight="bold",
        zorder=4,
    )

    # Branch A: L2R
    draw_box(ax, s3_x + 0.015, 0.630, s3_w - 0.030, 0.128, fc="white", ec=BLUE, lw=1.4, zorder=3)
    ax.text(s3_x + 0.025, 0.735, "Branch A — Left-to-Right (L2R Greedy)", ha="left", va="center", fontsize=8.6, fontweight="bold", color=BLUE, zorder=4)
    ax.text(s3_x + s3_w / 2, 0.690, "<sos> → ⿰ → 彳 → 皮 → <eos>", ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY, zorder=4)
    ax.text(s3_x + s3_w / 2, 0.650, "Hypothesis Y_L2R  +  log-prob own_L2R", ha="center", va="center", fontsize=7.9, color=SLATE, zorder=4)

    # Branch B: R2L
    draw_box(ax, s3_x + 0.015, 0.475, s3_w - 0.030, 0.128, fc="white", ec=PURPLE, lw=1.4, zorder=3)
    ax.text(s3_x + 0.025, 0.580, "Branch B — Right-to-Left (R2L Greedy)", ha="left", va="center", fontsize=8.6, fontweight="bold", color=PURPLE, zorder=4)
    ax.text(s3_x + s3_w / 2, 0.535, "<eos> → 皮 → 彳 → ⿰ → <sos>", ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY, zorder=4)
    ax.text(s3_x + s3_w / 2, 0.495, "Reversed to Y_R2L  +  log-prob own_R2L", ha="center", va="center", fontsize=7.9, color=SLATE, zorder=4)

    draw_arrow(ax, (s3_x + s3_w * 0.35, 0.470), (s3_x + s3_w * 0.35, 0.432), color=BLUE, lw=1.5)
    draw_arrow(ax, (s3_x + s3_w * 0.65, 0.470), (s3_x + s3_w * 0.65, 0.432), color=PURPLE, lw=1.5)

    # Cross-rescoring box
    draw_box(ax, s3_x + 0.015, 0.275, s3_w - 0.030, 0.150, fc="#FAF5FF", ec=PURPLE, lw=1.5, zorder=3)
    ax.text(s3_x + s3_w / 2, 0.400, "Cross-Rescoring & Winner Selection", ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s3_x + s3_w / 2,
        0.348,
        "Cross-score: R2L(Y_L2R) & L2R(Y_R2L)\nscore = (own + cross) / max(len, 1)^α",
        ha="center",
        va="center",
        fontsize=8.1,
        color=SLATE,
        zorder=4,
    )
    ax.text(
        s3_x + s3_w / 2,
        0.296,
        "Pick higher score (+12.63 pp vs 1-way!)",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=PURPLE,
        zorder=4,
    )

    # Arrows Stage 2 -> Stage 3 (cleanly to left edge of Stage 3)
    draw_arrow(ax, (s2_x + s2_w + 0.004, 0.61), (s3_x - 0.004, 0.68), color=BLUE, lw=1.9)
    draw_arrow(ax, (s2_x + s2_w + 0.004, 0.54), (s3_x - 0.004, 0.54), color=PURPLE, lw=1.9)

    # =========================================================================
    # STAGE 4: Deduplication & Reverse IDS Lookup (x: 0.685 -> 0.825)
    # =========================================================================
    s4_x, s4_y, s4_w, s4_h = 0.685, 0.25, 0.140, 0.61
    draw_box(ax, s4_x, s4_y, s4_w, s4_h, fc=TEAL_BG, ec=TEAL, lw=1.8)
    draw_box(ax, s4_x + 0.010, s4_y + s4_h - 0.055, s4_w - 0.020, 0.042, fc=TEAL, ec=TEAL, radius=0.008, zorder=3)
    ax.text(s4_x + s4_w / 2, s4_y + s4_h - 0.034, "4. IDS → Unicode", ha="center", va="center", color="white", fontsize=10.0, fontweight="bold", zorder=4)

    draw_box(ax, s4_x + 0.012, 0.640, s4_w - 0.024, 0.145, fc="white", ec="#5EEAD4", lw=1.2, zorder=3)
    ax.text(s4_x + s4_w / 2, 0.755, "Deduplication", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s4_x + s4_w / 2,
        0.692,
        "465,549 boxes\n→ 37,485 unique\n(−91.95% lookups)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
        zorder=4,
    )

    draw_arrow(ax, (s4_x + s4_w / 2, 0.635), (s4_x + s4_w / 2, 0.592), color=TEAL, lw=1.5)

    draw_box(ax, s4_x + 0.012, 0.455, s4_w - 0.024, 0.130, fc="white", ec="#5EEAD4", lw=1.2, zorder=3)
    ax.text(s4_x + s4_w / 2, 0.556, "vocab_ids.txt", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s4_x + s4_w / 2,
        0.500,
        "IDs (3..471) → IDS\n[27, 152, 231]\n→ \"⿰彳皮\"",
        ha="center",
        va="center",
        fontsize=8.3,
        color=SLATE,
        zorder=4,
    )

    draw_arrow(ax, (s4_x + s4_w / 2, 0.450), (s4_x + s4_w / 2, 0.408), color=TEAL, lw=1.5)

    draw_box(ax, s4_x + 0.012, 0.275, s4_w - 0.024, 0.125, fc="white", ec="#5EEAD4", lw=1.2, zorder=3)
    ax.text(s4_x + s4_w / 2, 0.372, "Reverse ids_exp.txt", ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY, zorder=4)
    ax.text(
        s4_x + s4_w / 2,
        0.318,
        "102,409 Hán–Nôm\nZero-Shot capable!\n\"⿰彳皮\" → ['彼']",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
        zorder=4,
    )

    # Arrow Stage 3 -> Stage 4 (clean straight horizontal arrow)
    draw_arrow(ax, (s3_x + s3_w + 0.004, 0.55), (s4_x - 0.004, 0.55), color=NAVY, lw=2.1)

    # =========================================================================
    # STAGE 5: Output & Spatial Rendering (x: 0.850 -> 0.980)
    # =========================================================================
    s5_x, s5_y, s5_w, s5_h = 0.850, 0.25, 0.130, 0.61
    draw_box(ax, s5_x, s5_y, s5_w, s5_h, fc="#F8FAFC", ec=SLATE, lw=1.8)
    draw_box(ax, s5_x + 0.008, s5_y + s5_h - 0.055, s5_w - 0.016, 0.042, fc=NAVY, ec=NAVY, radius=0.008, zorder=3)
    ax.text(s5_x + s5_w / 2, s5_y + s5_h - 0.034, "5. Output & Demo", ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=4)

    # 3 outcome cards
    draw_box(ax, s5_x + 0.010, 0.660, s5_w - 0.020, 0.125, fc=GREEN_BG, ec=GREEN, lw=1.4, zorder=3)
    ax.text(s5_x + s5_w / 2, 0.758, "1 Match (77.1%)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=GREEN, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.716, "彼   𡈙", ha="center", va="center", fontsize=15, color=GREEN, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.676, "Unique Unicode", ha="center", va="center", fontsize=7.6, color=SLATE, zorder=4)

    draw_box(ax, s5_x + 0.010, 0.515, s5_w - 0.020, 0.125, fc=AMBER_BG, ec=AMBER, lw=1.4, zorder=3)
    ax.text(s5_x + s5_w / 2, 0.613, "≥2 Matches (9.7%)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=AMBER, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.571, "來 / 來", ha="center", va="center", fontsize=14, color=AMBER, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.531, "Multi-candidate", ha="center", va="center", fontsize=7.6, color=SLATE, zorder=4)

    draw_box(ax, s5_x + 0.010, 0.370, s5_w - 0.020, 0.125, fc=RED_BG, ec=RED, lw=1.4, zorder=3)
    ax.text(s5_x + s5_w / 2, 0.468, "0 Match (13.2%)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=RED, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.425, "?", ha="center", va="center", fontsize=18, fontweight="bold", color=RED, zorder=4)
    ax.text(s5_x + s5_w / 2, 0.386, "Unmatched IDS", ha="center", va="center", fontsize=7.6, color=SLATE, zorder=4)

    # Spatial placement footer inside Stage 5
    draw_box(ax, s5_x + 0.010, 0.275, s5_w - 0.020, 0.078, fc="white", ec="#CBD5E1", lw=1.1, zorder=3)
    ax.text(
        s5_x + s5_w / 2,
        0.314,
        "Place at (cx, cy)\non 18% faded page\n(NomNaTong font)",
        ha="center",
        va="center",
        fontsize=7.6,
        color=NAVY,
        fontweight="bold",
        zorder=4,
    )

    # Arrows Stage 4 -> Stage 5 (clean fan from center-right edge)
    draw_arrow(ax, (s4_x + s4_w + 0.004, 0.58), (s5_x - 0.004, 0.72), color=GREEN, lw=1.6)
    draw_arrow(ax, (s4_x + s4_w + 0.004, 0.55), (s5_x - 0.004, 0.58), color=AMBER, lw=1.6)
    draw_arrow(ax, (s4_x + s4_w + 0.004, 0.52), (s5_x - 0.004, 0.43), color=RED, lw=1.6)

    # =========================================================================
    # BOTTOM EXAMPLE STRIP: Concrete Zero-Shot Nôm Walkthrough
    # =========================================================================
    draw_box(ax, 0.025, 0.045, 0.955, 0.165, fc="#F8FAFC", ec="#CBD5E1", lw=1.4)
    ax.text(
        0.042,
        0.182,
        "Concrete Walkthrough — How Zero-Shot Nôm Recognition Works (Trained ONLY on Chinese TKH+MTH1200 → Reads Unseen Nôm!)",
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=NAVY,
    )

    steps = [
        ("Crop from\nLục Vân Tiên", "𡈙", "#111827", "white", True),
        ("DenseNet + 2D PE\nEncodes strokes", "256-dim\nfeature map", INDIGO_BG, INDIGO, False),
        ("L2R & R2L Decode\n+ Cross-Rescore", "⿴囗⿹⑦灬", PURPLE_BG, PURPLE, True),
        ("Reverse Lookup\nin ids_exp.txt", "1 exact match\n(102,409 entries)", TEAL_BG, TEAL, False),
        ("Printed at (cx, cy)\non Demo Page", "𡈙  (Green)", GREEN_BG, GREEN, True),
    ]
    bx0, bw, bh, bgap = 0.042, 0.160, 0.102, 0.030
    by = 0.062
    for idx, (top_lbl, val_txt, bgc, fgc, is_cjk) in enumerate(steps):
        bx = bx0 + idx * (bw + bgap)
        draw_box(ax, bx, by, bw, bh, fc=bgc, ec=fgc if bgc != "#111827" else BLUE, lw=1.3, radius=0.010, zorder=3)
        ax.text(
            bx + bw / 2,
            by + bh - 0.024,
            top_lbl,
            ha="center",
            va="center",
            fontsize=7.8,
            color="#CBD5E1" if bgc == "#111827" else SLATE,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            bx + bw / 2,
            by + 0.028,
            val_txt,
            ha="center",
            va="center",
            fontsize=14.0 if is_cjk else 9.2,
            fontweight="bold",
            color=fgc,
            zorder=4,
        )
        if idx < len(steps) - 1:
            draw_arrow(ax, (bx + bw + 0.004, by + bh / 2), (bx + bw + bgap - 0.004, by + bh / 2), color=SLATE, lw=1.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved pipeline diagram -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nom-ids-root", type=Path, default=None, help="Path to nom-ids repo containing assets/*.ttf")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path.")
    args = parser.parse_args()
    render_pipeline_diagram(args.output, nom_ids_root=args.nom_ids_root)


if __name__ == "__main__":
    main()
