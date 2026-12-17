"""Generate slide-ready matplotlib visualizations for Week 7 recognizer training and evaluation.

Produces high-resolution (300 DPI) PNG charts from:
  1. PyTorch Lightning CSVLogger `metrics.csv` (training & validation loss, val_ExpRate, LR schedule).
  2. Week 7 recognition output directory (`summary.json`, `per_book_summary.json`, `ablation_summary.json`).
  3. Optional comparison directory (e.g., Team-Trained LitBTTR vs. Instructor Sample checkpoint).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean, presentation-friendly palette
BLUE = "#2563EB"
ORANGE = "#EA580C"
GREEN = "#16A34A"
PURPLE = "#7C3AED"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def parse_lightning_metrics_csv(csv_path: Path) -> dict[str, Any]:
    """Extract per-epoch train_loss, val_loss, val_ExpRate, and learning rate."""
    epochs_train: dict[int, float] = {}
    epochs_val_loss: dict[int, float] = {}
    epochs_val_exp: dict[int, float] = {}
    lr_by_step: list[tuple[int, float]] = []
    epoch_end_step: dict[int, int] = {}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step_str = (row.get("step") or "").strip()
            epoch_str = (row.get("epoch") or "").strip()
            lr_str = (row.get("lr-Adadelta") or "").strip()
            tl_str = (row.get("train_loss_epoch") or "").strip()
            vl_str = (row.get("val_loss") or "").strip()
            ve_str = (row.get("val_ExpRate") or "").strip()

            if lr_str and step_str:
                lr_by_step.append((int(float(step_str)), float(lr_str)))
            if epoch_str:
                ep = int(float(epoch_str))
                if step_str:
                    epoch_end_step[ep] = max(epoch_end_step.get(ep, -1), int(float(step_str)))
                if tl_str:
                    epochs_train[ep] = float(tl_str)
                if vl_str:
                    epochs_val_loss[ep] = float(vl_str)
                if ve_str:
                    epochs_val_exp[ep] = float(ve_str) * 100.0

    all_epochs = sorted(set(epochs_val_exp.keys()) | set(epochs_val_loss.keys()))
    lr_by_step.sort(key=lambda x: x[0])

    # Map each epoch to the LR active during that epoch
    epochs_lr: dict[int, float] = {}
    for ep in all_epochs:
        end_step = epoch_end_step.get(ep, 0)
        active_lr = lr_by_step[0][1] if lr_by_step else 1.0
        for st, lr_val in lr_by_step:
            if st < end_step:
                active_lr = lr_val
            else:
                break
        epochs_lr[ep] = active_lr

    # Identify exact epochs where LR changed
    lr_transitions: list[tuple[int, float, float]] = []
    prev_lr: float | None = None
    for ep in all_epochs:
        cur_lr = epochs_lr[ep]
        if prev_lr is not None and not np.isclose(cur_lr, prev_lr, rtol=1e-3):
            lr_transitions.append((ep, prev_lr, cur_lr))
        prev_lr = cur_lr

    return {
        "epochs": all_epochs,
        "train_loss": [epochs_train.get(ep, np.nan) for ep in all_epochs],
        "val_loss": [epochs_val_loss.get(ep, np.nan) for ep in all_epochs],
        "val_exp_pct": [epochs_val_exp.get(ep, np.nan) for ep in all_epochs],
        "lr": [epochs_lr[ep] for ep in all_epochs],
        "lr_transitions": lr_transitions,
    }


def plot_training_curves(csv_path: Path, out_path: Path, title_prefix: str = "Team LitBTTR") -> None:
    """Plot 2-panel Loss + Validation ExpRate curves with LR schedule shading."""
    _apply_clean_style()
    data = parse_lightning_metrics_csv(csv_path)
    epochs = np.array(data["epochs"], dtype=int)
    train_loss = np.array(data["train_loss"], dtype=float)
    val_loss = np.array(data["val_loss"], dtype=float)
    val_exp = np.array(data["val_exp_pct"], dtype=float)
    transitions = data["lr_transitions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)
    fig.suptitle(
        f"{title_prefix} Training Progression — TKH+MTH1200 (Train) → MTH1000 (Val), 120 Epochs",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Shaded LR regimes
    regime_bounds = [int(epochs[0])] + [t[0] for t in transitions] + [int(epochs[-1]) + 1]
    regime_lrs = [data["lr"][0]] + [t[2] for t in transitions]
    regime_colors = ["#FFFFFF", "#EFF6FF", "#F0FDF4", "#FEFCE8"]

    for ax in (ax1, ax2):
        for i, (start_ep, end_ep) in enumerate(zip(regime_bounds[:-1], regime_bounds[1:])):
            ax.axvspan(start_ep, end_ep, color=regime_colors[i % len(regime_colors)], alpha=0.65, zorder=0)
        for ep_t, old_lr, new_lr in transitions:
            ax.axvline(ep_t, color=SLATE, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)

    # --- Panel 1: Loss ---
    ax1.plot(epochs, train_loss, color=BLUE, linewidth=1.9, label="Train Loss (TKH + MTH1200)", zorder=3)
    ax1.plot(epochs, val_loss, color=ORANGE, linewidth=1.9, label="Val Loss (MTH1000)", zorder=4)

    min_vl_idx = int(np.nanargmin(val_loss))
    min_vl_ep, min_vl = int(epochs[min_vl_idx]), float(val_loss[min_vl_idx])
    ax1.scatter([min_vl_ep], [min_vl], color=RED, s=55, zorder=5)
    ax1.annotate(
        f"Min Val Loss: {min_vl:.4f}\n(Epoch {min_vl_ep})",
        xy=(min_vl_ep, min_vl),
        xytext=(min_vl_ep - 36, min_vl + 0.38),
        fontsize=9.5,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
        zorder=6,
    )

    # Regime labels near top of ax1
    y1_top = 1.15
    ax1.set_ylim(0.0, y1_top)
    ax1.set_xlim(0, int(epochs[-1]) + 2)
    for ep_t, _old_lr, new_lr in transitions:
        ax1.text(
            ep_t + 1.0,
            y1_top * 0.92,
            f"lr={new_lr:g}\n(Ep {ep_t})",
            fontsize=8.5,
            color=SLATE,
            fontweight="bold",
            va="top",
        )
    ax1.text(4, y1_top * 0.92, f"lr={regime_lrs[0]:g}", fontsize=8.5, color=SLATE, fontweight="bold", va="top")

    ax1.set_title("Bidirectional Cross-Entropy Loss (Zoomed 0–1.15)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.80))

    # --- Panel 2: Validation ExpRate (%) ---
    ax2.plot(epochs, val_exp, color=GREEN, linewidth=2.1, label="Val ExpRate (L2R Exact IDS Match %)", zorder=4)

    max_idx = int(np.nanargmax(val_exp))
    max_ep, max_val = int(epochs[max_idx]), float(val_exp[max_idx])
    ax2.scatter([max_ep], [max_val], color=RED, s=65, zorder=5)
    ax2.annotate(
        f"Best Val ExpRate: {max_val:.2f}%\n(Epoch {max_ep}, lr={data['lr'][max_idx]:g})",
        xy=(max_ep, max_val),
        xytext=(max_ep - 48, max_val - 17.5),
        fontsize=9.5,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
        zorder=6,
    )

    # Also highlight jump right after first LR drop if available
    if transitions:
        first_drop_ep = transitions[0][0]
        if first_drop_ep < len(val_exp):
            jump_val = float(val_exp[first_drop_ep])
            ax2.scatter([first_drop_ep], [jump_val], color=BLUE, s=48, zorder=5)
            ax2.annotate(
                f"LR drop → {jump_val:.2f}%\n(Ep {first_drop_ep})",
                xy=(first_drop_ep, jump_val),
                xytext=(first_drop_ep - 38, jump_val - 26.0),
                fontsize=9,
                color=BLUE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=BLUE, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
                zorder=6,
            )

    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, int(epochs[-1]) + 2)
    for ep_t, _old_lr, new_lr in transitions:
        ax2.text(ep_t + 1.0, 14, f"lr={new_lr:g}", fontsize=8.5, color=SLATE, fontweight="bold")
    ax2.text(4, 14, f"lr={regime_lrs[0]:g}", fontsize=8.5, color=SLATE, fontweight="bold")

    ax2.set_title("Validation Exact IDS Match Rate (val_ExpRate %)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Exact Sequence Accuracy (%)")
    ax2.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_decoder_ablation(ablation_path: Path, out_path: Path, model_label: str = "Team LitBTTR") -> None:
    """Plot L2R vs R2L vs Bidirectional agreement with Beam Search and Unmatched IDS %."""
    _apply_clean_style()
    ab = json.loads(ablation_path.read_text(encoding="utf-8"))
    decoders = ["l2r", "r2l", "bidirectional"]
    labels = ["L2R Greedy", "R2L Greedy", "Bidirectional\n(Ours)"]

    beam_agree = [ab["pairwise_exact_ids_agreement_pct"][d]["beam_search"] for d in decoders]
    unmatched = [ab["unmatched_ids_by_decoder"][d]["pct"] for d in decoders]
    beam_unmatched = ab["unmatched_ids_by_decoder"].get("beam_search", {}).get("pct")

    x = np.arange(len(decoders))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    bars1 = ax.bar(x - width / 2, beam_agree, width, label="Agreement with Beam Search (%) ↑", color=BLUE, zorder=3)
    bars2 = ax.bar(x + width / 2, unmatched, width, label="Unmatched IDS Rate (%) ↓", color=ORANGE, zorder=3)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.2f}%", ha="center", va="bottom", fontweight="bold", color=BLUE)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.2f}%", ha="center", va="bottom", fontweight="bold", color=ORANGE)

    if beam_unmatched is not None:
        ax.axhline(
            beam_unmatched,
            color=SLATE,
            linestyle="--",
            linewidth=1.1,
            label=f"Beam Search Reference Unmatched ({beam_unmatched:.2f}%)",
            zorder=2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(beam_agree) + 18)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"Decoder Ablation on {ab['num_crops']} Stratified NomNaOCR Crops ({model_label})",
        pad=12,
    )
    ax.legend(loc="upper left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_per_book_han_vs_nom(per_book_path: Path, out_path: Path, model_label: str = "Team LitBTTR") -> None:
    """Plot horizontal grouped bars comparing Hán (ĐVSKTT) vs Nôm (Kiều & Lục Vân Tiên) books."""
    _apply_clean_style()
    per_book: dict[str, dict[str, Any]] = json.loads(per_book_path.read_text(encoding="utf-8"))

    # Order: Hán books first, then Nôm books
    han_books = sorted([b for b in per_book if b.startswith("DVSKTT")])
    nom_books = sorted([b for b in per_book if not b.startswith("DVSKTT")])
    ordered = han_books + nom_books

    short_names = [
        b.replace("DVSKTT-", "ĐVSKTT-")
        .replace("Quyen thu", "Quyển thủ")
        .replace("Ngoai ky toan thu", "Ngoại kỷ")
        .replace("Ban ky toan thu", "Bản kỷ toàn thư")
        .replace("Ban ky thuc luc", "Bản kỷ thực lục")
        .replace("Ban ky tuc bien", "Bản kỷ tục biên")
        for b in ordered
    ]

    agreed = [per_book[b]["agreed_pct"] for b in ordered]
    unique_u = [per_book[b]["unique_unicode_pct"] for b in ordered]
    unmatched = [per_book[b]["unmatched_ids_pct"] for b in ordered]
    boxes = [per_book[b]["boxes"] for b in ordered]

    y = np.arange(len(ordered))
    h = 0.26

    fig, ax = plt.subplots(figsize=(12.2, 6.6), dpi=300)
    ax.barh(y - h, unique_u, h, label="Unique Unicode Match (%) ↑", color=GREEN, zorder=3)
    ax.barh(y, agreed, h, label="L2R = R2L Direction Agreement (%) ↑", color=BLUE, zorder=3)
    ax.barh(y + h, unmatched, h, label="Unmatched IDS (%) ↓", color=RED, zorder=3)

    for idx in range(len(ordered)):
        ax.text(unique_u[idx] + 0.8, y[idx] - h, f"{unique_u[idx]:.1f}%", va="center", fontsize=8.5, color=GREEN, fontweight="bold")
        ax.text(agreed[idx] + 0.8, y[idx], f"{agreed[idx]:.1f}%", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
        ax.text(unmatched[idx] + 0.8, y[idx] + h, f"{unmatched[idx]:.1f}%", va="center", fontsize=8.5, color=RED, fontweight="bold")

    # Separator line between Hán and Nôm groups
    if han_books and nom_books:
        sep_y = len(han_books) - 0.5
        ax.axhline(sep_y, color=SLATE, linestyle="--", linewidth=1.3, zorder=4)
        ax.text(97, sep_y - 0.25, "▲ Hán Books (ĐVSKTT)", ha="right", va="bottom", fontsize=9.5, fontweight="bold", color=SLATE)
        ax.text(97, sep_y + 0.25, "▼ Nôm Books (Zero-Shot)", ha="right", va="top", fontsize=9.5, fontweight="bold", color=PURPLE)

    ylabels = [f"{name}\n({cnt:,} boxes)" for name, cnt in zip(short_names, boxes)]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Percentage of Detected Character Boxes (%)")
    ax.set_title(f"Per-Book Recognition Behaviour: Hán vs. Zero-Shot Nôm ({model_label})", pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_summary_comparison(
    team_dir: Path,
    sample_dir: Path,
    out_path: Path,
) -> None:
    """Compare Team-Trained LitBTTR vs Instructor Sample Checkpoint on NomNaOCR & Ablation."""
    _apply_clean_style()
    t_sum = json.loads((team_dir / "summary.json").read_text(encoding="utf-8"))
    s_sum = json.loads((sample_dir / "summary.json").read_text(encoding="utf-8"))
    t_ab = json.loads((team_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    s_ab = json.loads((sample_dir / "ablation_summary.json").read_text(encoding="utf-8"))

    metrics = [
        "L2R = R2L\nAgreement ↑",
        "Unique Unicode\nMatch ↑",
        "Ambiguous\nMulti-Cand.",
        "Unmatched\nIDS ↓",
        "Bidir vs Beam\n(198 crops) ↑",
    ]
    team_vals = [
        t_sum["direction_behaviour"]["agreed_pct"],
        t_sum["unicode_composition"]["unique_unicode_match_pct"],
        t_sum["unicode_composition"]["ambiguous_multi_candidate_pct"],
        t_sum["unicode_composition"]["unmatched_ids_pct"],
        t_ab["pairwise_exact_ids_agreement_pct"]["bidirectional"]["beam_search"],
    ]
    sample_vals = [
        s_sum["direction_behaviour"]["agreed_pct"],
        s_sum["unicode_composition"]["unique_unicode_match_pct"],
        s_sum["unicode_composition"]["ambiguous_multi_candidate_pct"],
        s_sum["unicode_composition"]["unmatched_ids_pct"],
        s_ab["pairwise_exact_ids_agreement_pct"]["bidirectional"]["beam_search"],
    ]

    x = np.arange(len(metrics))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11.2, 5.4), dpi=300)
    b1 = ax.bar(x - w / 2, team_vals, w, label="Team-Trained LitBTTR (120 ep, Val 91.87%)", color=BLUE, zorder=3)
    b2 = ax.bar(x + w / 2, sample_vals, w, label="Instructor Sample Checkpoint (Reference)", color="#94A3B8", zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=SLATE)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Full NomNaOCR (465,549 Boxes): Team-Trained Model vs. Instructor Sample", pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_full_dashboard(
    csv_path: Path,
    recognition_dir: Path,
    out_path: Path,
    model_label: str = "Team-Trained LitBTTR",
) -> None:
    """Render an all-in-one 2x2 + KPI banner metrics dashboard PNG for the trained model."""
    _apply_clean_style()
    data = parse_lightning_metrics_csv(csv_path)
    summary = json.loads((recognition_dir / "summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((recognition_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    per_book = json.loads((recognition_dir / "per_book_summary.json").read_text(encoding="utf-8"))

    epochs = np.array(data["epochs"], dtype=int)
    train_loss = np.array(data["train_loss"], dtype=float)
    val_loss = np.array(data["val_loss"], dtype=float)
    val_exp = np.array(data["val_exp_pct"], dtype=float)
    transitions = data["lr_transitions"]

    fig = plt.figure(figsize=(16.5, 11.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Title
    fig.text(
        0.5,
        0.965,
        f"{model_label} — Complete Training & Evaluation Metrics Dashboard",
        ha="center",
        va="top",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.938,
        "Trained from scratch on TKH + MTH1200 (660,113 boxes)  |  Validated on MTH1000 (416,896 boxes)  |  Evaluated on NomNaOCR (465,549 boxes, 2,953 pages)",
        ha="center",
        va="top",
        fontsize=10.5,
        color=SLATE,
    )

    # Top KPI cards
    min_vl_idx = int(np.nanargmin(val_loss))
    max_ve_idx = int(np.nanargmax(val_exp))
    uni_pct = summary["unicode_composition"]["unique_unicode_match_pct"]
    uni_cnt = summary["unicode_composition"]["unique_unicode_match"]
    bidir_beam = ablation["pairwise_exact_ids_agreement_pct"]["bidirectional"]["beam_search"]
    l2r_beam = ablation["pairwise_exact_ids_agreement_pct"]["l2r"]["beam_search"]

    kpis = [
        ("Best Val ExpRate (L2R)", f"{val_exp[max_ve_idx]:.2f}%", f"Epoch {epochs[max_ve_idx]}  |  lr = {data['lr'][max_ve_idx]:g}", GREEN),
        ("Min Val Loss / Final Train", f"{val_loss[min_vl_idx]:.4f}", f"Ep {epochs[min_vl_idx]}  |  train_loss = {train_loss[-1]:.4f}", BLUE),
        ("NomNaOCR Unique Match", f"{uni_pct:.2f}%", f"{uni_cnt:,} / {summary['total_boxes']:,}  |  0 empty IDS", PURPLE),
        ("Bidir vs Beam (198 crops)", f"{bidir_beam:.2f}%", f"+{bidir_beam - l2r_beam:.2f} pp vs 1-way ({l2r_beam:.2f}%)", ORANGE),
    ]
    from matplotlib.patches import FancyBboxPatch

    card_w, card_h = 0.215, 0.088
    gap = 0.02
    start_x = (1.0 - (4 * card_w + 3 * gap)) / 2.0
    card_y = 0.825
    for idx, (label, big, sub, accent) in enumerate(kpis):
        cx = start_x + idx * (card_w + gap)
        box = FancyBboxPatch(
            (cx, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=LIGHT_BG,
            edgecolor="#CBD5E1",
            linewidth=1.1,
            transform=fig.transFigure,
        )
        fig.patches.append(box)
        fig.text(cx + 0.012, card_y + card_h - 0.014, label, fontsize=9.5, color=SLATE, fontweight="bold", va="top")
        fig.text(cx + 0.012, card_y + card_h - 0.041, big, fontsize=19, color=accent, fontweight="bold", va="top")
        fig.text(cx + 0.012, card_y + 0.011, sub, fontsize=8.5, color=SLATE, va="bottom")

    # 2x2 grid below KPI banner
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.785, bottom=0.06, wspace=0.31, hspace=0.33)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    regime_bounds = [int(epochs[0])] + [t[0] for t in transitions] + [int(epochs[-1]) + 1]
    regime_colors = ["#FFFFFF", "#EFF6FF", "#F0FDF4"]

    # Panel 1: Loss
    for i, (s_ep, e_ep) in enumerate(zip(regime_bounds[:-1], regime_bounds[1:])):
        ax1.axvspan(s_ep, e_ep, color=regime_colors[i % len(regime_colors)], alpha=0.7, zorder=0)
    for ep_t, _old, new_lr in transitions:
        ax1.axvline(ep_t, color=SLATE, linestyle=":", linewidth=1.1, zorder=2)
        ax1.text(ep_t + 1.0, 1.03, f"lr={new_lr:g}", fontsize=8.2, color=SLATE, fontweight="bold")
    ax1.plot(epochs, train_loss, color=BLUE, linewidth=1.8, label="Train Loss (TKH + MTH1200)", zorder=3)
    ax1.plot(epochs, val_loss, color=ORANGE, linewidth=1.8, label="Val Loss (MTH1000)", zorder=4)
    ax1.scatter([epochs[min_vl_idx]], [val_loss[min_vl_idx]], color=RED, s=50, zorder=5)
    ax1.annotate(
        f"Min Val Loss: {val_loss[min_vl_idx]:.4f} (Ep {epochs[min_vl_idx]})",
        xy=(epochs[min_vl_idx], val_loss[min_vl_idx]),
        xytext=(38, 0.56),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )
    ax1.set_ylim(0, 1.12)
    ax1.set_xlim(0, 121)
    ax1.set_title("1. Bidirectional Cross-Entropy Loss (Zoomed 0–1.12)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.90), fontsize=9)

    # Panel 2: Val ExpRate
    for i, (s_ep, e_ep) in enumerate(zip(regime_bounds[:-1], regime_bounds[1:])):
        ax2.axvspan(s_ep, e_ep, color=regime_colors[i % len(regime_colors)], alpha=0.7, zorder=0)
    for ep_t, _old, new_lr in transitions:
        ax2.axvline(ep_t, color=SLATE, linestyle=":", linewidth=1.1, zorder=2)
        ax2.text(ep_t + 1.0, 16, f"lr={new_lr:g}", fontsize=8.2, color=SLATE, fontweight="bold")
    ax2.plot(epochs, val_exp, color=GREEN, linewidth=2.0, label="Val ExpRate (L2R Exact IDS %)", zorder=4)
    ax2.scatter([epochs[max_ve_idx]], [val_exp[max_ve_idx]], color=RED, s=55, zorder=5)
    ax2.annotate(
        f"Best: {val_exp[max_ve_idx]:.2f}% (Ep {epochs[max_ve_idx]})",
        xy=(epochs[max_ve_idx], val_exp[max_ve_idx]),
        xytext=(72, 68),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )
    if transitions:
        e0 = transitions[0][0]
        ax2.scatter([e0], [val_exp[e0]], color=BLUE, s=45, zorder=5)
        ax2.annotate(
            f"LR→0.1: {val_exp[e0]:.2f}% (Ep {e0})",
            xy=(e0, val_exp[e0]),
            xytext=(34, 52),
            fontsize=8.5,
            fontweight="bold",
            color=BLUE,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=BLUE, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
        )
    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, 121)
    ax2.set_title("2. Validation Exact IDS Accuracy (val_ExpRate %)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(loc="lower right", fontsize=9)

    # Panel 3: NomNaOCR Output Breakdown (Stacked bars) + Ablation highlight
    uc = summary["unicode_composition"]
    db = summary["direction_behaviour"]
    l2r_win_pct = round(100.0 * db["disagreed_l2r_wins"] / summary["total_boxes"], 2)
    r2l_win_pct = round(100.0 * db["disagreed_r2l_wins"] / summary["total_boxes"], 2)

    y_pos = [1.0, 0.0]
    bar_h = 0.44
    # Row 1 (top): Unicode composition
    ax3.barh(1.0, uc["unique_unicode_match_pct"], height=bar_h, color=GREEN, label="Unique Unicode", zorder=3)
    ax3.barh(1.0, uc["ambiguous_multi_candidate_pct"], left=uc["unique_unicode_match_pct"], height=bar_h, color=AMBER, label="Multi-Candidate", zorder=3)
    ax3.barh(1.0, uc["unmatched_ids_pct"], left=uc["unique_unicode_match_pct"] + uc["ambiguous_multi_candidate_pct"], height=bar_h, color=RED, label="Unmatched IDS", zorder=3)

    ax3.text(uc["unique_unicode_match_pct"] / 2, 1.0, f"Unique\n{uc['unique_unicode_match_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax3.text(uc["unique_unicode_match_pct"] + uc["ambiguous_multi_candidate_pct"] / 2, 1.0, f"Ambig\n{uc['ambiguous_multi_candidate_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
    ax3.text(uc["unique_unicode_match_pct"] + uc["ambiguous_multi_candidate_pct"] + uc["unmatched_ids_pct"] / 2, 1.0, f"Unm.\n{uc['unmatched_ids_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)

    # Row 2 (bottom): Direction behaviour
    ax3.barh(0.0, db["agreed_pct"], height=bar_h, color=BLUE, zorder=3)
    ax3.barh(0.0, l2r_win_pct, left=db["agreed_pct"], height=bar_h, color="#60A5FA", zorder=3)
    ax3.barh(0.0, r2l_win_pct, left=db["agreed_pct"] + l2r_win_pct, height=bar_h, color=PURPLE, zorder=3)

    ax3.text(db["agreed_pct"] / 2, 0.0, f"L2R = R2L Agreed\n{db['agreed_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax3.text(db["agreed_pct"] + l2r_win_pct / 2, 0.0, f"L2R\n{l2r_win_pct:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
    ax3.text(db["agreed_pct"] + l2r_win_pct + r2l_win_pct / 2, 0.0, f"R2L\n{r2l_win_pct:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(["Unicode\nLookup", "Bidirectional\nAgreement"], fontweight="bold")
    ax3.set_xlim(0, 100)
    ax3.set_ylim(-0.62, 1.52)
    ax3.set_xlabel("Share of All 465,549 Detected Character Boxes (%)")
    ax3.set_title("3. Full NomNaOCR Breakdown (Dedup −91.95% · 640 boxes/s)")
    ax3.text(
        50,
        -0.46,
        f"Ablation (198 crops):  L2R = {l2r_beam:.2f}%   |   R2L = {ablation['pairwise_exact_ids_agreement_pct']['r2l']['beam_search']:.2f}%   →   Bidirectional = {bidir_beam:.2f}% (+{bidir_beam - l2r_beam:.2f} pp)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#93C5FD", lw=0.9),
    )

    # Panel 4: Per-book Hán vs Zero-Shot Nôm (Unique % vs Unmatched %)
    han_books = sorted([b for b in per_book if b.startswith("DVSKTT")])
    nom_books = sorted([b for b in per_book if not b.startswith("DVSKTT")])
    ordered = han_books + nom_books
    short = [
        b.replace("DVSKTT-", "ĐVSKTT-")
        .replace("Quyen thu", "Q.thủ")
        .replace("Ngoai ky toan thu", "Ngoại kỷ")
        .replace("Ban ky toan thu", "B.kỷ toàn thư")
        .replace("Ban ky thuc luc", "B.kỷ thực lục")
        .replace("Ban ky tuc bien", "B.kỷ tục biên")
        .replace("Tale of Kieu ", "Kiều ")
        for b in ordered
    ]
    y_b = np.arange(len(ordered))
    bh = 0.34
    u_vals = [per_book[b]["unique_unicode_pct"] for b in ordered]
    unm_vals = [per_book[b]["unmatched_ids_pct"] for b in ordered]

    ax4.barh(y_b - bh / 2, u_vals, bh, color=GREEN, label="Unique Unicode (%) ↑", zorder=3)
    ax4.barh(y_b + bh / 2, unm_vals, bh, color=RED, label="Unmatched IDS (%) ↓", zorder=3)
    for idx in range(len(ordered)):
        ax4.text(u_vals[idx] + 0.9, y_b[idx] - bh / 2, f"{u_vals[idx]:.1f}%", va="center", fontsize=8.0, color=GREEN, fontweight="bold")
        ax4.text(unm_vals[idx] + 0.9, y_b[idx] + bh / 2, f"{unm_vals[idx]:.1f}%", va="center", fontsize=8.0, color=RED, fontweight="bold")

    sep = len(han_books) - 0.5
    ax4.axhline(sep, color=SLATE, linestyle="--", linewidth=1.1, zorder=4)
    ax4.text(105, sep - 0.18, "▲ Hán", ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)
    ax4.text(105, sep + 0.18, "▼ Nôm (Zero-Shot)", ha="right", va="top", fontsize=8.4, fontweight="bold", color=PURPLE)

    ax4.set_yticks(y_b)
    ax4.set_yticklabels(short, fontsize=8.6)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 107)
    ax4.set_xlabel("Percentage (%)")
    ax4.set_title("4. Per-Book Domain Gap: Hán vs. Zero-Shot Nôm")
    ax4.legend(loc="lower right", fontsize=8.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Week 7 training & recognition visualizations.")
    parser.add_argument("--metrics-csv", type=Path, default=None, help="Lightning CSVLogger metrics.csv path.")
    parser.add_argument("--recognition-dir", type=Path, default=None, help="Week 7 recognition prediction directory.")
    parser.add_argument("--compare-dir", type=Path, default=None, help="Optional reference recognition directory for side-by-side comparison.")
    parser.add_argument("--model-label", default="Team LitBTTR", help="Display label for the model in chart titles.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write PNG charts.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if args.metrics_csv and args.metrics_csv.exists():
        p = args.output_dir / "01_recognizer_training_curves.png"
        plot_training_curves(args.metrics_csv, p, title_prefix=args.model_label)
        generated.append(p)

    if args.recognition_dir:
        ab_path = args.recognition_dir / "ablation_summary.json"
        if ab_path.exists():
            p = args.output_dir / "02_decoder_ablation.png"
            plot_decoder_ablation(ab_path, p, model_label=args.model_label)
            generated.append(p)

        pb_path = args.recognition_dir / "per_book_summary.json"
        if pb_path.exists():
            p = args.output_dir / "03_per_book_han_vs_nom.png"
            plot_per_book_han_vs_nom(pb_path, p, model_label=args.model_label)
            generated.append(p)

        if args.compare_dir and (args.recognition_dir / "summary.json").exists() and (args.compare_dir / "summary.json").exists():
            p = args.output_dir / "04_team_vs_sample_comparison.png"
            plot_summary_comparison(args.recognition_dir, args.compare_dir, p)
            generated.append(p)

        if (
            args.metrics_csv
            and args.metrics_csv.exists()
            and (args.recognition_dir / "summary.json").exists()
            and ab_path.exists()
            and pb_path.exists()
        ):
            p = args.output_dir / "05_team_model_metrics_dashboard.png"
            plot_full_dashboard(args.metrics_csv, args.recognition_dir, p, model_label=args.model_label)
            generated.append(p)

    for p in generated:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
