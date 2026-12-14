"""Week 7 decoder ablation, representative error/example audit, and visual demo.

Produces:
1. Decoder ablation on 200 stratified NomNaOCR crops comparing:
   L2R-only, R2L-only, Bidirectional greedy, and LitBTTR ``beam_search``.
2. Representative examples (unique matches, ambiguous multi-candidate IDS,
   unmatched IDS, and L2R vs R2L disagreements) from the full 2,953-page run.
3. High-resolution combined Detection + Recognition demo PNGs for iconic pages
   using NomNaTong / HanaMinA / HanaMinB fonts.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
import torch

from decoder import (
    batched_bidirectional_greedy,
    compose_deduplicated_sequences,
)


def _load_crop_helpers(team_repo_root: Path):
    w6_dir = str((team_repo_root / "week6_recognition").resolve())
    if w6_dir not in sys.path:
        sys.path.insert(0, w6_dir)
    from crop_characters import compute_crop_boxes, parse_yolo_label_file

    return parse_yolo_label_file, compute_crop_boxes


def setup_nom_fonts(nom_ids_root: Path) -> None:
    assets_dir = nom_ids_root / "assets"
    for fname in ("NomNaTong-Regular.ttf", "HanaMinA.ttf", "HanaMinB.ttf"):
        fpath = assets_dir / fname
        if fpath.is_file():
            fm.fontManager.addfont(str(fpath))
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams["font.family"] = ["Nom Na Tong", "HanaMinA", "HanaMinB", "DejaVu Sans"]


def render_page_demo(
    page_id: str,
    image_path: Path,
    page_records: list[dict],
    output_path: Path,
) -> None:
    """Render side-by-side Detection boxes (left) and Spatial Recognition output (right)."""
    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
        w, h = rgb.size

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 10), dpi=160)
    ax_l.imshow(rgb)
    ax_l.set_title(f"YOLO Detection ({len(page_records)} boxes)\n{page_id}", fontsize=12)
    ax_l.axis("off")

    # Right panel: faint manuscript background + recognized Unicode characters at box centers
    ax_r.imshow(rgb, alpha=0.18)
    ax_r.set_xlim(0, w)
    ax_r.set_ylim(h, 0)
    ax_r.set_title("Bidirectional LitBTTR Recognition\n(Green: unique | Orange: multi-candidate | Red: unmatched IDS)", fontsize=11)
    ax_r.axis("off")

    # Estimate font size from median box height
    heights = [max(1, r["pixel_box"][3] - r["pixel_box"][1]) for r in page_records] or [24]
    med_h = sorted(heights)[len(heights) // 2]
    font_pt = max(6.5, min(14.0, med_h * 0.42))

    counts = Counter()
    for rec in page_records:
        x1, y1, x2, y2 = rec["pixel_box"]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        cands = rec["unicode_candidates"]
        if len(cands) == 1:
            color = "#1b8a3b"
            label = cands[0]
            counts["unique"] += 1
        elif len(cands) > 1:
            color = "#d97706"
            label = cands[0]
            counts["ambiguous"] += 1
        else:
            color = "#dc2626"
            label = "?"
            counts["unmatched"] += 1

        rect = patches.Rectangle((x1, y1), bw, bh, linewidth=0.8, edgecolor=color, facecolor="none")
        ax_l.add_patch(rect)

        ax_r.text(
            cx,
            cy,
            label,
            color=color,
            fontsize=font_pt,
            ha="center",
            va="center",
            fontweight="normal",
        )

    fig.suptitle(
        f"Combined Detection + Recognition Demo — {page_id}  "
        f"(Unique: {counts['unique']}, Multi-candidate: {counts['ambiguous']}, Unmatched: {counts['unmatched']})",
        fontsize=13,
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--course-repo", type=Path, required=True)
    parser.add_argument("--lab-workspace", type=Path, required=True)
    parser.add_argument("--handoff-manifest", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--ablation-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main(argv: list[str] | None = None) -> int:
    t0 = time.time()
    args = build_parser().parse_args(argv)
    os.environ["LAB_WORKSPACE"] = str(args.lab_workspace.resolve())
    os.environ["COURSE_REPOSITORY"] = str(args.course_repo.resolve())

    course_src = str((args.course_repo / "src").resolve())
    if course_src not in sys.path:
        sys.path.insert(0, course_src)

    team_repo_root = Path(__file__).resolve().parents[1]
    parse_yolo_label_file, compute_crop_boxes = _load_crop_helpers(team_repo_root)

    from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary, reverse_ids
    from nom_ocr_lab.recognition_runtime import (
        RecognitionCrop,
        RecognizerRuntime,
        load_config,
        preprocess,
    )

    config = load_config(args.config, require_files=True)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    ids_map = load_expanded_ids(config.paths["expanded_ids"])
    rev_map = reverse_ids(ids_map)
    runtime = RecognizerRuntime(config)
    lit_model = runtime.backend.model
    device = next(lit_model.parameters()).device

    sos_idx = config.sos_idx
    eos_idx = config.eos_idx
    pad_idx = int(config.model["pad_idx"])
    max_length = int(config.inference.get("max_length", 63))
    expand_ratio = float(config.preprocessing.get("expand_ratio", 1.2))

    # ------------------------------------------------------------------
    # 1. Stratified Decoder Ablation (L2R vs R2L vs Bidirectional vs Beam)
    # ------------------------------------------------------------------
    handoff = json.loads(args.handoff_manifest.read_text(encoding="utf-8"))
    images_root = Path(handoff["source_images"])
    labels_root = args.handoff_manifest.parent / "labels"

    by_book: dict[str, list[dict]] = defaultdict(list)
    for p in handoff["pages"]:
        book = p["page_id"].split("/", 1)[0]
        by_book[book].append(p)

    rng = random.Random(args.seed)
    books = sorted(by_book.keys())
    per_book = max(1, args.ablation_samples // len(books))

    ablation_crops: list[torch.Tensor] = []
    ablation_meta: list[dict] = []
    for book in books:
        book_pages = list(by_book[book])
        rng.shuffle(book_pages)
        collected = 0
        for p in book_pages:
            if collected >= per_book:
                break
            dets = parse_yolo_label_file(labels_root / p["labels"])
            if not dets:
                continue
            pick = rng.sample(dets, min(4, len(dets), per_book - collected))
            img_path = images_root / p["image"]
            with Image.open(img_path) as src:
                rgb = src.convert("RGB")
                w, h = rgb.size
                for det in pick:
                    px, ex = compute_crop_boxes(det.normalized_box, w, h, expand_ratio=expand_ratio)
                    rec_crop = RecognitionCrop(
                        page_id=p["page_id"],
                        box_id=det.box_id,
                        image_path=img_path,
                        class_id=det.class_id,
                        confidence=det.confidence,
                        normalized_box=det.normalized_box,
                        pixel_box=px,
                        expanded_box=ex,
                        image=rgb.crop(ex),
                    )
                    ablation_crops.append(preprocess(rec_crop, config))
                    ablation_meta.append({"book": book, "page_id": p["page_id"], "box_id": det.box_id})
                    collected += 1

    print(f"[1/3] Running ablation on {len(ablation_crops)} stratified crops across {len(books)} books...", flush=True)
    batch_tensor = torch.stack(ablation_crops, dim=0)
    bi_results = []
    for start in range(0, len(ablation_crops), 64):
        bi_results.extend(
            batched_bidirectional_greedy(
                lit_model,
                batch_tensor[start : start + 64],
                sos_idx=sos_idx,
                eos_idx=eos_idx,
                pad_idx=pad_idx,
                max_length=max_length,
            )
        )

    # Beam search (one image at a time, as in evaluate.ipynb)
    beam_tokens = []
    with torch.no_grad():
        for i in range(len(ablation_crops)):
            img_gpu = batch_tensor[i].to(device)
            beam_tokens.append(tuple(int(x) for x in lit_model.beam_search(img_gpu)))

    decoders = {
        "l2r": [r["l2r"].tokens for r in bi_results],
        "r2l": [r["r2l"].tokens for r in bi_results],
        "bidirectional": [r["tokens"] for r in bi_results],
        "beam_search": beam_tokens,
    }
    resolved_by_dec = {
        name: compose_deduplicated_sequences(seqs, vocabulary, rev_map)[0]
        for name, seqs in decoders.items()
    }

    n = len(ablation_crops)
    agreed = sum(1 for r in bi_results if r["agreed"])
    disagreed = n - agreed
    dis_l2r = sum(1 for r in bi_results if (not r["agreed"]) and r["best"] == "l2r")
    dis_r2l = sum(1 for r in bi_results if (not r["agreed"]) and r["best"] == "r2l")

    pairwise_ids_agreement = {}
    names = list(decoders.keys())
    for a in names:
        pairwise_ids_agreement[a] = {}
        for b in names:
            eq = sum(
                1
                for (ids_a, _), (ids_b, _) in zip(resolved_by_dec[a], resolved_by_dec[b])
                if ids_a == ids_b
            )
            pairwise_ids_agreement[a][b] = round(100.0 * eq / max(n, 1), 2)

    unmatched_share = {}
    for name in names:
        unm = sum(1 for _, cands in resolved_by_dec[name] if len(cands) == 0)
        unmatched_share[name] = {"count": unm, "pct": round(100.0 * unm / max(n, 1), 2)}

    # Collect instructive disagreement examples from ablation
    disagreement_examples = []
    for i, r in enumerate(bi_results):
        if not r["agreed"] and len(disagreement_examples) < 15:
            l_ids, l_c = resolved_by_dec["l2r"][i]
            r_ids, r_c = resolved_by_dec["r2l"][i]
            b_ids, b_c = resolved_by_dec["beam_search"][i]
            disagreement_examples.append(
                {
                    **ablation_meta[i],
                    "winner": r["best"],
                    "l2r_ids": l_ids,
                    "l2r_candidates": list(l_c),
                    "l2r_score": round(r["l2r"].score, 4),
                    "r2l_ids": r_ids,
                    "r2l_candidates": list(r_c),
                    "r2l_score": round(r["r2l"].score, 4),
                    "beam_ids": b_ids,
                    "beam_candidates": list(b_c),
                    "winner_matches_beam": (l_ids if r["best"] == "l2r" else r_ids) == b_ids,
                }
            )

    ablation_payload = {
        "num_crops": n,
        "books_sampled": books,
        "seed": args.seed,
        "l2r_vs_r2l": {
            "agreed": agreed,
            "agreed_pct": round(100.0 * agreed / max(n, 1), 2),
            "disagreed": disagreed,
            "disagreed_pct": round(100.0 * disagreed / max(n, 1), 2),
            "disagreed_l2r_wins": dis_l2r,
            "disagreed_r2l_wins": dis_r2l,
        },
        "pairwise_exact_ids_agreement_pct": pairwise_ids_agreement,
        "unmatched_ids_by_decoder": unmatched_share,
        "disagreement_examples": disagreement_examples,
    }
    ablation_path = args.predictions_dir / "ablation_summary.json"
    ablation_path.write_text(json.dumps(ablation_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ablation summary -> {ablation_path}", flush=True)

    # ------------------------------------------------------------------
    # 2. Extract representative examples & render combined visual demos
    # ------------------------------------------------------------------
    print("[2/3] Scanning predictions.jsonl for representative examples and demo pages...", flush=True)
    pred_jsonl = args.predictions_dir / "predictions.jsonl"
    pages_manifest = json.loads((args.predictions_dir / "pages_manifest.json").read_text(encoding="utf-8"))

    # Pick 3 iconic demo pages (Kieu 1871 Nôm, DVSKTT Hán, Luc Van Tien Nôm)
    lvt_first = next((p["page_id"] for p in pages_manifest["pages"] if p["page_id"].startswith("Luc Van Tien/")), None)
    demo_page_ids = ["Tale of Kieu 1871/page001", "DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a"]
    if lvt_first:
        demo_page_ids.append(lvt_first)
    demo_page_set = set(demo_page_ids)
    demo_records: dict[str, list[dict]] = defaultdict(list)

    rep_unique: list[dict] = []
    rep_ambiguous: list[dict] = []
    rep_unmatched: list[dict] = []
    rep_disagree_r2l_wins: list[dict] = []

    with pred_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            pid = rec["page_id"]
            if pid in demo_page_set:
                demo_records[pid].append(rec)

            cands = rec["unicode_candidates"]
            if len(rep_unique) < 15 and pid == "Tale of Kieu 1871/page001" and len(cands) == 1 and rec["agreed"]:
                rep_unique.append(rec)
            elif len(rep_ambiguous) < 15 and len(cands) >= 2 and rec["agreed"]:
                rep_ambiguous.append(rec)
            elif len(rep_unmatched) < 15 and len(cands) == 0 and len(rec["ids"]) >= 3:
                rep_unmatched.append(rec)
            elif len(rep_disagree_r2l_wins) < 15 and (not rec["agreed"]) and rec["best_direction"] == "r2l" and len(cands) >= 1:
                rep_disagree_r2l_wins.append(rec)

    def _compact(r: dict) -> dict:
        return {
            "page_id": r["page_id"],
            "box_id": r["box_id"],
            "detector_confidence": r["detector_confidence"],
            "best_direction": r["best_direction"],
            "agreed": r["agreed"],
            "ids": r["ids"],
            "unicode_candidates": r["unicode_candidates"],
            "l2r_score": r["l2r"]["score"],
            "r2l_score": r["r2l"]["score"],
        }

    examples_payload = {
        "unique_match_examples": [_compact(r) for r in rep_unique],
        "ambiguous_multi_candidate_examples": [_compact(r) for r in rep_ambiguous],
        "unmatched_ids_examples": [_compact(r) for r in rep_unmatched],
        "r2l_wins_disagreement_examples": [_compact(r) for r in rep_disagree_r2l_wins],
    }
    examples_path = args.predictions_dir / "representative_examples.json"
    examples_path.write_text(json.dumps(examples_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 3. Render combined Detection + Recognition demo PNGs
    print("[3/3] Rendering combined Detection + Recognition visual demo PNGs...", flush=True)
    setup_nom_fonts(args.lab_workspace / "models/nom-ids")
    demo_dir = args.predictions_dir / "demo"
    demo_outputs = []
    for pid in demo_page_ids:
        slug = pid.replace("/", "__").replace(" ", "_")
        out_png = demo_dir / f"{slug}_det_rec_demo.png"
        render_page_demo(pid, images_root / f"{pid}.jpg", demo_records[pid], out_png)
        demo_outputs.append(str(out_png))
        print(f"  Rendered demo -> {out_png} ({len(demo_records[pid])} boxes)", flush=True)

    print(f"Completed ablation + examples + demos in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
