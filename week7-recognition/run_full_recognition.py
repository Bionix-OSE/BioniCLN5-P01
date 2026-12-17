"""Run the full Week 7 bidirectional recognition pipeline across the Week 4 detector handoff.

Reads the Week 4 detector manifest (accounting for every source page, including
pages with zero boxes), crops and preprocesses each box in memory, decodes in
GPU batches with ``batched_bidirectional_greedy``, deduplicates token sequences
before reverse IDS->Unicode lookup, and writes JSONL predictions + summary.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
import torch

from decoder import (
    batched_bidirectional_greedy,
    compose_deduplicated_sequences,
)


def _load_crop_helpers(team_repo_root: Path):
    w6_dir = str((team_repo_root / "week6-recognition").resolve())
    if w6_dir not in sys.path:
        sys.path.insert(0, w6_dir)
    from crop_characters import compute_crop_boxes, parse_yolo_label_file

    return parse_yolo_label_file, compute_crop_boxes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Private recognition YAML config.")
    parser.add_argument("--course-repo", type=Path, required=True, help="Path to project-ws2026 checkout.")
    parser.add_argument("--lab-workspace", type=Path, required=True, help="Path to LAB_WORKSPACE directory.")
    parser.add_argument(
        "--handoff-manifest",
        type=Path,
        required=True,
        help="Path to Week 4 detector manifest.json.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override paths.outputs from YAML.")
    parser.add_argument("--batch-size", type=int, default=256, help="GPU decode batch size (default: 256).")
    parser.add_argument("--max-length", type=int, default=None, help="Override inference.max_length from YAML.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Length normalization exponent (default: 1.0).")
    parser.add_argument("--limit-pages", type=int, default=0, help="Optional page limit for smoke testing (0 = all).")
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

    sos_idx = config.sos_idx
    eos_idx = config.eos_idx
    pad_idx = int(config.model["pad_idx"])
    max_length = args.max_length if args.max_length is not None else int(config.inference.get("max_length", 63))
    expand_ratio = float(config.preprocessing.get("expand_ratio", 1.2))
    output_dir = (args.output_dir or config.paths["outputs"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    handoff_manifest = json.loads(args.handoff_manifest.read_text(encoding="utf-8"))
    pages = handoff_manifest["pages"]
    if args.limit_pages > 0:
        pages = pages[: args.limit_pages]

    images_root = Path(handoff_manifest["source_images"])
    labels_root = args.handoff_manifest.parent / "labels"

    print(
        f"Starting full Week 7 recognition on {len(pages):,} pages "
        f"(batch_size={args.batch_size}, max_length={max_length}, alpha={args.alpha})",
        flush=True,
    )

    # Stream pages -> accumulate GPU batches -> collect raw decoded results in memory
    # (465k compact dicts take ~300 MB RAM, enabling true corpus-wide deduplication!)
    pending_meta: list[dict[str, Any]] = []
    pending_tensors: list[torch.Tensor] = []

    all_meta: list[dict[str, Any]] = []
    all_decoded: list[dict[str, Any]] = []
    pages_summary: list[dict[str, Any]] = []

    def _flush_batch() -> None:
        if not pending_tensors:
            return
        batch_tensor = torch.stack(pending_tensors, dim=0)
        decoded = batched_bidirectional_greedy(
            lit_model,
            batch_tensor,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_length=max_length,
            alpha=args.alpha,
        )
        all_meta.extend(pending_meta)
        all_decoded.extend(decoded)
        pending_meta.clear()
        pending_tensors.clear()

    empty_pages = 0
    for page_idx, page_entry in enumerate(pages, start=1):
        page_id = page_entry["page_id"]
        image_path = images_root / page_entry["image"]
        label_path = labels_root / page_entry["labels"]

        detections = parse_yolo_label_file(label_path)
        pages_summary.append(
            {
                "page_id": page_id,
                "image": page_entry["image"],
                "labels": page_entry["labels"],
                "box_count": len(detections),
                "empty_page": len(detections) == 0,
            }
        )
        if not detections:
            empty_pages += 1
            continue

        with Image.open(image_path) as src_img:
            rgb = src_img.convert("RGB")
            width, height = rgb.size
            for det in detections:
                pixel_box, expanded_box = compute_crop_boxes(
                    det.normalized_box, width, height, expand_ratio=expand_ratio
                )
                crop_img = rgb.crop(expanded_box)
                rec_crop = RecognitionCrop(
                    page_id=page_id,
                    box_id=det.box_id,
                    image_path=image_path,
                    class_id=det.class_id,
                    confidence=det.confidence,
                    normalized_box=det.normalized_box,
                    pixel_box=pixel_box,
                    expanded_box=expanded_box,
                    image=crop_img,
                )
                pending_tensors.append(preprocess(rec_crop, config))
                pending_meta.append(
                    {
                        "page_id": page_id,
                        "box_id": det.box_id,
                        "normalized_box": [round(v, 6) for v in det.normalized_box],
                        "pixel_box": list(pixel_box),
                        "expanded_box": list(expanded_box),
                        "detector_confidence": round(det.confidence, 6) if det.confidence is not None else None,
                    }
                )
                if len(pending_tensors) >= args.batch_size:
                    _flush_batch()

        if page_idx % 200 == 0 or page_idx == len(pages):
            elapsed = time.time() - t0
            total_done = len(all_decoded) + len(pending_tensors)
            rate = total_done / max(elapsed, 1e-6)
            print(
                f"Pages {page_idx:,}/{len(pages):,} | boxes={total_done:,} | "
                f"elapsed={elapsed:.1f}s ({rate:.0f} boxes/s)",
                flush=True,
            )

    _flush_batch()
    decode_elapsed = time.time() - t0
    print(f"Finished GPU decoding {len(all_decoded):,} boxes in {decode_elapsed:.1f}s. Running deduplicated lookup...", flush=True)

    # Corpus-wide deduplication before IDS composition and Unicode candidate lookup
    chosen_sequences = [d["tokens"] for d in all_decoded]
    resolved, num_unique = compose_deduplicated_sequences(chosen_sequences, vocabulary, rev_map)

    # Compute summary statistics and write predictions.jsonl
    agreed_count = 0
    disagree_l2r_wins = 0
    disagree_r2l_wins = 0
    unique_match_count = 0
    ambiguous_match_count = 0
    unmatched_count = 0
    ids_counter: Counter[str] = Counter()
    char_counter: Counter[str] = Counter()

    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for meta, dec, (ids_str, candidates) in zip(all_meta, all_decoded, resolved):
            if dec["agreed"]:
                agreed_count += 1
            elif dec["best"] == "l2r":
                disagree_l2r_wins += 1
            else:
                disagree_r2l_wins += 1

            n_cands = len(candidates)
            if n_cands == 0:
                unmatched_count += 1
            elif n_cands == 1:
                unique_match_count += 1
                char_counter[candidates[0]] += 1
            else:
                ambiguous_match_count += 1
                char_counter["/".join(candidates)] += 1

            ids_counter[ids_str] += 1

            record = {
                **meta,
                "best_direction": dec["best"],
                "agreed": dec["agreed"],
                "l2r": dec["l2r"].as_dict(),
                "r2l": dec["r2l"].as_dict(),
                "tokens": list(dec["tokens"]),
                "ids": ids_str,
                "unicode_candidates": list(candidates),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    pages_manifest_path = output_dir / "pages_manifest.json"
    pages_manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "week07-recognition-pages",
                "handoff_manifest": str(args.handoff_manifest.resolve()),
                "total_pages": len(pages_summary),
                "empty_pages": empty_pages,
                "total_boxes": len(all_decoded),
                "pages": pages_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    total_boxes = len(all_decoded)
    disagree_total = disagree_l2r_wins + disagree_r2l_wins
    total_elapsed = time.time() - t0
    summary = {
        "total_pages": len(pages_summary),
        "empty_pages": empty_pages,
        "total_boxes": total_boxes,
        "batch_size": args.batch_size,
        "max_length": max_length,
        "alpha": args.alpha,
        "elapsed_seconds": round(total_elapsed, 2),
        "boxes_per_second": round(total_boxes / max(total_elapsed, 1e-6), 1),
        "deduplication": {
            "total_boxes": total_boxes,
            "unique_token_sequences": num_unique,
            "lookup_reduction_ratio": round(1.0 - (num_unique / max(total_boxes, 1)), 4),
            "avg_boxes_per_unique_sequence": round(total_boxes / max(num_unique, 1), 2),
        },
        "direction_behaviour": {
            "agreed": agreed_count,
            "agreed_pct": round(100.0 * agreed_count / max(total_boxes, 1), 2),
            "disagreed": disagree_total,
            "disagreed_pct": round(100.0 * disagree_total / max(total_boxes, 1), 2),
            "disagreed_l2r_wins": disagree_l2r_wins,
            "disagreed_r2l_wins": disagree_r2l_wins,
            "disagreed_l2r_win_share_pct": round(100.0 * disagree_l2r_wins / max(disagree_total, 1), 2),
            "disagreed_r2l_win_share_pct": round(100.0 * disagree_r2l_wins / max(disagree_total, 1), 2),
        },
        "unicode_composition": {
            "unique_unicode_match": unique_match_count,
            "unique_unicode_match_pct": round(100.0 * unique_match_count / max(total_boxes, 1), 2),
            "ambiguous_multi_candidate": ambiguous_match_count,
            "ambiguous_multi_candidate_pct": round(100.0 * ambiguous_match_count / max(total_boxes, 1), 2),
            "unmatched_ids": unmatched_count,
            "unmatched_ids_pct": round(100.0 * unmatched_count / max(total_boxes, 1), 2),
        },
        "top_20_frequent_characters": [
            {"character": ch, "count": cnt} for ch, cnt in char_counter.most_common(20)
        ],
        "top_20_frequent_ids": [
            {"ids": s, "count": cnt, "candidates": list(rev_map.get(s, ()))}
            for s, cnt in ids_counter.most_common(20)
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== WEEK 7 FULL-CORPUS SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
