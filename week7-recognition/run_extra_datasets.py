"""Run Week 7 bidirectional LitBTTR recognition across the extra shared datasets
and produce a unified cross-dataset summary (including ground-truth IDS &
character accuracy on labeled datasets).

Datasets evaluated:
1. ``nom-detection-testset`` (86 pages, 13,549 YOLO boxes — unlabeled)
2. ``nakagawalab`` (47 pages, 13,078 YOLO boxes with ``class_mapping.txt`` GT labels)
3. ``MTH1000`` (1,000 pages, 420,548 pixel boxes with ``label_char`` GT labels)

Combined with the already-computed full ``NomNaOCR`` (2,953 pages, 465,549 boxes)
results into ``all_datasets_summary.json``.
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
    from crop_characters import compute_crop_boxes

    return compute_crop_boxes


def _crop_expanded_xyxy(
    xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
    expand_ratio: float = 1.2,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = expand_ratio * max(bw, bh)
    ex1 = max(0, min(width - 1, int(round(cx - side / 2.0))))
    ey1 = max(0, min(height - 1, int(round(cy - side / 2.0))))
    ex2 = max(ex1 + 1, min(width, int(round(cx + side / 2.0))))
    ey2 = max(ey1 + 1, min(height, int(round(cy + side / 2.0))))
    return (ex1, ey1, ex2, ey2)


def _load_nakagawa_mapping(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            try:
                cid = int(parts[0])
            except ValueError:
                continue
            ch = parts[2].strip()
            if len(ch) == 1:
                mapping[cid] = ch
    return mapping


def _find_image_map(images_dir: Path) -> dict[str, Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return {
        p.stem: p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in suffixes
    }


def evaluate_dataset(
    name: str,
    page_items: list[tuple[str, Path, list[tuple[int, tuple[int, int, int, int], str | None]]]],
    *,
    lit_model: Any,
    config: Any,
    preprocess_fn: Any,
    crop_cls: Any,
    vocabulary: list[str],
    ids_map: dict[str, str],
    rev_map: dict[str, tuple[str, ...]],
    output_dir: Path,
    batch_size: int,
    max_length: int,
    alpha: float,
    save_jsonl: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    sos_idx = config.sos_idx
    eos_idx = config.eos_idx
    pad_idx = int(config.model["pad_idx"])

    pending_meta: list[dict[str, Any]] = []
    pending_tensors: list[torch.Tensor] = []
    all_meta: list[dict[str, Any]] = []
    all_decoded: list[dict[str, Any]] = []

    def _flush() -> None:
        if not pending_tensors:
            return
        batch_t = torch.stack(pending_tensors, dim=0)
        dec = batched_bidirectional_greedy(
            lit_model,
            batch_t,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_length=max_length,
            alpha=alpha,
        )
        all_meta.extend(pending_meta)
        all_decoded.extend(dec)
        pending_meta.clear()
        pending_tensors.clear()

    total_pages = len(page_items)
    for page_idx, (page_id, img_path, boxes) in enumerate(page_items, start=1):
        if not boxes:
            continue
        with Image.open(img_path) as src:
            rgb = src.convert("RGB")
            w, h = rgb.size
            for box_id, exp_box, gt_char in boxes:
                crop_img = rgb.crop(exp_box)
                rec_crop = crop_cls(
                    page_id=page_id,
                    box_id=box_id,
                    image_path=img_path,
                    class_id=0,
                    confidence=None,
                    normalized_box=(0.0, 0.0, 0.0, 0.0),
                    pixel_box=exp_box,
                    expanded_box=exp_box,
                    image=crop_img,
                )
                pending_tensors.append(preprocess_fn(rec_crop, config))
                pending_meta.append(
                    {
                        "page_id": page_id,
                        "box_id": box_id,
                        "expanded_box": list(exp_box),
                        "gt_char": gt_char,
                    }
                )
                if len(pending_tensors) >= batch_size:
                    _flush()

        if page_idx % 100 == 0 or page_idx == total_pages:
            done = len(all_decoded) + len(pending_tensors)
            elapsed = time.time() - t0
            print(
                f"[{name}] Pages {page_idx:,}/{total_pages:,} | boxes={done:,} | "
                f"elapsed={elapsed:.1f}s ({done / max(elapsed, 1e-6):.0f} boxes/s)",
                flush=True,
            )

    _flush()

    # Deduplicated IDS & Unicode lookup for Bidirectional, L2R-only, and R2L-only
    bi_resolved, num_unique = compose_deduplicated_sequences(
        [d["tokens"] for d in all_decoded], vocabulary, rev_map
    )
    l2r_resolved, _ = compose_deduplicated_sequences(
        [d["l2r"].tokens for d in all_decoded], vocabulary, rev_map
    )
    r2l_resolved, _ = compose_deduplicated_sequences(
        [d["r2l"].tokens for d in all_decoded], vocabulary, rev_map
    )

    total_boxes = len(all_decoded)
    agreed = 0
    dis_l2r = 0
    dis_r2l = 0
    unique_m = 0
    ambig_m = 0
    unmatched_m = 0

    # Ground-truth evaluation counters (only when gt_char is present and covered in ids_exp.txt)
    gt_total = 0
    gt_covered = 0
    acc_ids_exact = Counter()       # Exact expanded IDS string match
    acc_char_in_cands = Counter()   # GT char in predicted Unicode candidates (handles variants cleanly)
    acc_char_top1 = Counter()       # GT char == candidates[0]

    ds_dir = output_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    jsonl_handle = (ds_dir / "predictions.jsonl").open("w", encoding="utf-8") if save_jsonl else None

    try:
        for meta, dec, (bi_ids, bi_cands), (l_ids, l_cands), (r_ids, r_cands) in zip(
            all_meta, all_decoded, bi_resolved, l2r_resolved, r2l_resolved
        ):
            if dec["agreed"]:
                agreed += 1
            elif dec["best"] == "l2r":
                dis_l2r += 1
            else:
                dis_r2l += 1

            if len(bi_cands) == 0:
                unmatched_m += 1
            elif len(bi_cands) == 1:
                unique_m += 1
            else:
                ambig_m += 1

            gt_char = meta["gt_char"]
            gt_ids = ids_map.get(gt_char) if gt_char else None
            if gt_char:
                gt_total += 1
                if gt_ids is not None:
                    gt_covered += 1
                    for tag, p_ids, p_cands in (
                        ("l2r", l_ids, l_cands),
                        ("r2l", r_ids, r_cands),
                        ("bidirectional", bi_ids, bi_cands),
                    ):
                        if p_ids == gt_ids:
                            acc_ids_exact[tag] += 1
                        if gt_char in p_cands:
                            acc_char_in_cands[tag] += 1
                        if p_cands and p_cands[0] == gt_char:
                            acc_char_top1[tag] += 1

            if jsonl_handle is not None:
                row = {
                    "page_id": meta["page_id"],
                    "box_id": meta["box_id"],
                    "expanded_box": meta["expanded_box"],
                    "best_direction": dec["best"],
                    "agreed": dec["agreed"],
                    "ids": bi_ids,
                    "unicode_candidates": list(bi_cands),
                    "l2r_score": round(dec["l2r"].score, 4),
                    "r2l_score": round(dec["r2l"].score, 4),
                }
                if gt_char is not None:
                    row["gt_char"] = gt_char
                    row["gt_ids"] = gt_ids
                jsonl_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()

    dis_total = dis_l2r + dis_r2l
    elapsed = time.time() - t0
    result: dict[str, Any] = {
        "dataset": name,
        "pages": total_pages,
        "boxes": total_boxes,
        "elapsed_seconds": round(elapsed, 2),
        "boxes_per_second": round(total_boxes / max(elapsed, 1e-6), 1),
        "unique_token_sequences": num_unique,
        "dedup_reduction_pct": round(100.0 * (1.0 - num_unique / max(total_boxes, 1)), 2),
        "agreed_pct": round(100.0 * agreed / max(total_boxes, 1), 2),
        "disagreed_r2l_win_pct": round(100.0 * dis_r2l / max(dis_total, 1), 2),
        "unique_unicode_pct": round(100.0 * unique_m / max(total_boxes, 1), 2),
        "ambiguous_pct": round(100.0 * ambig_m / max(total_boxes, 1), 2),
        "unmatched_ids_pct": round(100.0 * unmatched_m / max(total_boxes, 1), 2),
    }
    if gt_total > 0:
        result["ground_truth_eval"] = {
            "gt_labeled_boxes": gt_total,
            "gt_in_ids_dict": gt_covered,
            "gt_ids_coverage_pct": round(100.0 * gt_covered / max(gt_total, 1), 2),
            "ids_exact_match_pct": {
                tag: round(100.0 * acc_ids_exact[tag] / max(gt_covered, 1), 2)
                for tag in ("l2r", "r2l", "bidirectional")
            },
            "char_in_candidates_pct": {
                tag: round(100.0 * acc_char_in_cands[tag] / max(gt_covered, 1), 2)
                for tag in ("l2r", "r2l", "bidirectional")
            },
            "char_top1_pct": {
                tag: round(100.0 * acc_char_top1[tag] / max(gt_covered, 1), 2)
                for tag in ("l2r", "r2l", "bidirectional")
            },
        }

    (ds_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[{name}] Done: {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--course-repo", type=Path, required=True)
    parser.add_argument("--lab-workspace", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, default=Path("/data/shared/project2026"))
    parser.add_argument("--nomnaocr-summary", type=Path, required=True)
    parser.add_argument("--nomnaocr-per-book", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=63)
    parser.add_argument("--alpha", type=float, default=1.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["LAB_WORKSPACE"] = str(args.lab_workspace.resolve())
    os.environ["COURSE_REPOSITORY"] = str(args.course_repo.resolve())

    course_src = str((args.course_repo / "src").resolve())
    if course_src not in sys.path:
        sys.path.insert(0, course_src)

    team_repo_root = Path(__file__).resolve().parents[1]
    compute_crop_boxes = _load_crop_helpers(team_repo_root)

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
    expand_ratio = float(config.preprocessing.get("expand_ratio", 1.2))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1) nom-detection-testset (86 pages, YOLO normalized boxes, unlabeled)
    testset_root = args.shared_root / "nom-detection-testset"
    testset_imgs = _find_image_map(testset_root / "images")
    testset_items = []
    for lbl_path in sorted((testset_root / "labels").glob("*.txt")):
        img_path = testset_imgs.get(lbl_path.stem)
        if not img_path:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        boxes = []
        for idx, line in enumerate(lbl_path.read_text(encoding="utf-8-sig").splitlines()):
            parts = line.split()
            if len(parts) < 5:
                continue
            xc, yc, nw, nh = (float(v) for v in parts[1:5])
            _, exp_box = compute_crop_boxes((xc, yc, nw, nh), w, h, expand_ratio=expand_ratio)
            boxes.append((idx, exp_box, None))
        testset_items.append((lbl_path.stem, img_path, boxes))

    res_testset = evaluate_dataset(
        "nom-detection-testset",
        testset_items,
        lit_model=lit_model,
        config=config,
        preprocess_fn=preprocess,
        crop_cls=RecognitionCrop,
        vocabulary=vocabulary,
        ids_map=ids_map,
        rev_map=rev_map,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        alpha=args.alpha,
        save_jsonl=True,
    )

    # 2) nakagawalab (47 pages, YOLO normalized boxes + class_mapping.txt GT characters!)
    naka_root = args.shared_root / "nakagawalab"
    naka_map = _load_nakagawa_mapping(naka_root / "class_mapping.txt")
    naka_imgs = _find_image_map(naka_root / "images")
    naka_items = []
    for lbl_path in sorted((naka_root / "labels").glob("*.txt")):
        img_path = naka_imgs.get(lbl_path.stem)
        if not img_path:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        boxes = []
        for idx, line in enumerate(lbl_path.read_text(encoding="utf-8-sig").splitlines()):
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, nw, nh = (float(v) for v in parts[1:5])
            _, exp_box = compute_crop_boxes((xc, yc, nw, nh), w, h, expand_ratio=expand_ratio)
            boxes.append((idx, exp_box, naka_map.get(cid)))
        naka_items.append((lbl_path.stem, img_path, boxes))

    res_naka = evaluate_dataset(
        "nakagawalab",
        naka_items,
        lit_model=lit_model,
        config=config,
        preprocess_fn=preprocess,
        crop_cls=RecognitionCrop,
        vocabulary=vocabulary,
        ids_map=ids_map,
        rev_map=rev_map,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        alpha=args.alpha,
        save_jsonl=True,
    )

    # 3) MTH1000 (1,000 pages, pixel xyxy boxes + GT Chinese characters in label_char!)
    mth_root = args.shared_root / "tkh-mth2k2/MTH1000"
    mth_imgs = _find_image_map(mth_root / "images")
    mth_items = []
    for lbl_path in sorted((mth_root / "label_char").glob("*.txt")):
        img_path = mth_imgs.get(lbl_path.stem)
        if not img_path:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        boxes = []
        for idx, line in enumerate(lbl_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()):
            parts = line.split()
            if len(parts) < 5:
                continue
            ch = parts[0].strip()
            try:
                x1, y1, x2, y2 = (float(v) for v in parts[1:5])
            except ValueError:
                continue
            exp_box = _crop_expanded_xyxy((x1, y1, x2, y2), w, h, expand_ratio=expand_ratio)
            boxes.append((idx, exp_box, ch if len(ch) == 1 else None))
        mth_items.append((lbl_path.stem, img_path, boxes))

    res_mth = evaluate_dataset(
        "MTH1000",
        mth_items,
        lit_model=lit_model,
        config=config,
        preprocess_fn=preprocess,
        crop_cls=RecognitionCrop,
        vocabulary=vocabulary,
        ids_map=ids_map,
        rev_map=rev_map,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        alpha=args.alpha,
        save_jsonl=True,
    )

    # Combine with full NomNaOCR summary
    nomna_sum = json.loads(args.nomnaocr_summary.read_text(encoding="utf-8"))
    nomna_books = json.loads(args.nomnaocr_per_book.read_text(encoding="utf-8"))

    master = {
        "datasets": {
            "NomNaOCR_full": {
                "pages": nomna_sum["total_pages"],
                "boxes": nomna_sum["total_boxes"],
                "unique_token_sequences": nomna_sum["deduplication"]["unique_token_sequences"],
                "dedup_reduction_pct": round(100.0 * nomna_sum["deduplication"]["lookup_reduction_ratio"], 2),
                "agreed_pct": nomna_sum["direction_behaviour"]["agreed_pct"],
                "disagreed_r2l_win_pct": nomna_sum["direction_behaviour"]["disagreed_r2l_win_share_pct"],
                "unique_unicode_pct": nomna_sum["unicode_composition"]["unique_unicode_match_pct"],
                "ambiguous_pct": nomna_sum["unicode_composition"]["ambiguous_multi_candidate_pct"],
                "unmatched_ids_pct": nomna_sum["unicode_composition"]["unmatched_ids_pct"],
                "per_book": nomna_books,
            },
            "nom-detection-testset": res_testset,
            "nakagawalab": res_naka,
            "MTH1000": res_mth,
        }
    }
    master_path = args.output_dir / "all_datasets_summary.json"
    master_path.write_text(json.dumps(master, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved unified summary -> {master_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
