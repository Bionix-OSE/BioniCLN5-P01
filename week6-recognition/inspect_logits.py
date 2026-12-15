"""Week 6 Recognition II: Logits inspection and LitBTTR forward pass.

Covers all Week 6 tasks:
1. Validate the tiny hand-crafted logits example (softmax & argmax).
2. Load vocab_ids.txt in exact checkpoint order without reordering.
3. Run LitBTTR teacher-forced forward pass on raw un-inverted historical Chinese
   crops (cropped directly from MTH1000/images with 1.2x square expansion) and
   Nôm crops (rendered NomNaTong reference glyphs + real NomNaOCR detector boxes),
   comparing L2R ([<sos>]), multi-step prefixes, and R2L ([<eos>]).
4. Export unlabeled RGB crops for one full page from the Week 4 detector handoff
   and produce the per-box JSONL top-token reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from crop_characters import compute_crop_boxes, export_page_crops, iter_page_crops


SPECIAL_TOKENS = {0: "<pad>", 1: "<sos>", 2: "<eos>"}

# Five reference Chinese characters from raw un-inverted MTH1000/images (black on white)
RAW_MTH1000_SAMPLES = (
    ("mth1000_raw_xiu", "休", "06-V008P0195.png", (2951.0, 4589.51, 3014.0, 4645.51)),
    ("mth1000_raw_hao", "好", "03-V001P0021.png", (125.28, 586.03, 210.19, 676.51)),
    ("mth1000_raw_zi", "字", "01-V001P000C.png", (225.0, 892.0, 286.0, 968.0)),
    ("mth1000_raw_ming", "明", "009.jpg", (480.0, 720.0, 528.0, 795.0)),
    ("mth1000_raw_lin", "林", "01-V001P000D.png", (949.0, 928.0, 1007.0, 1009.0)),
)

# Five visually verified authentic Chữ Nôm characters from NomNaOCR (Tale of Kieu 1871/page001.jpg)
# Opening lines: "Trăm năm trong cõi người (𠊛) ta (些) / Chữ (𡨸) tài chữ mệnh khéo là ghét (恄) nhau (饒)"
RAW_NOMNAOCR_NOM_SAMPLES = (
    ("kieu1871_nguoi", "𠊛", "Tale of Kieu 1871/page001.jpg", (0.930163, 0.293424, 0.067502, 0.058436)),
    ("kieu1871_ta", "些", "Tale of Kieu 1871/page001.jpg", (0.929425, 0.345176, 0.059938, 0.039755)),
    ("kieu1871_chu", "𡨸", "Tale of Kieu 1871/page001.jpg", (0.932925, 0.493875, 0.064975, 0.056817)),
    ("kieu1871_ghet", "恄", "Tale of Kieu 1871/page001.jpg", (0.936091, 0.876281, 0.060990, 0.055238)),
    ("kieu1871_nhau", "饒", "Tale of Kieu 1871/page001.jpg", (0.936239, 0.938997, 0.065557, 0.065885)),
)


def crop_expanded_yolo_box(
    image: Image.Image,
    normalized_xywh: tuple[float, float, float, float],
    expand_ratio: float = 1.2,
) -> Image.Image:
    """Crop a 1.2x expanded square around a normalized YOLO xywh box."""
    rgb = image.convert("RGB")
    _px, expanded = compute_crop_boxes(normalized_xywh, rgb.width, rgb.height, expand_ratio=expand_ratio)
    return rgb.crop(expanded)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_id_to_str(token_id: int, vocabulary: Sequence[str]) -> str:
    if token_id in SPECIAL_TOKENS:
        return SPECIAL_TOKENS[token_id]
    idx = token_id - 3
    if 0 <= idx < len(vocabulary):
        return vocabulary[idx]
    return f"<unk:{token_id}>"


def token_str_to_id(token: str, vocabulary: Sequence[str]) -> int:
    for tid, name in SPECIAL_TOKENS.items():
        if token == name:
            return tid
    return vocabulary.index(token) + 3


def validate_tiny_logits() -> dict[str, object]:
    """Reproduce and verify the Week 6 tiny logits hand calculation."""
    vocabulary = ["<pad>", "<sos>", "<eos>", "⿰", "木"]
    logits = np.array(
        [[-2.0, -3.0, -4.0, 3.0, 1.0], [-1.0, -3.0, 4.0, 0.5, 1.0]],
        dtype=np.float64,
    )
    steps = []
    for step, row in enumerate(logits):
        row_max = float(row.max())
        shifted = row - row_max
        exps = np.exp(shifted)
        probs = exps / exps.sum()
        arg = int(row.argmax())
        steps.append(
            {
                "step": step,
                "raw_logits": row.tolist(),
                "max": row_max,
                "shifted": shifted.tolist(),
                "probabilities": [round(float(p), 6) for p in probs],
                "argmax_id": arg,
                "argmax_token": vocabulary[arg],
                "argmax_prob": round(float(probs[arg]), 6),
            }
        )
    assert int(logits[0].argmax()) == 3
    assert int(logits[1].argmax()) == 2
    assert np.allclose([sum(s["probabilities"]) for s in steps], 1.0, atol=1e-5)
    return {"vocabulary": vocabulary, "steps": steps, "passed": True}


def crop_expanded_square(
    image: Image.Image,
    xyxy: tuple[float, float, float, float],
    expand_ratio: float = 1.2,
) -> Image.Image:
    """Crop a 1.2x expanded square around a pixel xyxy box, clipped to image bounds."""
    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = expand_ratio * max(1.0, x2 - x1, y2 - y1)
    w, h = image.size
    ex1 = max(0, min(w - 1, int(round(cx - side / 2.0))))
    ey1 = max(0, min(h - 1, int(round(cy - side / 2.0))))
    ex2 = max(ex1 + 1, min(w, int(round(cx + side / 2.0))))
    ey2 = max(ey1 + 1, min(h, int(round(cy + side / 2.0))))
    return image.convert("RGB").crop((ex1, ey1, ex2, ey2))


def render_reference_glyph(char: str, font_path: Path, size: int = 128) -> Image.Image:
    """Render a clean black-on-white RGB glyph image for diagnostic inspection."""
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(font_path), int(size * 0.78))
    bbox = draw.textbbox((0, 0), char, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) / 2 - bbox[0]
    y = (size - h) / 2 - bbox[1]
    draw.text((x, y), char, fill=(0, 0, 0), font=font)
    return canvas


def top_k_from_row(logit_row: torch.Tensor, vocabulary: Sequence[str], k: int = 5) -> list[dict[str, object]]:
    probs = torch.softmax(logit_row.float(), dim=-1)
    top = torch.topk(logit_row.float(), k)
    results = []
    for val, idx in zip(top.values.tolist(), top.indices.tolist()):
        results.append(
            {
                "token_id": int(idx),
                "token": token_id_to_str(int(idx), vocabulary),
                "logit": round(float(val), 4),
                "probability": round(float(probs[int(idx)].item()), 4),
            }
        )
    return results


def inspect_labeled_samples(
    samples: list[tuple[str, str, Image.Image, str]],
    runtime,
    config,
    vocabulary: Sequence[str],
    ids_map: dict[str, str],
    preprocess_fn,
    crop_cls,
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Inspect L2R ([<sos>]), multi-step prefix, and R2L ([<eos>]) logits on labeled samples."""
    records = []
    for sample_name, char, pil_img, source_desc in samples:
        gt_ids = ids_map.get(char, "")
        dummy_crop = crop_cls(
            page_id=sample_name,
            box_id=0,
            image_path=Path(source_desc),
            class_id=0,
            confidence=None,
            normalized_box=(0.5, 0.5, 1.0, 1.0),
            pixel_box=(0, 0, pil_img.width, pil_img.height),
            expanded_box=(0, 0, pil_img.width, pil_img.height),
            image=pil_img.convert("RGB"),
        )
        tensor = preprocess_fn(dummy_crop, config).unsqueeze(0)

        # 1) L2R start prefix: [<sos>]
        p_sos = torch.tensor([[config.sos_idx]], dtype=torch.long)
        logits_sos = runtime.teacher_forced_logits(tensor, p_sos)[0, -1]
        top_sos = top_k_from_row(logits_sos, vocabulary, k=top_k)

        # 2) L2R 2-step prefix: [<sos>, first_gt_token]
        step2_info = None
        if gt_ids and gt_ids[0] in vocabulary:
            first_tok_id = token_str_to_id(gt_ids[0], vocabulary)
            p_step2 = torch.tensor([[config.sos_idx, first_tok_id]], dtype=torch.long)
            logits_step2 = runtime.teacher_forced_logits(tensor, p_step2)[0, -1]
            step2_info = {
                "prefix_ids": [config.sos_idx, first_tok_id],
                "prefix_tokens": ["<sos>", gt_ids[0]],
                "expected_next_token": gt_ids[1] if len(gt_ids) > 1 else "<eos>",
                "top_tokens": top_k_from_row(logits_step2, vocabulary, k=top_k),
            }

        # 3) R2L start prefix: [<eos>]
        p_eos = torch.tensor([[config.eos_idx]], dtype=torch.long)
        logits_eos = runtime.teacher_forced_logits(tensor, p_eos)[0, -1]
        top_eos = top_k_from_row(logits_eos, vocabulary, k=top_k)

        records.append(
            {
                "sample_name": sample_name,
                "character": char,
                "codepoint": f"U+{ord(char):04X}",
                "source": source_desc,
                "expected_expanded_ids": gt_ids,
                "expected_l2r_first": gt_ids[0] if gt_ids else None,
                "expected_r2l_first": gt_ids[-1] if gt_ids else None,
                "l2r_sos_prefix": {
                    "prefix_ids": [config.sos_idx],
                    "prefix_tokens": ["<sos>"],
                    "top_tokens": top_sos,
                },
                "l2r_step2_prefix": step2_info,
                "r2l_eos_prefix": {
                    "prefix_ids": [config.eos_idx],
                    "prefix_tokens": ["<eos>"],
                    "top_tokens": top_eos,
                },
            }
        )
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Private recognition YAML config.")
    parser.add_argument("--course-repo", type=Path, required=True, help="Path to project-ws2026 checkout.")
    parser.add_argument("--lab-workspace", type=Path, required=True, help="Path to LAB_WORKSPACE directory.")
    parser.add_argument(
        "--page-id",
        default="Tale of Kieu 1871/page001",
        help="Relative page_id (without extension) from Week 4 detector handoff.",
    )
    parser.add_argument(
        "--mth-images-dir",
        type=Path,
        default=Path("/data/shared/project2026/tkh-mth2k2/MTH1000/images"),
        help="Raw un-inverted MTH1000 page images directory.",
    )
    parser.add_argument(
        "--nomnaocr-images-dir",
        type=Path,
        default=Path("/data/shared/project2026/nomnaocr/images"),
        help="Raw historical NomNaOCR page images directory.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Week 6 reports.")
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["LAB_WORKSPACE"] = str(args.lab_workspace.resolve())
    os.environ["COURSE_REPOSITORY"] = str(args.course_repo.resolve())

    src_root = str((args.course_repo / "src").resolve())
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary
    from nom_ocr_lab.recognition_runtime import (
        RecognitionCrop,
        RecognizerRuntime,
        load_config,
        preprocess,
        write_top_token_report,
    )

    # 1. Tiny logits validation
    tiny_result = validate_tiny_logits()
    print("[1/4] Tiny logits validation passed.")

    # 2. Load config, vocab, IDS dictionary, and LitBTTR runtime
    config = load_config(args.config, require_files=True)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    ids_map = load_expanded_ids(config.paths["expanded_ids"])
    runtime = RecognizerRuntime(config)
    expand_ratio = float(config.preprocessing.get("expand_ratio", 1.2))
    print(
        f"[2/4] Loaded LitBTTR checkpoint ({config.paths['recognizer_checkpoint'].name}), "
        f"vocab={len(vocabulary)} + 3 special = {len(vocabulary) + 3}"
    )

    # 3. Inspect raw un-inverted Chinese crops (MTH1000/images) & Nôm crops (NomNaTong)
    chinese_dir = args.output_dir / "reference_chinese_crops"
    chinese_dir.mkdir(parents=True, exist_ok=True)
    chinese_samples = []
    for name, char, img_name, xyxy in RAW_MTH1000_SAMPLES:
        src_img_path = args.mth_images_dir / img_name
        if src_img_path.is_file():
            with Image.open(src_img_path) as raw_page:
                crop_img = crop_expanded_square(raw_page, xyxy, expand_ratio=expand_ratio)
            out_png = chinese_dir / f"{name}_{ord(char):04X}.png"
            crop_img.save(out_png)
            chinese_samples.append((name, char, crop_img, f"MTH1000/images/{img_name}"))

    chinese_inspection = inspect_labeled_samples(
        chinese_samples, runtime, config, vocabulary, ids_map, preprocess, RecognitionCrop, top_k=args.top_k
    )

    nom_dir = args.output_dir / "reference_nom_crops"
    nom_dir.mkdir(parents=True, exist_ok=True)
    nom_samples = []
    for name, char, img_rel, norm_xywh in RAW_NOMNAOCR_NOM_SAMPLES:
        src_img_path = args.nomnaocr_images_dir / img_rel
        if src_img_path.is_file():
            with Image.open(src_img_path) as raw_page:
                crop_img = crop_expanded_yolo_box(raw_page, norm_xywh, expand_ratio=expand_ratio)
            out_png = nom_dir / f"{name}_{ord(char):05X}.png"
            crop_img.save(out_png)
            nom_samples.append((name, char, crop_img, f"nomnaocr/images/{img_rel}"))

    nom_inspection = inspect_labeled_samples(
        nom_samples, runtime, config, vocabulary, ids_map, preprocess, RecognitionCrop, top_k=args.top_k
    )
    print(
        f"[3/4] Inspected {len(chinese_inspection)} raw historical Chinese crops (MTH1000) "
        f"and {len(nom_inspection)} authentic historical Nôm crops (NomNaOCR Tale of Kieu 1871)."
    )

    # 4. Export unlabeled crops for one full page from Week 4 detector handoff & run forward pass
    page_rel = Path(args.page_id)
    page_image_path = config.paths["images"] / page_rel.with_suffix(".jpg")
    page_label_path = config.paths["detector_labels"] / page_rel.with_suffix(".txt")
    if not page_image_path.is_file():
        raise FileNotFoundError(f"Page image not found: {page_image_path}")
    if not page_label_path.is_file():
        raise FileNotFoundError(f"Detector label file not found: {page_label_path}")

    page_slug = args.page_id.replace("/", "__").replace(" ", "_")
    crops_out_dir = args.lab_workspace / "datasets/nomnaocr-recognition-crops" / page_slug
    export_page_crops(
        image_path=page_image_path,
        label_path=page_label_path,
        page_id=args.page_id,
        output_dir=crops_out_dir,
        expand_ratio=expand_ratio,
        contact_sheet=True,
    )

    rec_crops: list[RecognitionCrop] = []
    for rec, pil_img in iter_page_crops(
        page_image_path,
        page_label_path,
        args.page_id,
        expand_ratio=expand_ratio,
    ):
        rec_crops.append(
            RecognitionCrop(
                page_id=rec.page_id,
                box_id=rec.box_id,
                image_path=rec.source_image,
                class_id=rec.class_id,
                confidence=rec.confidence,
                normalized_box=rec.normalized_box,
                pixel_box=rec.pixel_box,
                expanded_box=rec.expanded_box,
                image=pil_img,
            )
        )

    batch_size = int(config.inference.get("batch_size", 32))
    all_logits_l2r = []
    all_logits_r2l = []
    for start in range(0, len(rec_crops), batch_size):
        chunk = rec_crops[start : start + batch_size]
        batch_tensor = torch.stack([preprocess(c, config) for c in chunk], dim=0)
        p_sos = torch.full((len(chunk), 1), config.sos_idx, dtype=torch.long)
        p_eos = torch.full((len(chunk), 1), config.eos_idx, dtype=torch.long)
        all_logits_l2r.append(runtime.teacher_forced_logits(batch_tensor, p_sos).cpu())
        all_logits_r2l.append(runtime.teacher_forced_logits(batch_tensor, p_eos).cpu())

    logits_l2r = torch.cat(all_logits_l2r, dim=0)
    logits_r2l = torch.cat(all_logits_r2l, dim=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    l2r_report_path = args.output_dir / f"{page_slug}_top_tokens_l2r.jsonl"
    write_top_token_report(l2r_report_path, rec_crops, logits_l2r, vocabulary, k=args.top_k)

    r2l_report_path = args.output_dir / f"{page_slug}_top_tokens_r2l.jsonl"
    write_top_token_report(r2l_report_path, rec_crops, logits_r2l, vocabulary, k=args.top_k)

    detailed_report_path = args.output_dir / f"{page_slug}_top_tokens_detailed.jsonl"
    detailed_rows = []
    for crop, row_l2r, row_r2l in zip(rec_crops, logits_l2r, logits_r2l):
        detailed_rows.append(
            {
                "page_id": crop.page_id,
                "box_id": crop.box_id,
                "detector_confidence": crop.confidence,
                "pixel_box": list(crop.pixel_box),
                "expanded_box": list(crop.expanded_box),
                "l2r_sos_top_tokens": top_k_from_row(row_l2r[-1], vocabulary, k=args.top_k),
                "r2l_eos_top_tokens": top_k_from_row(row_r2l[-1], vocabulary, k=args.top_k),
            }
        )
    detailed_report_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in detailed_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "configuration": {
            "recognizer_checkpoint_name": config.paths["recognizer_checkpoint"].name,
            "recognizer_checkpoint_sha256": sha256_file(config.paths["recognizer_checkpoint"]),
            "detector_checkpoint_name": config.paths["detector_checkpoint"].name,
            "vocabulary_base_tokens": len(vocabulary),
            "vocabulary_total_with_special": len(vocabulary) + 3,
            "special_tokens": {
                "pad_idx": config.model["pad_idx"],
                "sos_idx": config.sos_idx,
                "eos_idx": config.eos_idx,
            },
            "preprocessing": config.preprocessing,
            "inference": config.inference,
        },
        "tiny_logits": tiny_result,
        "chinese_crops_inspection": chinese_inspection,
        "nom_crops_inspection": nom_inspection,
        "page_inspection": {
            "page_id": args.page_id,
            "total_boxes": len(rec_crops),
            "crops_subdir": f"datasets/nomnaocr-recognition-crops/{page_slug}",
            "reports": {
                "l2r_jsonl": l2r_report_path.name,
                "r2l_jsonl": r2l_report_path.name,
                "detailed_jsonl": detailed_report_path.name,
            },
            "first_5_boxes_preview": detailed_rows[:5],
        },
    }
    summary_path = args.output_dir / f"{page_slug}_inspection_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[4/4] Completed 1-page forward pass ({len(rec_crops)} boxes) for {args.page_id}.\n"
        f"  Crops & manifest: {crops_out_dir}\n"
        f"  L2R JSONL report: {l2r_report_path}\n"
        f"  R2L JSONL report: {r2l_report_path}\n"
        f"  Detailed JSONL:   {detailed_report_path}\n"
        f"  Summary JSON:     {summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
