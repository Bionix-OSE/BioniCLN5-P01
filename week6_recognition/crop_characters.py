"""Week 6 character crop stage following the course Crop-output contract.

For each detector row in a YOLO label file (5 or 6 columns):
- Preserves zero-based detector-row ``box_id``, ``class_id``, optional ``confidence``,
  normalized YOLO box, pixel box, expanded crop box, and crop path.
- Centers each crop on its detector box with nominal square side
  ``expand_ratio * max(pixel_width, pixel_height)`` (default 1.2), clipped to
  the page boundary.
- Saves unlabeled RGB PNG crops plus ``manifest.json`` and ``manifest.tsv``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class BoxDetection:
    box_id: int
    class_id: int
    normalized_box: tuple[float, float, float, float]
    confidence: float | None


@dataclass(frozen=True)
class CropRecord:
    page_id: str
    box_id: int
    source_image: Path
    class_id: int
    confidence: float | None
    normalized_box: tuple[float, float, float, float]
    pixel_box: tuple[int, int, int, int]
    expanded_box: tuple[int, int, int, int]
    crop_size: tuple[int, int]
    crop_path: Path | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "page_id": self.page_id,
            "box_id": self.box_id,
            "source_image": str(self.source_image),
            "class_id": self.class_id,
            "confidence": self.confidence,
            "normalized_box": list(self.normalized_box),
            "pixel_box": list(self.pixel_box),
            "expanded_box": list(self.expanded_box),
            "crop_size": list(self.crop_size),
            "crop_path": str(self.crop_path) if self.crop_path is not None else None,
        }


def parse_yolo_label_file(label_path: Path) -> list[BoxDetection]:
    """Read 5-field or 6-field YOLO labels, preserving zero-based row box_id."""
    detections: list[BoxDetection] = []
    if not label_path.is_file():
        raise FileNotFoundError(f"Detector label file not found: {label_path}")

    row_index = 0
    for raw_line in label_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) not in (5, 6):
            raise ValueError(
                f"{label_path}: row {row_index} has {len(fields)} fields, expected 5 or 6: {line!r}"
            )
        class_id = int(float(fields[0]))
        xc, yc, nw, nh = (float(v) for v in fields[1:5])
        confidence = float(fields[5]) if len(fields) == 6 else None
        detections.append(
            BoxDetection(
                box_id=row_index,
                class_id=class_id,
                normalized_box=(xc, yc, nw, nh),
                confidence=confidence,
            )
        )
        row_index += 1
    return detections


def compute_crop_boxes(
    normalized_box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    expand_ratio: float = 1.2,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Convert normalized YOLO xywh into integer pixel_box and clipped expanded_box."""
    xc, yc, nw, nh = normalized_box
    cx = xc * image_width
    cy = yc * image_height
    bw = nw * image_width
    bh = nh * image_height

    def _clip_box(x1_f: float, y1_f: float, x2_f: float, y2_f: float) -> tuple[int, int, int, int]:
        x1 = max(0, min(image_width - 1, int(round(x1_f))))
        y1 = max(0, min(image_height - 1, int(round(y1_f))))
        x2 = max(x1 + 1, min(image_width, int(round(x2_f))))
        y2 = max(y1 + 1, min(image_height, int(round(y2_f))))
        return (x1, y1, x2, y2)

    pixel_box = _clip_box(cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)

    # Nominal square side: expand_ratio * max(pixel_width, pixel_height)
    pixel_w = max(1, pixel_box[2] - pixel_box[0])
    pixel_h = max(1, pixel_box[3] - pixel_box[1])
    side = expand_ratio * max(pixel_w, pixel_h)
    expanded_box = _clip_box(cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0)
    return pixel_box, expanded_box


def iter_page_crops(
    image_path: Path,
    label_path: Path,
    page_id: str,
    expand_ratio: float = 1.2,
) -> Iterator[tuple[CropRecord, Image.Image]]:
    """Yield (CropRecord, RGB PIL.Image) for every detector row on a page."""
    detections = parse_yolo_label_file(label_path)
    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
        width, height = rgb.size
        for det in detections:
            pixel_box, expanded_box = compute_crop_boxes(
                det.normalized_box, width, height, expand_ratio=expand_ratio
            )
            crop_img = rgb.crop(expanded_box).copy()
            record = CropRecord(
                page_id=page_id,
                box_id=det.box_id,
                source_image=image_path.resolve(),
                class_id=det.class_id,
                confidence=det.confidence,
                normalized_box=det.normalized_box,
                pixel_box=pixel_box,
                expanded_box=expanded_box,
                crop_size=crop_img.size,
                crop_path=None,
            )
            yield record, crop_img


def save_contact_sheet(
    crops: list[tuple[CropRecord, Image.Image]],
    output_path: Path,
    tile_size: int = 96,
    cols: int = 12,
    max_tiles: int = 120,
) -> None:
    """Save a quick contact sheet PNG for visual verification of unlabeled crops."""
    sample = crops[:max_tiles]
    if not sample:
        return
    rows = math.ceil(len(sample) / cols)
    pad = 8
    header_h = 16
    cell_w = tile_size + pad
    cell_h = tile_size + header_h + pad
    sheet = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    for idx, (rec, img) in enumerate(sample):
        r, c = divmod(idx, cols)
        x0 = pad + c * cell_w
        y0 = pad + r * cell_h
        thumb = img.copy()
        thumb.thumbnail((tile_size, tile_size), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (x0 + (tile_size - thumb.width) // 2, y0 + header_h + (tile_size - thumb.height) // 2))
        conf_str = f"{rec.confidence:.2f}" if rec.confidence is not None else "-"
        draw.text((x0, y0), f"#{rec.box_id} ({conf_str})", fill=(20, 20, 20))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def export_page_crops(
    image_path: Path,
    label_path: Path,
    page_id: str,
    output_dir: Path,
    expand_ratio: float = 1.2,
    contact_sheet: bool = False,
) -> dict[str, object]:
    """Export one page's detector boxes as RGB PNG crops + manifest.json + manifest.tsv."""
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    saved_records: list[CropRecord] = []
    sheet_items: list[tuple[CropRecord, Image.Image]] = []

    for rec, crop_img in iter_page_crops(image_path, label_path, page_id, expand_ratio=expand_ratio):
        crop_filename = f"box_{rec.box_id:04d}.png"
        crop_path = crops_dir / crop_filename
        crop_img.save(crop_path, format="PNG")
        saved = CropRecord(
            page_id=rec.page_id,
            box_id=rec.box_id,
            source_image=rec.source_image,
            class_id=rec.class_id,
            confidence=rec.confidence,
            normalized_box=rec.normalized_box,
            pixel_box=rec.pixel_box,
            expanded_box=rec.expanded_box,
            crop_size=rec.crop_size,
            crop_path=crop_path.resolve(),
        )
        saved_records.append(saved)
        if contact_sheet and len(sheet_items) < 120:
            sheet_items.append((saved, crop_img))

    manifest_payload = {
        "version": 1,
        "kind": "unlabeled-recognition-crops",
        "page_id": page_id,
        "source_image": str(image_path.resolve()),
        "source_labels": str(label_path.resolve()),
        "expand_ratio": expand_ratio,
        "coordinate_conversion": "round(center +/- side/2) clipped to [0, W] x [0, H]",
        "total_crops": len(saved_records),
        "crops": [rec.as_dict() for rec in saved_records],
    }

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tsv_fields = [
        "page_id",
        "box_id",
        "class_id",
        "confidence",
        "norm_xc",
        "norm_yc",
        "norm_w",
        "norm_h",
        "px_x1",
        "px_y1",
        "px_x2",
        "px_y2",
        "crop_x1",
        "crop_y1",
        "crop_x2",
        "crop_y2",
        "crop_w",
        "crop_h",
        "crop_path",
    ]
    with (output_dir / "manifest.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(tsv_fields)
        for rec in saved_records:
            writer.writerow(
                [
                    rec.page_id,
                    rec.box_id,
                    rec.class_id,
                    "" if rec.confidence is None else f"{rec.confidence:.6f}",
                    *(f"{v:.6f}" for v in rec.normalized_box),
                    *rec.pixel_box,
                    *rec.expanded_box,
                    *rec.crop_size,
                    str(rec.crop_path),
                ]
            )

    if contact_sheet:
        save_contact_sheet(sheet_items, output_dir / "contact_sheet.png")

    return manifest_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Source page image path.")
    parser.add_argument("--label", type=Path, required=True, help="Detector YOLO label file (.txt).")
    parser.add_argument("--page-id", required=True, help="Relative page identifier (e.g. 'DVSKTT-1 Quyen thu/DVSKTT_thu_VI_10a').")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for crops and manifests.")
    parser.add_argument("--expand-ratio", type=float, default=1.2, help="Nominal square expansion ratio (default: 1.2).")
    parser.add_argument("--contact-sheet", action="store_true", help="Also save a contact_sheet.png preview.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = export_page_crops(
        image_path=args.image,
        label_path=args.label,
        page_id=args.page_id,
        output_dir=args.output_dir,
        expand_ratio=args.expand_ratio,
        contact_sheet=args.contact_sheet,
    )
    print(f"Exported {payload['total_crops']} unlabeled crops for {payload['page_id']} -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
