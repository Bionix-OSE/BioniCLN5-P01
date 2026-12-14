"""Generate a complete Week 4 detector handoff (labels + overlays + manifest.json).

Batches image paths in chunks so Ultralytics does not stack all source images
into a single GPU tensor when running on large corpora like NomNaOCR (2,953 pages).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _default_output_root() -> Path:
    workspace = os.environ.get("LAB_WORKSPACE")
    if not workspace:
        raise SystemExit("Set LAB_WORKSPACE or pass --output-root explicitly.")
    return Path(workspace) / "predictions"


def _iter_chunks(items: list[Path], chunk_size: int):
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source image directory or single image.")
    parser.add_argument("--model", type=Path, required=True, help="Trained YOLO checkpoint (.pt).")
    parser.add_argument("--name", required=True, help="Run name under output-root.")
    parser.add_argument("--output-root", type=Path, default=None, help="Parent directory for prediction runs.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--skip-overlays", action="store_true", help="Skip saving overlay JPEG renders.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = args.output_root or _default_output_root()
    run_root = output_root / args.name
    if run_root.exists() and any(run_root.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty run: {run_root}")

    source_root = args.source.resolve()
    source_images = (
        [
            p
            for p in sorted(source_root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if source_root.is_dir()
        else [source_root]
    )
    if not source_images:
        raise SystemExit(f"No supported images found below {source_root}")

    model = YOLO(str(args.model))
    total_boxes = 0
    processed = 0

    for chunk in _iter_chunks(source_images, max(1, args.batch)):
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=args.imgsz,
            batch=len(chunk),
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            save=False,
            save_txt=False,
            single_cls=True,
            verbose=False,
        )
        for result in results:
            result_path = Path(result.path).absolute()
            relative = (
                result_path.relative_to(source_root)
                if source_root.is_dir()
                else Path(result_path.name)
            )
            label_output = run_root / "labels" / relative.with_suffix(".txt")
            label_output.parent.mkdir(parents=True, exist_ok=True)
            result.save_txt(str(label_output), save_conf=True)
            # Ensure empty label file exists when detector predicts zero boxes
            label_output.touch(exist_ok=True)
            if result.boxes is not None:
                total_boxes += len(result.boxes)

            if not args.skip_overlays:
                image_output = run_root / "images" / relative
                image_output.parent.mkdir(parents=True, exist_ok=True)
                result.save(filename=str(image_output))

            processed += 1

        if processed % 200 < len(chunk) or processed == len(source_images):
            print(f"Processed {processed}/{len(source_images)} pages ({total_boxes:,} boxes)", flush=True)

    relative_images = [
        p.relative_to(source_root) if source_root.is_dir() else Path(p.name)
        for p in source_images
    ]
    manifest = {
        "version": 1,
        "kind": "detector-predictions",
        "source_images": str(source_root),
        "model": str(args.model.resolve()),
        "settings": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": str(args.device),
            "confidence": args.conf,
            "nms_iou": args.iou,
            "max_det": args.max_det,
            "single_cls": True,
        },
        "summary": {
            "total_pages": len(relative_images),
            "total_boxes": total_boxes,
            "overlays_saved": not args.skip_overlays,
        },
        "pages": [
            {
                "page_id": rel.with_suffix("").as_posix(),
                "image": rel.as_posix(),
                "labels": rel.with_suffix(".txt").as_posix(),
            }
            for rel in relative_images
        ],
    }
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved detector handoff manifest: {run_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
