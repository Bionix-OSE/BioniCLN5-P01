"""Train the team's own LitBTTR IDS recognizer on TKH + MTH1200 (validated on MTH1000).

Fixes the three issues in the sample ``nom-ids/trainer.py``:
1. Reads true character-level annotations from ``label_char/`` (not single-class ``labels/``).
2. Enforces a clean split with zero data leakage: Train = TKH + MTH1200, Val = MTH1000.
3. Uses offline ``CSVLogger`` (no W&B login required) and ``mask = torch.zeros`` matching
   ``nom_ocr_lab.recognition_runtime`` and ``evaluate.ipynb`` bitwise.

Checkpoints saved by this script load natively into ``RecognizerRuntime`` and the
Week 6-7 evaluation/decoding pipeline simply by updating ``recognizer_checkpoint``
in the private YAML configuration.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Sequence

from PIL import Image, ImageOps
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class Batch:
    img_bases: list[str]
    imgs: torch.FloatTensor
    mask: torch.LongTensor
    indices: list[list[int]]

    def __len__(self) -> int:
        return len(self.img_bases)

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            img_bases=self.img_bases,
            imgs=self.imgs.to(device),
            mask=self.mask.to(device),
            indices=self.indices,
        )


def _crop_expanded_square(
    image: Image.Image,
    xyxy: tuple[float, float, float, float],
    expand_ratio: float = 1.2,
) -> Image.Image:
    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = expand_ratio * max(bw, bh)
    w, h = image.size
    ex1 = max(0, min(w - 1, int(round(cx - side / 2.0))))
    ey1 = max(0, min(h - 1, int(round(cy - side / 2.0))))
    ex2 = max(ex1 + 1, min(w, int(round(cx + side / 2.0))))
    ey2 = max(ey1 + 1, min(h, int(round(cy + side / 2.0))))
    return image.crop((ex1, ey1, ex2, ey2))


class PageCharCropDataset(Dataset):
    """Loads character crops from ``images/`` + ``label_char/`` page directories."""

    def __init__(
        self,
        data_dirs: Sequence[Path],
        char_to_token_ids: dict[str, list[int]],
        *,
        num_samples: int = 48,
        expand_ratio: float = 1.2,
        is_train: bool = True,
        seed: int = 2026,
    ) -> None:
        self.num_samples = num_samples
        self.expand_ratio = expand_ratio
        self.is_train = is_train
        self.seed = seed

        self.train_transform = transforms.Compose(
            [
                transforms.Resize((128 + 16, 128 + 16), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomRotation(degrees=15, fill=(255, 255, 255)),
                transforms.CenterCrop(size=128 + 8),
                transforms.RandomCrop(size=128),
            ]
        )

        # Pre-index valid (image_path, [(xyxy, token_ids), ...]) once at startup
        self.pages: list[tuple[Path, list[tuple[tuple[float, float, float, float], list[int]]]]] = []
        total_boxes = 0
        skipped_oov = 0

        for data_dir in data_dirs:
            images_dir = data_dir / "images"
            labels_dir = data_dir / "label_char"
            if not images_dir.is_dir() or not labels_dir.is_dir():
                raise FileNotFoundError(f"Expected images/ and label_char/ inside {data_dir}")

            img_map = {
                p.stem: p
                for p in sorted(images_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            }
            for lbl_path in sorted(labels_dir.glob("*.txt")):
                img_path = img_map.get(lbl_path.stem)
                if img_path is None:
                    continue
                entries: list[tuple[tuple[float, float, float, float], list[int]]] = []
                for line in lbl_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    ch = parts[0].strip()
                    tok_ids = char_to_token_ids.get(ch)
                    if not tok_ids:
                        skipped_oov += 1
                        continue
                    try:
                        x1, y1, x2, y2 = (float(v) for v in parts[1:5])
                    except ValueError:
                        continue
                    if x2 <= x1 or y2 <= y1:
                        continue
                    entries.append(((x1, y1, x2, y2), tok_ids))

                if entries:
                    self.pages.append((img_path, entries))
                    total_boxes += len(entries)

        self.total_boxes = total_boxes
        self.skipped_oov = skipped_oov

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, idx: int):
        img_path, entries = self.pages[idx]
        n = min(len(entries), self.num_samples)
        if self.is_train:
            chosen = random.sample(entries, n)
        else:
            rng = random.Random(self.seed + idx)
            chosen = rng.sample(entries, n)

        tensors: list[torch.Tensor] = []
        targets: list[list[int]] = []
        names: list[str] = []

        with Image.open(img_path) as src:
            rgb = src.convert("RGB")
            for k, (xyxy, tok_ids) in enumerate(chosen):
                crop = _crop_expanded_square(rgb, xyxy, expand_ratio=self.expand_ratio)
                if self.is_train:
                    crop = self.train_transform(crop)
                else:
                    crop = crop.resize((128, 128), Image.Resampling.BILINEAR)
                # Always invert black-on-white manuscript -> white strokes on black background
                crop = ImageOps.invert(crop)
                tensors.append(transforms.functional.to_tensor(crop))
                targets.append(tok_ids)
                names.append(f"{img_path.name}@{k}")

        return names, tensors, targets


def collate_page_crops(batch) -> Batch:
    all_names: list[str] = []
    all_tensors: list[torch.Tensor] = []
    all_targets: list[list[int]] = []
    for names, tensors, targets in batch:
        all_names.extend(names)
        all_tensors.extend(tensors)
        all_targets.extend(targets)

    imgs = torch.stack(all_tensors, dim=0)
    # 0 = valid pixel (matches evaluate.ipynb, recognition_runtime.py, and ImgPosEnc ~mask)
    mask = torch.zeros((imgs.size(0), imgs.size(2), imgs.size(3)), dtype=torch.long)
    return Batch(img_bases=all_names, imgs=imgs, mask=mask, indices=all_targets)


class EpochConsoleLogger(Callback):
    """Prints a concise one-line progress summary at the end of every validation epoch."""

    def __init__(self) -> None:
        self._start = time.time()

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        tr_loss = float(m["train_loss_epoch"]) if "train_loss_epoch" in m else float("nan")
        va_loss = float(m["val_loss"]) if "val_loss" in m else float("nan")
        va_exp = float(m["val_ExpRate"]) if "val_ExpRate" in m else float("nan")
        lr = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else float("nan")
        elapsed = time.time() - self._start
        print(
            f"[Epoch {trainer.current_epoch:03d}] "
            f"train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
            f"val_ExpRate={va_exp:.4f} ({100.0 * va_exp:.2f}%) | "
            f"lr={lr:.4g} | elapsed={elapsed / 60.0:.1f}m",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-repo", type=Path, required=True, help="Path to project-ws2026 checkout.")
    parser.add_argument("--lab-workspace", type=Path, required=True, help="Path to LAB_WORKSPACE.")
    parser.add_argument(
        "--tkh-mth-root",
        type=Path,
        default=Path("/data/shared/project2026/tkh-mth2k2"),
        help="Read-only tkh-mth2k2 root containing TKH, MTH1200, and MTH1000.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for checkpoints and training logs (keep outside Git).",
    )
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8, help="Pages per step (default: 8).")
    parser.add_argument("--train-samples-per-page", type=int, default=48)
    parser.add_argument("--val-samples-per-page", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume-ckpt", type=Path, default=None, help="Optional checkpoint to resume training.")
    parser.add_argument("--fast-dev-run", action="store_true", help="Run 1 train + 1 val batch smoke test.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    course_src = str((args.course_repo / "src").resolve())
    nom_ids_src = str((args.lab_workspace / "models/nom-ids/nom-ids-ocr/src").resolve())
    for p in (course_src, nom_ids_src):
        if p not in sys.path:
            sys.path.insert(0, p)

    from nom_ids_ocr.lit_trainer import LitBTTR
    from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary

    vocab_path = args.course_repo / "nom-ids/vocab_ids.txt"
    ids_path = args.course_repo / "nom-ids/ids_exp.txt"
    vocabulary = load_vocabulary(vocab_path)
    ids_map = load_expanded_ids(ids_path)

    # Checkpoint token layout: 0=<pad>, 1=<sos>, 2=<eos>, 3..=vocab_ids.txt
    token_to_id = {tok: idx + 3 for idx, tok in enumerate(vocabulary)}
    vocab_size = len(vocabulary) + 3

    char_to_token_ids: dict[str, list[int]] = {}
    for ch, ids_str in ids_map.items():
        if all(sym in token_to_id for sym in ids_str):
            char_to_token_ids[ch] = [token_to_id[sym] for sym in ids_str]

    train_dirs = [args.tkh_mth_root / "TKH", args.tkh_mth_root / "MTH1200"]
    val_dirs = [args.tkh_mth_root / "MTH1000"]

    train_ds = PageCharCropDataset(
        train_dirs,
        char_to_token_ids,
        num_samples=args.train_samples_per_page,
        is_train=True,
        seed=args.seed,
    )
    val_ds = PageCharCropDataset(
        val_dirs,
        char_to_token_ids,
        num_samples=args.val_samples_per_page,
        is_train=False,
        seed=args.seed,
    )

    print(
        f"Train set (TKH + MTH1200): {len(train_ds):,} pages, {train_ds.total_boxes:,} valid boxes "
        f"(skipped {train_ds.skipped_oov:,} OOV) | {args.train_samples_per_page} crops/page/epoch",
        flush=True,
    )
    print(
        f"Val set (MTH1000):         {len(val_ds):,} pages, {val_ds.total_boxes:,} valid boxes "
        f"(skipped {val_ds.skipped_oov:,} OOV) | {args.val_samples_per_page} crops/page/epoch",
        flush=True,
    )
    print(f"Vocab size: {vocab_size} ({len(vocabulary)} base + 3 special)", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_page_crops,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_page_crops,
    )

    model = LitBTTR(
        d_model=256,
        growth_rate=24,
        num_layers=16,
        nhead=8,
        num_decoder_layers=3,
        dim_feedforward=1024,
        dropout=0.3,
        beam_size=10,
        max_len=200,
        alpha=1.0,
        learning_rate=args.lr,
        patience=args.lr_patience,
        vocab_size=vocab_size,
        SOS_IDX=1,
        EOS_IDX=2,
        PAD_IDX=0,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"
    ckpt_callback = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="litbttr-team-{epoch:03d}-{step}-{val_ExpRate:.4f}",
        monitor="val_ExpRate",
        mode="max",
        save_top_k=3,
        save_last=True,
    )
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        ckpt_callback,
        EarlyStopping(monitor="val_ExpRate", mode="max", patience=args.early_stop_patience, verbose=True),
        EpochConsoleLogger(),
    ]
    logger = CSVLogger(save_dir=str(args.output_dir), name="logs")

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=args.precision if torch.cuda.is_available() else "32-true",
        callbacks=callbacks,
        logger=logger,
        check_val_every_n_epoch=1,
        enable_progress_bar=False,
        fast_dev_run=args.fast_dev_run,
    )

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=str(args.resume_ckpt) if args.resume_ckpt else None,
    )

    if not args.fast_dev_run and ckpt_callback.best_model_path:
        best_src = Path(ckpt_callback.best_model_path)
        best_dst = args.output_dir / "best.ckpt"
        shutil.copy2(best_src, best_dst)
        meta = {
            "train_datasets": ["TKH", "MTH1200"],
            "val_dataset": "MTH1000",
            "train_pages": len(train_ds),
            "train_boxes_total": train_ds.total_boxes,
            "val_pages": len(val_ds),
            "val_boxes_total": val_ds.total_boxes,
            "vocab_size": vocab_size,
            "best_checkpoint": str(best_src),
            "best_ckpt_copy": str(best_dst),
            "best_val_ExpRate": float(ckpt_callback.best_model_score)
            if ckpt_callback.best_model_score is not None
            else None,
            "epochs_completed": trainer.current_epoch,
        }
        (args.output_dir / "train_summary.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nTraining complete! Best checkpoint copied -> {best_dst}")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        print("Fast dev run completed cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
