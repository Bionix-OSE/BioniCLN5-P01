# Week 6 — Recognition II: Crop Stage & LitBTTR Logits Inspection

This folder contains the team's Week 6 recognition scripts and executed notebook.
All large artifacts (detector predictions, character crops, checkpoints, JSONL reports, and private YAML configs) stay outside Git under `$LAB_WORKSPACE` (`/data/projectgX/lab-exercise`) and `/data/projectgX/models/recognizer`.

## Files in this folder

- `run_detector_handoff.py`: Runs the fine-tuned Week 4 YOLO detector in batches across the full NomNaOCR corpus (`2,953` pages) and writes the complete Week 4 handoff (`labels/` 6-column YOLO rows with empty files for zero-box pages, `images/` overlays, and `manifest.json`).
- `crop_characters.py`: Implements the Week 6 **Crop-output contract**:
  - Preserves zero-based detector-row `box_id`, `class_id`, optional `confidence`, `normalized_box`, `pixel_box`, `expanded_box`, `crop_size`, and `crop_path`.
  - Centers each crop on its detector box with nominal square side `1.2 × max(pixel_width, pixel_height)`, clipped to `[0, W] × [0, H]` via consistent `round(...)` conversion.
  - Saves unlabeled RGB PNG crops plus `manifest.json`, `manifest.tsv`, and an optional `contact_sheet.png`.
- `inspect_logits.py`: Runs the Week 6 tiny-logits check, loads the pinned `LitBTTR` checkpoint via `nom_ocr_lab.recognition_runtime`, inspects raw un-inverted historical Chinese crops (`MTH1000/images`), authentic historical Chữ Nôm crops (`NomNaOCR` — *Tale of Kieu 1871*), and one complete page from the Week 4 detector handoff, saving per-box JSONL top-token reports for both `<sos>` (L2R) and `<eos>` (R2L) prefixes.
- `week6_logits_notebook.ipynb`: Executed Week 6 inspection notebook that loads `RecognitionConfig` & `RecognizerRuntime` directly and calls `teacher_forced_logits(crops, prefixes)` live (without calling `greedy_search`).

## Runtime & Preprocessing Configuration

- **Recognizer checkpoint:** team copy of `/data/shared/project2026/checkpoint-sample-nom-ids/epoch=199-step=19048-val_ExpRate=0.9508.ckpt` stored under `/data/projectgX/models/recognizer/litbttr.ckpt` (verified SHA-256: `fefcd077e18e59fbc15bbd864bf0cdaf8410139afe1dde00098448d4434e8996`).
- **Model code:** `ntcuong2103/nom-ids` (`project-2026` branch, commit `64be114`).
- **Vocabulary order:** loaded directly from `nom-ids/vocab_ids.txt` **without sorting or modifying** (`469` base tokens + 3 special tokens `<pad>=0`, `<sos>=1`, `<eos>=2` → `vocab_size=472`).
- **Crop preprocessing:** `1.2 × max(w, h)` clipped RGB crop (from black-on-white pages) → resize to `128 × 128` (bilinear) → `ImageOps.invert=True` (white strokes on black background) → float tensor scaled to `[0, 1]`.
- **Prefixes inspected:**
  - `[<sos>]` (`[1]`): left-to-right (L2R) first-token logits.
  - `[<sos>, first_gt_token]`: two-step teacher-forced prefix showing how next-token logits shift with earlier choices.
  - `[<eos>]` (`[2]`): right-to-left (R2L) first-token logits (preview for Week 7 bidirectional decoding).

## Re-running via Slurm

```bash
export LAB_WORKSPACE=/data/projectgX/lab-exercise
export COURSE_REPOSITORY=/home/projectgX/project-ws2026

# 1) Full Week 4 detector handoff (2,953 pages)
sbatch "$LAB_WORKSPACE/scripts/run_week04_handoff.sh"

# 2) Week 6 crop export + LitBTTR logits inspection + live notebook execution
sbatch "$LAB_WORKSPACE/scripts/run_week06_logits.sh"
```
