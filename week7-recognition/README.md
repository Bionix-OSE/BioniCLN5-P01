# Week 7 — Recognition III: Bidirectional Decoder, Team Recognizer Training, Full-Corpus Inference & Visualization

This folder contains the team's Week 7 bidirectional IDS decoding pipeline, fixture unit tests, `evaluate.ipynb` parity verification, from-scratch `LitBTTR` training script, full-corpus & extra-dataset inference scripts, ablation/demo generator, and slide-ready visualization utilities.
All large outputs (checkpoints, training logs, JSONL predictions, manifests, ablation summaries, visual demo PNGs, charts, and private configs) stay outside Git under `$LAB_WORKSPACE/` and `$MODELS_DIR/`.

## Files in this folder

- `decoder.py`:
  - Pure-Python `greedy_decode_l2r`, `greedy_decode_direction`, `sequence_log_prob`, and `bidirectional_greedy_decode` (`score = (own + cross) / max(len(tokens), 1)^alpha`, exact ties keep `l2r`).
  - `deduplicate_sequences`, `tokens_to_ids`, `lookup_ids_candidates`, and `compose_deduplicated_sequences` (deduplicates identical token tuples before reverse expanded-IDS → Unicode candidate lookup, preserving full ordered candidate lists and keeping unmatched sequences with `[]`).
  - Batched GPU `batched_bidirectional_greedy` for `LitBTTR` (encodes each batch once with DenseNet, runs L2R & R2L greedy decoding and opposite-direction teacher-forced re-scoring without calling `model.greedy_search` or `model.beam_search`).
- `test_decoder_fixtures.py`: Unit tests validating 100% exact match on `greedy_decode_fixtures.json`, `bidirectional_decode_fixtures.json` (tokens, winning direction, and `own`/`cross`/`score` to 3 decimals), and deduplication + IDS→Unicode lookup.
- `verify_evaluate_parity.py`: Reproduces Dr. Cuong's `nom-ids@64be114/evaluate.ipynb` batch (`nom-detection-testset`, `seed=0`) and verifies 100% token parity between the reference notebook, our batched GPU decoder, and our pure-Python decoder.
- `train_recognizer.py`: Trains the team's own `LitBTTR` recognizer (6.6M parameters, `vocab_size=472`) from scratch on `TKH + MTH1200` (`label_char/`, 2,199 pages / 660,113 valid boxes) with independent validation on `MTH1000` (`label_char/`, 1,000 pages / 416,896 valid boxes), `bf16-mixed` precision, `Adadelta` (`lr=1.0`) + `ReduceLROnPlateau` (`×0.1`, patience 10), `EarlyStopping`, and local `CSVLogger`.
- `run_full_recognition.py`: Runs batched bidirectional recognition over the entire Week 4 detector handoff (`manifest.json`, all 2,953 NomNaOCR pages / 465,549 boxes, including empty-page accounting), deduplicates all decoded sequences across the corpus before Unicode lookup, and writes `predictions.jsonl`, `pages_manifest.json`, and `summary.json`.
- `run_extra_datasets.py`: Evaluates the configured recognizer across additional shared datasets (`nom-detection-testset`, `nakagawalab`, and `MTH1000`, including ground-truth accuracy on `MTH1000` `label_char/`) and writes `all_datasets_summary.json`.
- `run_ablation_and_demo.py`: Runs a stratified ~200-crop decoder ablation across all 9 books comparing `L2R-only`, `R2L-only`, `Bidirectional`, and `model.beam_search`, extracts representative unique/ambiguous/unmatched/disagreement examples, and renders combined Detection + Recognition demo PNGs using `NomNaTong` / `HanaMinA` / `HanaMinB` fonts.
- `plot_metrics.py`: Generates 300-DPI PNG charts from Lightning `metrics.csv` and Week 7 summary/ablation/per-book JSON files (training curves, decoder ablation, per-book Hán vs. zero-shot Nôm gap, team vs. sample comparison, and an all-in-one metrics dashboard).
- `plot_pipeline_diagram.py`: Renders a 300-DPI architecture diagram illustrating the 5-stage IDS character reading pipeline and a concrete zero-shot Nôm walkthrough.

## Re-running

```bash
export LAB_WORKSPACE=/data/projectgX/lab-exercise
export COURSE_REPOSITORY=/home/projectgX/project-ws2026

# 1) Pure-Python fixture unit tests (CPU)
cd "$COURSE_REPOSITORY"
PYTHONPATH=/path/to/team-repo/week7-recognition \
  uv run pytest /path/to/team-repo/week7-recognition/test_decoder_fixtures.py -v

# 2) Parity check against Dr. Cuong's evaluate.ipynb (GPU via Slurm)
sbatch "$LAB_WORKSPACE/scripts/run_week07_parity.sh"

# 3) Train the team's own LitBTTR recognizer from scratch (GPU via Slurm)
sbatch "$LAB_WORKSPACE/scripts/run_train_recognizer.sh"

# 4) Full-corpus decoding (2,953 pages / 465,549 boxes) + ablation + visual demos (GPU via Slurm)
sbatch "$LAB_WORKSPACE/scripts/run_week07_with_team_model.sh"

# 5) Generate 300-DPI metric charts & pipeline diagram (CPU)
cd "$COURSE_REPOSITORY"
uv run python /path/to/team-repo/week7-recognition/plot_metrics.py \
  --metrics-csv /data/projectgX/models/recognizer-team/logs/version_0/metrics.csv \
  --recognition-dir "$LAB_WORKSPACE/predictions/week07-recognition-team" \
  --compare-dir "$LAB_WORKSPACE/predictions/week07-recognition" \
  --output-dir "$LAB_WORKSPACE/predictions/week07-charts"
```
