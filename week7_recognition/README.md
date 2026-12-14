# Week 7 — Recognition III: Bidirectional Decoder, Full-Corpus Inference & Ablation

This folder contains the team's Week 7 bidirectional IDS decoding pipeline, fixture unit tests, `evaluate.ipynb` parity verification, full-corpus inference script, and ablation/demo generator.
All large outputs (JSONL predictions, manifests, ablation summaries, visual demo PNGs, checkpoints, and private configs) stay outside Git under `$LAB_WORKSPACE/predictions/week07-recognition`.

## Files in this folder

- `decoder.py`:
  - Pure-Python `greedy_decode_l2r`, `greedy_decode_direction`, `sequence_log_prob`, and `bidirectional_greedy_decode` (`score = (own + cross) / max(len(tokens), 1)^alpha`, exact ties keep `l2r`).
  - `deduplicate_sequences`, `tokens_to_ids`, `lookup_ids_candidates`, and `compose_deduplicated_sequences` (deduplicates identical token tuples before reverse expanded-IDS → Unicode candidate lookup, preserving full ordered candidate lists and keeping unmatched sequences with `[]`).
  - Batched GPU `batched_bidirectional_greedy` for `LitBTTR` (encodes each batch once with DenseNet, runs L2R & R2L greedy decoding and opposite-direction teacher-forced re-scoring without calling `model.greedy_search` or `model.beam_search`).
- `test_decoder_fixtures.py`: Unit tests validating 100% exact match on `greedy_decode_fixtures.json`, `bidirectional_decode_fixtures.json` (tokens, winning direction, and `own`/`cross`/`score` to 3 decimals), and deduplication + IDS→Unicode lookup.
- `verify_evaluate_parity.py`: Reproduces Dr. Cuong's `nom-ids@64be114/evaluate.ipynb` batch (`nom-detection-testset`, `seed=0`) and verifies 100% token parity between the reference notebook, our batched GPU decoder, and our pure-Python decoder.
- `run_full_recognition.py`: Runs batched bidirectional recognition over the entire Week 4 detector handoff (`manifest.json`, all 2,953 NomNaOCR pages, including empty-page accounting), deduplicates all decoded sequences across the corpus before Unicode lookup, and writes `predictions.jsonl`, `pages_manifest.json`, and `summary.json`.
- `run_ablation_and_demo.py`: Runs a stratified 200-crop decoder ablation across all 9 books comparing `L2R-only`, `R2L-only`, `Bidirectional`, and `model.beam_search`, extracts representative unique/ambiguous/unmatched/disagreement examples, and renders combined Detection + Recognition demo PNGs using `NomNaTong` / `HanaMin` fonts.

## Re-running

```bash
export LAB_WORKSPACE=/data/projectgX/lab-exercise
export COURSE_REPOSITORY=/home/projectgX/project-ws2026

# 1) Pure-Python fixture unit tests (CPU)
cd "$COURSE_REPOSITORY"
PYTHONPATH=/path/to/team-repo/week7_recognition \
  uv run pytest /path/to/team-repo/week7_recognition/test_decoder_fixtures.py -v

# 2) Parity check against Dr. Cuong's evaluate.ipynb (GPU via Slurm)
sbatch "$LAB_WORKSPACE/scripts/run_week07_parity.sh"

# 3) Full-corpus decoding (2,953 pages / 465,549 boxes) + ablation + visual demos (GPU via Slurm)
sbatch "$LAB_WORKSPACE/scripts/run_week07_full.sh"
```
