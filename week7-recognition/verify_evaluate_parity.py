"""Verify 100% token parity between our Week 7 decoder and Dr. Cuong's evaluate.ipynb.

Loads the exact same batch of 10 crops from ``/data/shared/project2026/nom-detection-testset``
with ``seed=0`` as ``evaluate.ipynb``, runs:
1. Dr. Cuong's reference ``bidirectional_greedy`` (using ``to_tgt_output`` from ``nom-ids``),
2. Our batched GPU ``batched_bidirectional_greedy``,
3. Our pure-Python ``bidirectional_greedy_decode`` via ``RecognizerRuntime.next_token_logits``
   on the first 3 crops (confirming pure-Python <-> batched GPU exact agreement),
4. ``model.beam_search`` (beam=10) for comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from decoder import (
    batched_bidirectional_greedy,
    bidirectional_greedy_decode,
    compose_deduplicated_sequences,
)


def _reference_bidirectional_greedy(model, imgs, *, sos_idx, eos_idx, pad_idx, to_tgt_output_fn, max_len=40, alpha=1.0):
    """Exact mirror of Cell 9 in nom-ids@64be114/evaluate.ipynb."""
    device = imgs.device
    img_mask = torch.zeros(imgs.shape[0], *imgs.shape[2:], dtype=torch.long, device=device)
    with torch.no_grad():
        feature, mask = model.bttr.encoder(imgs, img_mask)
        decoder = model.bttr.decoder

        def _greedy_dir(direction):
            b = feature.size(0)
            start, stop = (sos_idx, eos_idx) if direction == "l2r" else (eos_idx, sos_idx)
            hyp = torch.full((b, max_len + 1), pad_idx, dtype=torch.long, device=device)
            hyp[:, 0] = start
            active = torch.ones(b, dtype=torch.bool, device=device)
            own = torch.zeros(b, device=device)
            for t in range(max_len):
                logits = decoder(feature, mask, hyp[:, : t + 1])[:, t]
                logp = F.log_softmax(logits, dim=-1)
                top_p, top_i = logp.topk(1, dim=-1)
                nxt = top_i[:, 0]
                own += torch.where(active, top_p[:, 0], torch.zeros_like(own))
                hyp[:, t + 1] = torch.where(active, nxt, torch.full_like(nxt, pad_idx))
                active = active & (nxt != stop)
                if not active.any():
                    break
            out = []
            for k in range(b):
                gen = hyp[k, 1:].tolist()
                cut = next((i for i, x in enumerate(gen) if x in (stop, pad_idx)), len(gen))
                gen = gen[:cut] + ([stop] if cut < len(gen) and gen[cut] == stop else [])
                seq = [x for x in gen if x != stop]
                seq = seq[::-1] if direction == "r2l" else seq
                out.append({"seq": seq, "own": own[k].item()})
            return out

        def _rescore(seqs, direction):
            tgt, target = to_tgt_output_fn(seqs, direction, device)
            logits = decoder(feature, mask, tgt)
            nll = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=pad_idx, reduction="none").sum(dim=1)
            return (-nll).tolist()

        dirs = {d: _greedy_dir(d) for d in ("l2r", "r2l")}
        other = {"l2r": "r2l", "r2l": "l2r"}
        for d in dirs:
            cross = _rescore([h["seq"] for h in dirs[d]], other[d])
            for h, c in zip(dirs[d], cross):
                h["cross"] = c
                h["score"] = (h["own"] + c) / max(len(h["seq"]), 1) ** alpha

        results = []
        for k in range(imgs.shape[0]):
            best = max(dirs, key=lambda d: dirs[d][k]["score"])
            results.append({"l2r": dirs["l2r"][k], "r2l": dirs["r2l"][k], "best": best, "seq": dirs[best][k]["seq"]})
        return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--course-repo", type=Path, required=True)
    parser.add_argument("--lab-workspace", type=Path, required=True)
    parser.add_argument("--testset-dir", type=Path, default=Path("/data/shared/project2026/nom-detection-testset"))
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["LAB_WORKSPACE"] = str(args.lab_workspace.resolve())
    os.environ["COURSE_REPOSITORY"] = str(args.course_repo.resolve())

    course_src = str((args.course_repo / "src").resolve())
    nom_ids_root = (args.lab_workspace / "models/nom-ids").resolve()
    for p in (course_src, str(nom_ids_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from nom_ocr_lab.recognition import load_expanded_ids, load_vocabulary, reverse_ids
    from nom_ocr_lab.recognition_runtime import RecognizerRuntime, load_config

    config = load_config(args.config, require_files=True)
    vocabulary = load_vocabulary(config.paths["vocabulary"])
    ids_map = load_expanded_ids(config.paths["expanded_ids"])
    rev_map = reverse_ids(ids_map)
    runtime = RecognizerRuntime(config)
    lit_model = runtime.backend.model
    device = next(lit_model.parameters()).device

    # Load evaluate.ipynb's exact ImageDataModule (cwd must be nom-ids root for vocab_ids.txt/ids_exp.txt)
    prev_cwd = Path.cwd()
    os.chdir(nom_ids_root)
    try:
        from data import ImageDataModule, SeqVocab
        from model.utils import to_tgt_output

        vocab = SeqVocab(vocabulary, ids_map)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        dm = ImageDataModule(
            data_dir=str(args.testset_dir.resolve()),
            vocab=vocab,
            batch_size=1,
            num_workers=0,
            num_samples=args.num_samples,
        )
        batch = next(iter(dm.val_dataloader())).to(device)
        imgs = batch.imgs
    finally:
        os.chdir(prev_cwd)

    sos_idx = config.sos_idx
    eos_idx = config.eos_idx
    pad_idx = int(config.model["pad_idx"])

    ref_results = _reference_bidirectional_greedy(
        lit_model,
        imgs,
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        pad_idx=pad_idx,
        to_tgt_output_fn=to_tgt_output,
        max_len=args.max_len,
    )
    our_results = batched_bidirectional_greedy(
        lit_model,
        imgs,
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        pad_idx=pad_idx,
        max_length=args.max_len,
    )

    # Also verify pure-Python decoder via RecognizerRuntime.next_token_logits on first 3 crops
    pure_py_matches = 0
    pure_py_checked = min(3, imgs.shape[0])
    for i in range(pure_py_checked):
        single_img = imgs[i : i + 1]

        def _next_logits(prefix: list[int], _img=single_img) -> list[float]:
            pref_t = torch.tensor([prefix], dtype=torch.long)
            return runtime.next_token_logits(_img, pref_t)[0].detach().cpu().tolist()

        py_res = bidirectional_greedy_decode(
            _next_logits,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_length=args.max_len,
        )
        if tuple(py_res["tokens"]) == tuple(our_results[i]["tokens"]):
            pure_py_matches += 1

    # Beam search comparison (exact same as evaluate.ipynb Cell 15)
    beam_seqs = [lit_model.beam_search(img) for img in imgs]

    our_resolved, num_unique = compose_deduplicated_sequences(
        [r["tokens"] for r in our_results], vocabulary, rev_map
    )
    beam_resolved, _ = compose_deduplicated_sequences(beam_seqs, vocabulary, rev_map)

    token_exact_matches = 0
    beam_matches = 0
    rows = []
    for i, (ref, ours, (ids_str, cands), (b_ids, b_cands)) in enumerate(
        zip(ref_results, our_results, our_resolved, beam_resolved)
    ):
        exact = list(ours["tokens"]) == list(ref["seq"])
        if exact:
            token_exact_matches += 1
        if ids_str == b_ids:
            beam_matches += 1
        rows.append(
            {
                "index": i,
                "exact_match_evaluate_ipynb": exact,
                "agreed_l2r_r2l": ours["agreed"],
                "best_direction": ours["best"],
                "our_tokens": list(ours["tokens"]),
                "ref_tokens": list(ref["seq"]),
                "ids": ids_str,
                "unicode_candidates": list(cands),
                "beam_ids": b_ids,
                "beam_candidates": list(b_cands),
                "matches_beam": ids_str == b_ids,
                "l2r_score": round(ours["l2r"].score, 4),
                "r2l_score": round(ours["r2l"].score, 4),
            }
        )

    payload = {
        "num_samples": len(rows),
        "max_len": args.max_len,
        "evaluate_ipynb_token_exact_matches": token_exact_matches,
        "pure_python_vs_batched_exact_matches": f"{pure_py_matches}/{pure_py_checked}",
        "unique_sequences_after_dedup": num_unique,
        "agreement_with_beam_search": f"{beam_matches}/{len(rows)}",
        "samples": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"evaluate.ipynb token parity:     {token_exact_matches}/{len(rows)}")
    print(f"pure-Python vs batched parity:   {pure_py_matches}/{pure_py_checked}")
    print(f"agreement with beam_search:      {beam_matches}/{len(rows)}")
    for row in rows:
        cand_s = "".join(row["unicode_candidates"]) or "?"
        beam_s = "".join(row["beam_candidates"]) or "?"
        print(
            f"  [{row['index']}] match_ref={row['exact_match_evaluate_ipynb']} "
            f"agreed={row['agreed_l2r_r2l']} best={row['best_direction']} "
            f"IDS={row['ids']} -> {cand_s} (beam: {beam_s})"
        )

    if token_exact_matches != len(rows) or pure_py_matches != pure_py_checked:
        raise SystemExit("Parity check failed!")
    print("ALL PARITY CHECKS PASSED 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
