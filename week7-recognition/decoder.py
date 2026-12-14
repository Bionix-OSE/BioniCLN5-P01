"""Week 7 bidirectional greedy IDS decoder and IDS->Unicode composition.

Implements:
1. Pure-Python autoregressive L2R greedy decoding and bidirectional greedy
   decoding with cross-direction teacher-forced re-scoring (validated on the
   Week 7 JSON fixtures).
2. Sequence deduplication and reverse expanded-IDS -> Unicode candidate lookup.
3. Batched GPU bidirectional greedy decoding for LitBTTR matching Dr. Cuong's
   reference ``evaluate.ipynb`` without calling ``model.greedy_search`` or
   ``model.beam_search``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Sequence

NextLogits = Callable[[list[int]], Sequence[float]]
DIRECTIONS = ("l2r", "r2l")
OPPOSITE_DIRECTION = {"l2r": "r2l", "r2l": "l2r"}


@dataclass(frozen=True)
class DirectionalHypothesis:
    """One direction's greedy output, always stored in natural L2R IDS order."""

    direction: str
    tokens: tuple[int, ...]
    own: float
    cross: float
    score: float

    def as_dict(self) -> dict[str, object]:
        return {
            "direction": self.direction,
            "tokens": list(self.tokens),
            "own": round(float(self.own), 6),
            "cross": round(float(self.cross), 6),
            "score": round(float(self.score), 6),
        }


def log_softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable log-softmax over one vocabulary logit row."""
    if not logits:
        raise ValueError("logits must be non-empty")
    peak = max(logits)
    log_denom = peak + math.log(sum(math.exp(v - peak) for v in logits))
    return [v - log_denom for v in logits]


def _direction_tokens(direction: str, sos_idx: int, eos_idx: int) -> tuple[int, int]:
    if direction == "l2r":
        return sos_idx, eos_idx
    if direction == "r2l":
        return eos_idx, sos_idx
    raise ValueError(f"Unsupported direction {direction!r}; expected one of {DIRECTIONS}")


def greedy_decode_l2r(
    next_logits: NextLogits,
    *,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
) -> list[int]:
    """Left-to-right greedy decoding excluding SOS and EOS from emitted IDs."""
    tokens, _own = greedy_decode_direction(
        next_logits,
        direction="l2r",
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        max_length=max_length,
    )
    return list(tokens)


def greedy_decode_direction(
    next_logits: NextLogits,
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
) -> tuple[tuple[int, ...], float]:
    """Autoregressive greedy decoding in one direction (``l2r`` or ``r2l``).

    Returns ``(tokens_in_natural_order, own_log_prob)``, where ``own_log_prob``
    includes the log-probability of the stop token whenever the model emits it.
    """
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    start_idx, stop_idx = _direction_tokens(direction, sos_idx, eos_idx)

    prefix = [start_idx]
    emitted: list[int] = []
    own = 0.0

    for _ in range(max_length):
        log_probs = log_softmax(next_logits(prefix))
        token = max(range(len(log_probs)), key=lambda idx: log_probs[idx])
        own += log_probs[token]
        if token == stop_idx:
            break
        emitted.append(token)
        prefix.append(token)

    if direction == "r2l":
        emitted.reverse()
    return tuple(emitted), own


def sequence_log_prob(
    next_logits: NextLogits,
    tokens: Sequence[int],
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
) -> float:
    """Compute teacher-forced log P(tokens + [stop]) when read in ``direction``."""
    start_idx, stop_idx = _direction_tokens(direction, sos_idx, eos_idx)
    ordered = list(tokens)[::-1] if direction == "r2l" else list(tokens)
    prefix = [start_idx]
    total = 0.0
    for target in ordered + [stop_idx]:
        log_probs = log_softmax(next_logits(prefix))
        total += log_probs[target]
        prefix.append(target)
    return total


def bidirectional_greedy_decode(
    next_logits: NextLogits,
    *,
    sos_idx: int,
    eos_idx: int,
    max_length: int,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Decode in both directions, cross-rescore each hypothesis, and pick winner.

    Score formula: ``(own + cross) / max(len(tokens), 1) ** alpha``.
    Exact score ties keep ``l2r``.
    """
    raw_hyps: dict[str, tuple[tuple[int, ...], float]] = {
        direction: greedy_decode_direction(
            next_logits,
            direction=direction,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_length=max_length,
        )
        for direction in DIRECTIONS
    }
    scored: dict[str, DirectionalHypothesis] = {}
    for direction in DIRECTIONS:
        tokens, own = raw_hyps[direction]
        cross = sequence_log_prob(
            next_logits,
            tokens,
            direction=OPPOSITE_DIRECTION[direction],
            sos_idx=sos_idx,
            eos_idx=eos_idx,
        )
        score = (own + cross) / (max(len(tokens), 1) ** alpha)
        scored[direction] = DirectionalHypothesis(
            direction=direction,
            tokens=tokens,
            own=own,
            cross=cross,
            score=score,
        )

    best = "l2r" if scored["l2r"].score >= scored["r2l"].score else "r2l"
    agreed = scored["l2r"].tokens == scored["r2l"].tokens
    return {
        "l2r": scored["l2r"],
        "r2l": scored["r2l"],
        "best": best,
        "agreed": agreed,
        "tokens": scored[best].tokens,
    }


def deduplicate_sequences(
    sequences: Iterable[Sequence[int]],
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Return ordered unique token tuples and an index mapping for every input."""
    unique: list[tuple[int, ...]] = []
    seen: dict[tuple[int, ...], int] = {}
    index_map: list[int] = []
    for seq in sequences:
        key = tuple(int(tok) for tok in seq)
        idx = seen.get(key)
        if idx is None:
            idx = len(unique)
            seen[key] = idx
            unique.append(key)
        index_map.append(idx)
    return unique, index_map


def tokens_to_ids(
    tokens: Sequence[int],
    vocabulary: Sequence[str],
    *,
    special_offset: int = 3,
) -> str:
    """Join emitted vocabulary token IDs into an expanded IDS string."""
    parts: list[str] = []
    for token_id in tokens:
        vocab_index = int(token_id) - special_offset
        if 0 <= vocab_index < len(vocabulary):
            parts.append(vocabulary[vocab_index])
        else:
            parts.append(f"<tok:{token_id}>")
    return "".join(parts)


def lookup_ids_candidates(
    ids_string: str,
    reverse_ids_map: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """Return the ordered tuple of Unicode candidates matching ``ids_string``."""
    return reverse_ids_map.get(ids_string, ())


def compose_deduplicated_sequences(
    sequences: Sequence[Sequence[int]],
    vocabulary: Sequence[str],
    reverse_ids_map: dict[str, tuple[str, ...]],
    *,
    special_offset: int = 3,
) -> tuple[list[tuple[str, tuple[str, ...]]], int]:
    """Deduplicate token sequences before IDS string building & Unicode lookup.

    Returns ``(per_item_ids_and_candidates, num_unique_sequences)``.
    """
    unique_seqs, index_map = deduplicate_sequences(sequences)
    unique_resolved: list[tuple[str, tuple[str, ...]]] = []
    for seq in unique_seqs:
        ids_str = tokens_to_ids(seq, vocabulary, special_offset=special_offset)
        candidates = lookup_ids_candidates(ids_str, reverse_ids_map)
        unique_resolved.append((ids_str, candidates))
    resolved = [unique_resolved[idx] for idx in index_map]
    return resolved, len(unique_seqs)


# ---------------------------------------------------------------------------
# Batched GPU Bidirectional Greedy Decoder for LitBTTR
# ---------------------------------------------------------------------------

def _build_teacher_forcing_tensors(
    seqs: Sequence[Sequence[int]],
    direction: str,
    *,
    sos_idx: int,
    eos_idx: int,
    pad_idx: int,
    device: Any,
):
    """Build padded ``(tgt_input, tgt_output)`` tensors for teacher-forced rescoring."""
    import torch

    start_idx, stop_idx = _direction_tokens(direction, sos_idx, eos_idx)
    ordered_seqs = [
        list(seq)[::-1] if direction == "r2l" else list(seq)
        for seq in seqs
    ]
    max_len = max((len(s) for s in ordered_seqs), default=0) + 1  # +1 for start / stop
    batch_size = len(ordered_seqs)

    tgt = torch.full((batch_size, max_len), pad_idx, dtype=torch.long, device=device)
    target = torch.full((batch_size, max_len), pad_idx, dtype=torch.long, device=device)

    for i, seq in enumerate(ordered_seqs):
        n = len(seq)
        tgt[i, 0] = start_idx
        if n > 0:
            seq_t = torch.tensor(seq, dtype=torch.long, device=device)
            tgt[i, 1 : n + 1] = seq_t
            target[i, :n] = seq_t
        target[i, n] = stop_idx

    return tgt, target


def batched_greedy_direction(
    decoder: Any,
    feature: Any,
    mask: Any,
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    pad_idx: int,
    max_length: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Run autoregressive greedy decoding for a full batch in one direction."""
    import torch
    import torch.nn.functional as F

    start_idx, stop_idx = _direction_tokens(direction, sos_idx, eos_idx)
    batch_size = feature.size(0)
    device = feature.device

    hyp = torch.full((batch_size, max_length + 1), pad_idx, dtype=torch.long, device=device)
    hyp[:, 0] = start_idx
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    own = torch.zeros(batch_size, dtype=torch.float32, device=device)
    zeros = torch.zeros_like(own)

    with torch.no_grad():
        for t in range(max_length):
            logits = decoder(feature, mask, hyp[:, : t + 1])[:, t, :]
            log_probs = F.log_softmax(logits, dim=-1)
            best_logp, nxt = log_probs.max(dim=-1)
            own = own + torch.where(active, best_logp, zeros)
            hyp[:, t + 1] = torch.where(active, nxt, torch.full_like(nxt, pad_idx))
            active = active & (nxt != stop_idx)
            if not active.any():
                break

    hyp_cpu = hyp[:, 1:].tolist()
    own_cpu = own.tolist()

    results: list[tuple[tuple[int, ...], float]] = []
    for k in range(batch_size):
        gen = hyp_cpu[k]
        emitted: list[int] = []
        for tok in gen:
            if tok == stop_idx or tok == pad_idx:
                break
            emitted.append(int(tok))
        if direction == "r2l":
            emitted.reverse()
        results.append((tuple(emitted), float(own_cpu[k])))
    return results


def batched_rescore(
    decoder: Any,
    feature: Any,
    mask: Any,
    seqs: Sequence[Sequence[int]],
    *,
    direction: str,
    sos_idx: int,
    eos_idx: int,
    pad_idx: int,
) -> list[float]:
    """Compute teacher-forced log P(seq + [stop]) for a batch in one forward pass."""
    import torch
    import torch.nn.functional as F

    device = feature.device
    tgt, target = _build_teacher_forcing_tensors(
        seqs,
        direction,
        sos_idx=sos_idx,
        eos_idx=eos_idx,
        pad_idx=pad_idx,
        device=device,
    )
    with torch.no_grad():
        logits = decoder(feature, mask, tgt)  # [B, L, V]
        nll = F.cross_entropy(
            logits.transpose(1, 2),
            target,
            ignore_index=pad_idx,
            reduction="none",
        ).sum(dim=1)
    return (-nll).tolist()


def batched_bidirectional_greedy(
    lit_model: Any,
    imgs: Any,
    *,
    sos_idx: int = 1,
    eos_idx: int = 2,
    pad_idx: int = 0,
    max_length: int = 63,
    alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Run batched bidirectional greedy decoding on ``LitBTTR`` image tensors.

    Encodes ``imgs`` (``[B, 3, H, W]``) once with DenseNet, decodes L2R and R2L
    greedily in parallel across the batch, cross-rescores each hypothesis with
    the opposite direction, and selects the higher length-normalized score.
    """
    import torch

    device = next(lit_model.parameters()).device
    imgs = imgs.to(device)
    img_mask = torch.zeros(
        (imgs.shape[0], imgs.shape[2], imgs.shape[3]),
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        feature, mask = lit_model.bttr.encoder(imgs, img_mask)
        decoder = lit_model.bttr.decoder

        l2r_raw = batched_greedy_direction(
            decoder, feature, mask,
            direction="l2r", sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx, max_length=max_length,
        )
        r2l_raw = batched_greedy_direction(
            decoder, feature, mask,
            direction="r2l", sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx, max_length=max_length,
        )

        l2r_seqs = [seq for seq, _ in l2r_raw]
        r2l_seqs = [seq for seq, _ in r2l_raw]

        l2r_cross = batched_rescore(
            decoder, feature, mask, l2r_seqs,
            direction="r2l", sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx,
        )
        r2l_cross = batched_rescore(
            decoder, feature, mask, r2l_seqs,
            direction="l2r", sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx,
        )

    outputs: list[dict[str, Any]] = []
    for k in range(imgs.shape[0]):
        l_seq, l_own = l2r_raw[k]
        r_seq, r_own = r2l_raw[k]
        l_score = (l_own + l2r_cross[k]) / (max(len(l_seq), 1) ** alpha)
        r_score = (r_own + r2l_cross[k]) / (max(len(r_seq), 1) ** alpha)

        l_hyp = DirectionalHypothesis("l2r", l_seq, l_own, l2r_cross[k], l_score)
        r_hyp = DirectionalHypothesis("r2l", r_seq, r_own, r2l_cross[k], r_score)

        agreed = l_seq == r_seq
        best = "l2r" if l_score >= r_score else "r2l"
        chosen = l_hyp if best == "l2r" else r_hyp

        outputs.append(
            {
                "l2r": l_hyp,
                "r2l": r_hyp,
                "best": best,
                "agreed": agreed,
                "tokens": chosen.tokens,
            }
        )
    return outputs
