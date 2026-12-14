"""Unit tests validating the Week 7 decoder against all official fixtures."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from decoder import (
    bidirectional_greedy_decode,
    compose_deduplicated_sequences,
    deduplicate_sequences,
    greedy_decode_l2r,
    lookup_ids_candidates,
    tokens_to_ids,
)


def _fixtures_dir() -> Path:
    course_repo = os.environ.get("COURSE_REPOSITORY")
    if not course_repo:
        raise RuntimeError("Set COURSE_REPOSITORY to the project-ws2026 checkout path.")
    return Path(course_repo) / "labs/week-07-recognition-3"


def test_l2r_greedy_decode_fixtures() -> None:
    fixtures_path = _fixtures_dir() / "greedy_decode_fixtures.json"
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) == 4

    for fixture in fixtures:
        rows = iter(fixture["logits"])
        actual = greedy_decode_l2r(
            lambda _prefix: next(rows),
            sos_idx=fixture["sos_idx"],
            eos_idx=fixture["eos_idx"],
            max_length=fixture["max_length"],
        )
        assert actual == fixture["expected"], f"Fixture failed: {fixture['name']}"


def test_bidirectional_decode_fixtures() -> None:
    fixtures_path = _fixtures_dir() / "bidirectional_decode_fixtures.json"
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert {f["name"] for f in fixtures} == {
        "r2l_wins",
        "l2r_wins",
        "agree_tie_keeps_l2r",
        "r2l_max_length",
    }

    for fixture in fixtures:
        table = fixture["next_probabilities"]

        def _next_logits(prefix: list[int], _table=table) -> list[float]:
            key = ",".join(str(x) for x in prefix)
            return [math.log(p) for p in _table[key]]

        actual = bidirectional_greedy_decode(
            _next_logits,
            sos_idx=fixture["sos_idx"],
            eos_idx=fixture["eos_idx"],
            max_length=fixture["max_length"],
            alpha=fixture["alpha"],
        )
        expected = fixture["expected"]
        assert actual["best"] == expected["best"], fixture["name"]
        assert list(actual["tokens"]) == expected["tokens"], fixture["name"]

        vocab = fixture["vocabulary"][3:]  # strip <pad>, <sos>, <eos>
        for direction in ("l2r", "r2l"):
            hyp = actual[direction]
            exp_dir = expected[direction]
            assert list(hyp.tokens) == exp_dir["tokens"], (fixture["name"], direction)
            assert tokens_to_ids(hyp.tokens, vocab) == exp_dir["ids"], (fixture["name"], direction)
            assert hyp.own == pytest.approx(exp_dir["own"], abs=1e-3), (fixture["name"], direction, "own")
            assert hyp.cross == pytest.approx(exp_dir["cross"], abs=1e-3), (fixture["name"], direction, "cross")
            assert hyp.score == pytest.approx(exp_dir["score"], abs=1e-3), (fixture["name"], direction, "score")


def test_deduplication_and_ids_unicode_composition() -> None:
    vocab = ["⿰", "日", "月", "木", "口"]
    reverse_map = {
        "⿰日月": ("明", "朙"),
        "⿰木木": ("林",),
    }
    sequences = [
        [3, 4, 5],  # ⿰日月 (repeated)
        [3, 6, 6],  # ⿰木木
        [3, 4, 5],  # ⿰日月 (repeated)
        [3, 7, 7],  # ⿰口口 (unmatched)
    ]

    unique, mapping = deduplicate_sequences(sequences)
    assert unique == [(3, 4, 5), (3, 6, 6), (3, 7, 7)]
    assert mapping == [0, 1, 0, 2]

    resolved, num_unique = compose_deduplicated_sequences(sequences, vocab, reverse_map)
    assert num_unique == 3
    assert resolved == [
        ("⿰日月", ("明", "朙")),
        ("⿰木木", ("林",)),
        ("⿰日月", ("明", "朙")),
        ("⿰口口", ()),
    ]
    assert lookup_ids_candidates("⿰口口", reverse_map) == ()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
