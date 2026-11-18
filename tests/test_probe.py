"""The probe set: a fixed build, answers that follow from each question's numbers, and row shape."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from data import (
    N_PROBE,
    PROBE_PATH,
    PROBE_TEMPLATES,
    SYSTEM_PROMPT,
    build_probe,
    load_probe_rows,
    main,
    write_probe,
)
from rewards import extract_answer, is_correct
from utils import read_jsonl

# The answer each template's question asks for, from the integers in the order the text gives them.
FORMULAS: dict[str, Callable[..., float]] = {
    "change": lambda count, price, bill: bill - count * price,
    "trip": lambda speed, hours, extra: speed * hours + extra,
    "collection": lambda start, given, found: start - given + found,
    "bakery": lambda trays, per_tray, sold, box: (trays * per_tray - sold) / box,
    "eggs": lambda hens, eggs, kept, price: (hens * eggs - kept) * price,
    "savings": lambda weekly, weeks, spent, jars: (weekly * weeks - spent) / jars,
    "school": lambda classes, students, absent, team, pencils: (
        (classes * students - absent) / team * pencils
    ),
    "wages": lambda rate, hours, days, fees, people: (rate * hours * days - fees) / people,
}


def test_probe_size_ids_and_operation_counts() -> None:
    """500 distinct problems, ids in order, cycling through the eight templates."""
    rows = build_probe()
    assert len(rows) == N_PROBE == 500
    assert [row["id"] for row in rows] == [f"probe-{i:05d}" for i in range(N_PROBE)]
    assert len({row["question"] for row in rows}) == N_PROBE
    names = [name for name, _, _ in PROBE_TEMPLATES]
    assert [row["template"] for row in rows[:16]] == names * 2
    operations = {name: n_ops for name, n_ops, _ in PROBE_TEMPLATES}
    assert all(row["n_ops"] == operations[row["template"]] for row in rows)
    assert Counter(row["n_ops"] for row in rows) == {2: 189, 3: 187, 4: 124}


def test_probe_is_deterministic_and_ignores_global_seed() -> None:
    """Seed 0 is fixed in the code, so the global NumPy seed cannot change the problems."""
    first = build_probe()
    np.random.seed(123)
    assert build_probe() == first
    assert build_probe(seed=1) != first
    assert build_probe(n=40) == first[:40]


def test_committed_probe_matches_a_fresh_build() -> None:
    """data/probe.jsonl is the seed-0 build, and writing it again changes nothing."""
    assert read_jsonl(PROBE_PATH) == build_probe()
    assert write_probe(PROBE_PATH) is False
    assert main(["--probe", "--check"]) == 0


def test_write_probe_never_replaces_a_different_file(tmp_path: Path) -> None:
    """A probe file that differs from a fresh build is left alone and reported."""
    path = tmp_path / "probe.jsonl"
    assert write_probe(path) is True
    assert write_probe(path) is False
    path.write_text(path.read_text(encoding="utf-8").replace("muffins", "scones"), encoding="utf-8")
    with pytest.raises(FileExistsError, match="never regenerated"):
        write_probe(path)
    assert main(["--probe", "--check", "--path", str(path)]) == 1


def test_every_answer_follows_from_the_numbers_in_its_question() -> None:
    """Recomputing each answer from the question text alone gives the stored target."""
    for row in build_probe():
        numbers = [int(token) for token in re.findall(r"\d+", row["question"])]
        expected = FORMULAS[row["template"]](*numbers)
        assert expected == int(row["target"]), row
        assert float(expected).is_integer() and expected >= 1, row


def test_probe_rows_are_prepared_rows() -> None:
    """Probe rows carry the same prompt shape as GSM8K rows, and targets parse like answers."""
    rows = load_probe_rows()
    assert len(rows) == N_PROBE
    assert set(rows[0]) == {"id", "prompt", "target"}
    assert rows[0]["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert rows[0]["prompt"][1]["role"] == "user" and rows[0]["prompt"][1]["content"]
    assert [row["id"] for row in load_probe_rows(subset=3)] == [
        "probe-00000",
        "probe-00001",
        "probe-00002",
    ]
    for row in rows:
        assert is_correct(extract_answer(f"#### {row['target']}", "strict"), row["target"])


def test_probe_file_with_missing_rows_is_rejected(tmp_path: Path) -> None:
    """A truncated probe file stops evaluation before anything is scored."""
    path = tmp_path / "probe.jsonl"
    lines = PROBE_PATH.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 500 rows"):
        load_probe_rows(path)
