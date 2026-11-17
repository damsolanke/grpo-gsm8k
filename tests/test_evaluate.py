"""Scoring logic that needs no model: token accounting, records, summaries, and run lookup."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from evaluate import (
    UNTUNED_RUN_ID,
    count_generated,
    resolve_checkpoint,
    score_record,
    subset_metrics,
    summarize,
)
from utils import write_json

EOS = [151645, 151643]


def test_count_generated_stops_at_first_eos() -> None:
    """Length counts through the first eos; a row without eos is truncated at full length."""
    new_tokens = torch.tensor(
        [
            [11, 12, 151645, 151643, 151643],
            [21, 22, 23, 24, 25],
            [151643, 151643, 151643, 151643, 151643],
        ]
    )  # [batch, gen_len]
    lengths, truncated = count_generated(new_tokens, EOS)
    assert lengths == [3, 5, 1]
    assert truncated == [False, True, False]


def make_row(row_id: str, target: str) -> dict[str, object]:
    """A minimal PreparedRow for scoring."""
    return {"id": row_id, "prompt": [], "target": target}


def test_score_record_fields_and_unparsed_answers() -> None:
    """Records follow the EvalRecord schema, and an unparseable answer is kept and counted wrong."""
    record = score_record(make_row("train-00001", "72"), "Work.\n#### 72", 9, False)
    assert list(record) == [
        "id",
        "gold",
        "pred_strict",
        "pred_flexible",
        "correct_strict",
        "correct_flexible",
        "n_tokens",
        "truncated",
        "completion",
    ]
    assert record["correct_strict"] and record["correct_flexible"]
    unparsed = score_record(make_row("train-00002", "5"), "I am not sure.", 384, True)
    assert unparsed["pred_flexible"] is None and not unparsed["correct_flexible"]
    loose = score_record(make_row("train-00003", "5"), "The answer is 5 apples", 7, False)
    assert loose["correct_flexible"] and not loose["correct_strict"]


def test_summarize_tallies_everything() -> None:
    """Accuracy, format rate, unparsed counts, length, and truncation over the records."""
    records = [
        score_record(make_row("train-00001", "72"), "#### 72", 10, False),
        score_record(make_row("train-00002", "5"), "maybe 5", 20, False),
        score_record(make_row("train-00003", "9"), "no answer", 384, True),
        score_record(make_row("train-00004", "1"), "#### 2", 30, False),
    ]
    summary = summarize(records)
    assert summary["n"] == 4
    assert summary["acc_flex"] == 0.5
    assert summary["acc_strict"] == 0.25
    assert summary["format_rate"] == 0.5
    assert summary["unparsed_flexible"] == 1
    assert summary["unparsed_strict"] == 2
    assert summary["mean_len"] == pytest.approx(111.0)
    assert summary["trunc_rate"] == 0.25
    with pytest.raises(ValueError):
        summarize([])


def test_subset_metrics_split_on_pilot_problems() -> None:
    """The primary set excludes test-00000 to test-00099, which the pilots scored."""
    records = [
        score_record(make_row(f"test-{i:05d}", "1"), "#### 1" if i < 100 else "#### 0", 5, False)
        for i in range(1319)
    ]
    subsets = subset_metrics(records)
    assert subsets["primary_1219"]["n"] == 1219 and subsets["primary_1219"]["acc_flex"] == 0.0
    assert subsets["pilot_first_100"]["acc_flex"] == 1.0
    assert subsets["all_1319"]["acc_flex"] == pytest.approx(100 / 1319)


def test_resolve_checkpoint(tmp_path: Path) -> None:
    """A best/ folder files scores under its run at its step; a model id is the untuned run."""
    best = tmp_path / "grpo-g8-s1" / "best"
    best.mkdir(parents=True)
    write_json(best / "score.json", {"step": 250, "acc_flex": 0.4})
    info = resolve_checkpoint(str(best), None)
    assert (info.run_id, info.step, info.source_run_dir) == ("grpo-g8-s1", 250, best.parent)
    base = resolve_checkpoint("Qwen/Qwen2.5-0.5B-Instruct", None)
    assert (base.run_id, base.step, base.source_run_dir) == (UNTUNED_RUN_ID, 0, None)
    with pytest.raises(ValueError):
        resolve_checkpoint(str(tmp_path), None)
