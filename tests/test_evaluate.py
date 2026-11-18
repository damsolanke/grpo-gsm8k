"""Scoring logic that needs no model: token accounting, records, votes, summaries, run lookup."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from evaluate import (
    MAJ_SAMPLES,
    UNTUNED_RUN_ID,
    CheckpointInfo,
    count_generated,
    majority_answer,
    parse_args,
    records_stem,
    resolve_checkpoint,
    score_record,
    subset_metrics,
    summarize,
    summarize_votes,
    vote_record,
    write_summary_cells,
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


def sampled(*texts: str) -> list[tuple[str, int, bool]]:
    """Samples for one problem as generate_batch returns them, 10 tokens each and none cut off."""
    return [(text, 10, False) for text in texts]


def test_majority_answer_counts_parsed_votes() -> None:
    """The most common parsed answer wins, and unparsed samples do not vote."""
    assert majority_answer([72.0, 70.0, 72.0, None, 72.0, 70.0, None, 5.0]) == 72.0
    assert majority_answer([None, None, 3.0]) == 3.0
    assert majority_answer([None] * MAJ_SAMPLES) is None
    assert majority_answer([]) is None


def test_majority_answer_breaks_ties_by_first_appearance() -> None:
    """On a tie the answer that appeared first wins, whatever its value."""
    assert majority_answer([9.0, 4.0, 4.0, 9.0]) == 9.0
    assert majority_answer([4.0, 9.0, 9.0, 4.0]) == 4.0
    assert majority_answer([None, 7.0, 2.0]) == 7.0


def test_majority_answer_groups_within_the_scoring_tolerance() -> None:
    """Answers that agree to six decimals are one vote group."""
    assert majority_answer([0.1 + 0.2, 0.3, 5.0]) == pytest.approx(0.3)


def test_vote_record_fields() -> None:
    """A vote record keeps every sample, its parsed answer, and the tallies behind the vote."""
    samples = sampled("#### 72", "so 70", "#### 72", "no number", "#### 72", "70", "", "#### 5")
    record = vote_record(make_row("test-00100", "72"), samples)
    assert record["pred_maj"] == 72.0 and record["correct_maj"] is True
    assert record["votes"] == [72.0, 70.0, 72.0, None, 72.0, 70.0, None, 5.0]
    assert (record["n_parsed"], record["n_agree"], record["n_correct"]) == (6, 3, 3)
    assert record["n_tokens"] == [10] * 8 and record["truncated"] == [False] * 8
    assert len(record["completions"]) == 8
    unparsed = vote_record(make_row("test-00101", "3"), sampled(*["nothing"] * 8))
    assert unparsed["pred_maj"] is None and unparsed["correct_maj"] is False
    assert unparsed["n_agree"] == 0


def test_summarize_votes() -> None:
    """maj@8 accuracy sits beside the mean single-sample accuracy and the agreement rate."""
    right = vote_record(make_row("test-00100", "72"), sampled(*["#### 72"] * 6, "#### 1", "x"))
    wrong = vote_record(make_row("test-00101", "5"), sampled(*["#### 4"] * 5, *["#### 5"] * 3))
    summary = summarize_votes([right, wrong])
    assert summary["n"] == 2 and summary["samples"] == 8
    assert summary["acc_maj"] == 0.5
    assert summary["acc_sample_mean"] == pytest.approx(9 / 16)
    assert summary["agreement"] == pytest.approx(11 / 16)
    assert summary["unparsed_maj"] == 0 and summary["unparsed_samples"] == 1
    assert summary["mean_len"] == 10.0 and summary["trunc_rate"] == 0.0
    with pytest.raises(ValueError):
        summarize_votes([])


def test_subset_metrics_for_votes() -> None:
    """The vote summary splits on the pilot problems the same way the greedy one does."""
    records = [
        vote_record(make_row(f"test-{i:05d}", "1"), sampled(*["#### 1"] * 8))
        for i in (0, 99, 100, 1318)
    ]
    subsets = subset_metrics(records, votes=True)
    assert subsets["primary_1219"]["n"] == 2 and subsets["pilot_first_100"]["n"] == 2
    assert subsets["all_1319"]["acc_maj"] == 1.0


def test_records_stem() -> None:
    """Each scoring pass has its own file name, so a vote never overwrites a greedy pass."""
    assert records_stem("validation", 0, None, False) == "validation_step0"
    assert records_stem("validation", 150, 16, False) == "validation_step150_n16"
    assert records_stem("test", 150, None, True) == "test_step150_maj8"
    assert records_stem("probe", 0, 16, True) == "probe_step0_n16_maj8"


def test_option_conflicts_are_rejected() -> None:
    """The test split is scored in full, and one pass scores one set."""
    with pytest.raises(SystemExit):
        parse_args(["--final", "--limit", "5"])
    with pytest.raises(SystemExit):
        parse_args(["--final", "--probe"])
    args = parse_args(["--probe", "--limit", "16", "--maj8"])
    assert args.probe and args.maj8 and args.limit == 16 and not args.final


def test_summary_cells_keep_what_the_row_already_has(tmp_path: Path) -> None:
    """Probe and maj@8 scores join a run's row without touching its other columns."""
    path = tmp_path / "summary.csv"
    untuned = CheckpointInfo(UNTUNED_RUN_ID, 0, None)
    write_summary_cells(untuned, {"acc_flex_1219": 0.3593}, path)
    write_summary_cells(untuned, {"probe_acc": 0.42}, path)
    write_summary_cells(untuned, {"maj8": 0.5}, path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["method"] == "untuned" and rows[0]["acc_flex_1219"] == "0.3593"
    assert rows[0]["probe_acc"] == "0.42" and rows[0]["maj8"] == "0.5"
