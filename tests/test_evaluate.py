"""Scoring logic that needs no model: token accounting, records, votes, summaries, run lookup."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

import evaluate
from evaluate import (
    MAJ_SAMPLES,
    UNTUNED_RUN_ID,
    CheckpointInfo,
    count_generated,
    majority_answer,
    method_report,
    paired_bootstrap,
    parse_args,
    primary_correctness,
    records_stem,
    refresh_summary,
    resolve_checkpoint,
    score_record,
    subset_metrics,
    summarize,
    summarize_votes,
    vote_record,
    write_report,
    write_summary_cells,
)
from utils import read_json, write_json, write_jsonl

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


def test_paired_bootstrap_on_known_cases() -> None:
    """Identical methods give a zero gap and interval; a uniform lead keeps its size."""
    scores = [1.0, 0.0, 1.0, 1.0, 0.0] * 40
    same = paired_bootstrap(scores, scores, resamples=500)
    assert (same["gap"], same["low"], same["high"]) == (0.0, 0.0, 0.0)
    ahead = paired_bootstrap([1.0] * 200, [0.0] * 200, resamples=500)
    assert (ahead["gap"], ahead["low"], ahead["high"]) == (1.0, 1.0, 1.0)
    assert ahead["n"] == 200 and ahead["resamples"] == 500 and ahead["level"] == 0.95


def test_paired_bootstrap_interval_brackets_the_gap() -> None:
    """A 20-point lead on 1,219 problems gives an interval near 0.2 that excludes zero."""
    first = [1.0] * 700 + [0.0] * 519
    second = [1.0] * 456 + [0.0] * 763  # every problem the second solves, the first solves too
    result = paired_bootstrap(first, second)
    assert result["gap"] == pytest.approx(244 / 1219)
    assert 0.17 < result["low"] < result["gap"] < result["high"] < 0.23
    assert result["resamples"] == 10_000
    assert paired_bootstrap(first, second) == result  # fixed seed, same interval every time
    assert paired_bootstrap(first, second, seed=1) != result


def test_paired_bootstrap_keeps_the_pairing() -> None:
    """Scores that differ problem by problem but tie overall still give an interval around zero."""
    first = [1.0, 0.0] * 300
    second = [0.0, 1.0] * 300
    result = paired_bootstrap(first, second, resamples=2000)
    assert result["gap"] == 0.0 and result["low"] < 0.0 < result["high"]
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def write_test_scores(runs_dir: Path, run_id: str, step: int, solved: range | list[int]) -> None:
    """A run's greedy test records, correct on the test problems whose index is in `solved`."""
    chosen = set(solved)
    records = [
        score_record(
            make_row(f"test-{i:05d}", "1"), "#### 1" if i in chosen else "#### 0", 5, False
        )
        for i in range(1319)
    ]
    write_jsonl(runs_dir / run_id / "eval" / f"test_step{step}.jsonl", records)


def test_primary_correctness_reads_the_one_greedy_file(tmp_path: Path) -> None:
    """The 1,219 unseen problems come from the run's single greedy test file, never a vote file."""
    write_test_scores(tmp_path, "grpo-g8-s1", 150, range(100, 400))
    run_dir = tmp_path / "grpo-g8-s1"
    write_jsonl(run_dir / "eval" / "test_step150_maj8.jsonl", [{"id": "test-00100"}])
    correct = primary_correctness(run_dir)
    assert len(correct) == 1219 and sum(correct.values()) == 300
    assert "test-00099" not in correct and correct["test-00100"] is True
    write_test_scores(tmp_path, "grpo-g8-s1", 200, range(100, 400))
    with pytest.raises(ValueError, match="expected one greedy test file, found 2"):
        primary_correctness(run_dir)


def test_method_report_seed_means_and_gaps(tmp_path: Path) -> None:
    """Methods are grouped by run id, averaged over seeds, and compared pairwise."""
    write_test_scores(tmp_path, "untuned", 0, range(100, 538))  # 438 of 1,219
    write_test_scores(tmp_path, "grpo-g8-s1", 150, range(100, 800))  # 700
    write_test_scores(tmp_path, "grpo-g8-ga2-s2", 250, range(100, 760))  # 660
    write_test_scores(tmp_path, "sft-s1", 1347, range(100, 700))  # 600
    write_test_scores(
        tmp_path, "grpo-g4-s1", 100, range(100, 300)
    )  # an ablation, not a method seed
    (tmp_path / "sft-s2" / "eval").mkdir(parents=True)  # trained but not scored yet
    report = method_report(tmp_path)
    assert report["n_problems"] == 1219
    assert report["methods"]["untuned"]["mean"] == pytest.approx(438 / 1219)
    assert report["methods"]["untuned"]["std"] is None
    grpo = report["methods"]["grpo"]
    assert grpo["runs"] == ["grpo-g8-ga2-s2", "grpo-g8-s1"]
    assert grpo["mean"] == pytest.approx(680 / 1219)
    assert grpo["std"] == pytest.approx(((700 - 660) / 1219) / 2**0.5)
    assert report["methods"]["sft"]["runs"] == ["sft-s1"]
    assert set(report["gaps"]) == {"grpo-untuned", "sft-untuned", "grpo-sft"}
    gap = report["gaps"]["grpo-sft"]
    assert gap["gap"] == pytest.approx(80 / 1219) and gap["seeds"] == [2, 1]
    assert gap["low"] > 0.0


def test_method_report_counts_a_seed_once_when_its_rerun_exists(tmp_path: Path) -> None:
    """With a batch-32 run and its -ga2 rerun both scored, the rerun alone is that seed."""
    write_test_scores(tmp_path, "untuned", 0, range(100, 500))
    write_test_scores(tmp_path, "grpo-g8-s1", 150, range(100, 600))
    write_test_scores(tmp_path, "grpo-g8-s2", 150, range(100, 400))
    write_test_scores(tmp_path, "grpo-g8-ga2-s2", 150, range(100, 700))
    report = method_report(tmp_path)
    assert report["methods"]["grpo"]["runs"] == ["grpo-g8-ga2-s2", "grpo-g8-s1"]
    assert report["gaps"]["grpo-untuned"]["seeds"] == [2, 1]


def test_write_report_before_any_test_score(tmp_path: Path) -> None:
    """With nothing scored yet the report is empty, not an error."""
    report = write_report(tmp_path / "runs", tmp_path / "report.json")
    assert report == {"n_problems": 0, "methods": {}, "gaps": {}}
    assert read_json(tmp_path / "report.json") == report
    with pytest.raises(SystemExit):
        parse_args(["--report", "--final"])


def test_report_fills_the_summary_again_from_saved_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that a carried-over summary.csv lost come back from the summaries saved in runs/."""
    runs, path = tmp_path / "runs", tmp_path / "results" / "summary.csv"
    subsets = {
        "primary_1219": {
            "acc_flex": 0.4643,
            "acc_strict": 0.0,
            "format_rate": 0.0,
            "mean_len": 270.8983,
            "trunc_rate": 0.1239,
        },
        "all_1319": {"acc_flex": 0.4625},
    }
    untuned = runs / UNTUNED_RUN_ID / "eval"
    write_json(untuned / "test_step0.json", {"step": 0, "subsets": subsets})
    vote = {"step": 0, "subsets": {"primary_1219": {"acc_maj": 0.3659}}}
    write_json(untuned / "test_step0_maj8.json", vote)
    write_json(untuned / "probe_step0.json", {"step": 0, "acc_flex": 0.348})
    seed2 = runs / "grpo-g8-s2"
    write_json(seed2 / "timing.json", {"train_hours": 3.6394})
    (seed2 / "config.yaml").write_text("method: grpo\nseed: 2\n")
    write_json(seed2 / "eval" / "test_step250.json", {"step": 250, "subsets": subsets})
    write_json(seed2 / "eval" / "probe_step250.json", {"step": 250, "acc_flex": 0.844})
    seed_vote = {"step": 250, "subsets": {"primary_1219": {"acc_maj": 0.4711}}}
    write_json(seed2 / "eval" / "test_step250_maj8.json", seed_vote)
    # Files from another step sort after this row's, so taking the last file would be caught.
    write_json(seed2 / "eval" / "probe_step300.json", {"step": 300, "acc_flex": 0.1})
    other_vote = {"step": 300, "subsets": {"primary_1219": {"acc_maj": 0.2}}}
    write_json(seed2 / "eval" / "test_step300_maj8.json", other_vote)
    write_json(runs / "grpo-sanity-s1" / "eval" / "validation_step30.json", {"step": 30})
    write_json(runs / "broken-s1" / "eval" / "test_step10.json", {"step": 10})
    hourless = runs / "grpo-g8-s3"  # its timing.json lacks train_hours
    write_json(hourless / "timing.json", {"sessions": []})
    write_json(hourless / "eval" / "test_step250.json", {"step": 250, "subsets": subsets})
    path.parent.mkdir(parents=True)
    path.write_text("run_id,method,maj8\nuntuned,untuned,\n")  # an older output's file
    monkeypatch.setattr(evaluate, "setup_logging", lambda log_file=None: None)
    assert evaluate.main(["--report", "--runs-dir", str(runs), "--summary", str(path)]) == 0
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["run_id"]: row for row in csv.DictReader(handle)}
    assert sorted(rows) == ["grpo-g8-s2", "untuned"]  # no test score or unreadable: no row
    first = rows["untuned"]
    assert (first["method"], first["t4_hours"], first["best_step"]) == ("untuned", "0.0", "")
    assert (first["maj8"], first["probe_acc"], first["acc_flex_1219"]) == (
        "0.3659",
        "0.348",
        "0.4643",
    )
    seed = rows["grpo-g8-s2"]
    assert (seed["method"], seed["seed"], seed["best_step"], seed["t4_hours"]) == (
        "grpo",
        "2",
        "250",
        "3.6394",
    )
    assert (seed["probe_acc"], seed["maj8"], seed["acc_flex_1319"]) == ("0.844", "0.4711", "0.4625")
    assert read_json(path.with_name("report.json"))["methods"] == {}
    before = path.read_text()
    assert refresh_summary(runs, path) == ["grpo-g8-s2", "untuned"]
    assert path.read_text() == before  # filling again changes nothing
    assert refresh_summary(tmp_path / "missing", path) == []


def test_the_summary_is_filled_even_when_the_report_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report that raises still leaves the rebuilt table behind, and the error still shows."""
    runs, path = tmp_path / "runs", tmp_path / "results" / "summary.csv"
    write_test_scores(runs, "sft-s1", 1347, range(100, 700))
    write_test_scores(runs, "sft-s1", 1200, range(100, 700))  # two greedy files break the report
    subsets = {
        "primary_1219": {
            "acc_flex": 0.361,
            "acc_strict": 0.361,
            "format_rate": 0.9885,
            "mean_len": 96.0312,
            "trunc_rate": 0.0098,
        },
        "all_1319": {"acc_flex": 0.3578},
    }
    write_json(runs / "untuned" / "eval" / "test_step0.json", {"step": 0, "subsets": subsets})
    monkeypatch.setattr(evaluate, "setup_logging", lambda log_file=None: None)
    with pytest.raises(ValueError, match="expected one greedy test file"):
        evaluate.main(["--report", "--runs-dir", str(runs), "--summary", str(path)])
    with path.open(newline="", encoding="utf-8") as handle:
        assert [row["run_id"] for row in csv.DictReader(handle)] == ["untuned"]
