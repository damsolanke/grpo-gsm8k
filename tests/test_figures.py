"""Tests for the final figures: the numbers they draw, when they are skipped, and their marks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from matplotlib import colors
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.text import Text

import figures
from data import N_TEST, PILOT_TEST_COUNT, make_id
from utils import read_json, write_json, write_jsonl

PRIMARY = N_TEST - PILOT_TEST_COUNT
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_test(
    runs: Path, run_id: str, step: int, right: int, *, format_rate: float = 0.0, tokens: float = 200
) -> None:
    """Greedy test records and summary with the first `right` primary problems answered right."""
    solved = range(PILOT_TEST_COUNT, PILOT_TEST_COUNT + right)
    records = [{"id": make_id("test", i), "correct_flexible": i in solved} for i in range(N_TEST)]
    write_jsonl(runs / run_id / "eval" / f"test_step{step}.jsonl", records)
    primary = {"acc_flex": right / PRIMARY, "format_rate": format_rate, "mean_len": tokens}
    write_json(
        runs / run_id / "eval" / f"test_step{step}.json", {"subsets": {"primary_1219": primary}}
    )


def write_vote(runs: Path, run_id: str, step: int, vote: float, sample: float) -> None:
    """A maj@8 test summary."""
    voted = {"acc_maj": vote, "acc_sample_mean": sample}
    write_json(
        runs / run_id / "eval" / f"test_step{step}_maj8.json",
        {"subsets": {"primary_1219": voted}},
    )


def write_validation(runs: Path, run_id: str, points: dict[int, float]) -> None:
    """One validation summary per step."""
    for step, accuracy in points.items():
        write_json(runs / run_id / "eval" / f"validation_step{step}.json", {"acc_flex": accuracy})


def write_steps(runs: Path, run_id: str, steps: int, reward: float, tokens: float) -> None:
    """A GRPO step log with the same reward and length at every step."""
    rows = [
        {"step": step, "reward_mean": reward, "completion_len_mean": tokens}
        for step in range(1, steps + 1)
    ]
    write_jsonl(runs / run_id / "metrics.jsonl", rows)


@pytest.fixture
def full_runs(tmp_path: Path) -> Path:
    """Every run of the Phase 2 plan with made-up scores."""
    runs = tmp_path / "runs"
    write_test(runs, "untuned", 0, 400, format_rate=0.1, tokens=228)
    write_json(runs / "untuned" / "eval" / "probe_step0.json", {"acc_flex": 0.35})
    write_vote(runs, "untuned", 0, 0.42, 0.30)
    write_validation(runs, "untuned", {0: 0.43})
    for seed, right in ((1, 520), (2, 540), (3, 500)):
        run_id = f"grpo-g8-s{seed}"
        write_test(runs, run_id, 150, right, tokens=210 + seed)
        write_json(runs / run_id / "eval" / "probe_step150.json", {"acc_flex": 0.80 + seed / 100})
        write_validation(runs, run_id, {50: 0.50, 100: 0.55 + seed / 100, 150: 0.60})
        write_steps(runs, run_id, 40, 0.5 + seed / 10, 250.0)
    write_vote(runs, "grpo-g8-s1", 150, 0.47, 0.40)
    for seed, right in ((1, 480), (2, 470), (3, 490)):
        run_id = f"sft-s{seed}"
        write_test(runs, run_id, 1200, right, format_rate=0.97, tokens=118)
        write_json(runs / run_id / "eval" / "probe_step1200.json", {"acc_flex": 0.55})
        write_validation(runs, run_id, {200: 0.47, 400: 0.49})
    write_vote(runs, "sft-s1", 1200, 0.45, 0.35)
    write_test(runs, "grpo-g4-s1", 200, 490, tokens=231)
    write_test(runs, "grpo-g8-kl-ga2-s1", 150, 515, tokens=208)
    write_test(runs, "grpo-g8-format-s1", 100, 485, format_rate=0.91, tokens=96)
    return runs


def test_rolling_mean_uses_full_windows_only() -> None:
    assert figures.rolling_mean([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]
    assert figures.rolling_mean([3.0, 6.0], 2) == [4.5]
    assert figures.rolling_mean([3.0], 2) == []


def test_seed_stats_for_one_seed_and_for_several() -> None:
    assert figures.seed_stats([0.4]) == {"values": [0.4], "mean": 0.4, "std": None}
    stats = figures.seed_stats([0.40, 0.42, 0.44])
    assert stats["mean"] == pytest.approx(0.42)
    assert stats["std"] == pytest.approx(0.02)


def test_share_axis_holds_the_values_on_five_point_steps() -> None:
    low, high, ticks = figures.share_axis([0.433, 0.601])
    assert (low, high) == (0.40, 0.65)
    assert ticks == pytest.approx([0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    low, high, ticks = figures.share_axis([0.01, 0.99])
    assert (low, high) == (0.0, 1.0)
    assert ticks == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


def test_score_summary_tells_greedy_from_vote_and_takes_the_latest_step(tmp_path: Path) -> None:
    run = tmp_path / "grpo-g8-s1"
    write_json(run / "eval" / "test_step150.json", {"kind": "greedy"})
    write_json(run / "eval" / "test_step150_maj8.json", {"kind": "vote"})
    write_json(run / "eval" / "probe_step50.json", {"kind": "early probe"})
    write_json(run / "eval" / "probe_step150.json", {"kind": "probe"})
    assert figures.score_summary(run, "test") == {"kind": "greedy"}
    assert figures.score_summary(run, "maj8") == {"kind": "vote"}
    assert figures.score_summary(run, "probe") == {"kind": "probe"}
    assert figures.score_summary(tmp_path / "sft-s1", "test") is None


def test_validation_series_skips_partial_passes(tmp_path: Path) -> None:
    run = tmp_path / "grpo-g8-s1"
    write_validation(tmp_path, "grpo-g8-s1", {100: 0.55, 50: 0.5})
    write_json(run / "eval" / "validation_step50_n16.json", {"acc_flex": 0.9})
    assert figures.validation_series(run) == {50: 0.5, 100: 0.55}


def test_step_series_keeps_the_later_entry_of_a_repeated_step(tmp_path: Path) -> None:
    rows = [
        {"step": 1, "reward_mean": 0.1},
        {"step": 2, "reward_mean": 0.2},
        {"step": 2, "reward_mean": 0.3},
        {"step": 3, "reward_mean": None},
    ]
    write_jsonl(tmp_path / "grpo-g8-s1" / "metrics.jsonl", rows)
    assert figures.step_series(tmp_path / "grpo-g8-s1", "reward_mean") == {1: 0.1, 2: 0.3}
    assert figures.step_series(tmp_path / "sft-s1", "reward_mean") == {}


def test_run_label() -> None:
    assert figures.run_label("untuned", "untuned") == "Untuned"
    assert figures.run_label("grpo", "grpo-g8-ga2-s2") == "GRPO, seed 2"


def bar_patches(fig: Figure) -> list[PathPatch]:
    """Every bar drawn on a figure."""
    return [patch for ax in fig.axes for patch in ax.patches if isinstance(patch, PathPatch)]


def test_a_bar_starts_square_at_zero_and_ends_at_its_value() -> None:
    fig = Figure(figsize=(6, 2))
    ax = figures.add_axes(fig, 1, 0.5, 4, 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.5, -0.5)
    figures.hbar(ax, 0, 0.42, "#2a78d6")
    figures.hbar(ax, 1, 0.0, "#2a78d6")
    figures.hbar(ax, 1, 0.0004, "#2a78d6")
    full, sliver = bar_patches(fig)
    xs = full.get_path().vertices[:, 0]
    assert xs.min() == 0.0 and xs.max() == pytest.approx(0.42)
    assert sorted(set(xs))[1] < 0.42  # the rounding starts before the tip
    assert sliver.get_path().vertices[:, 0].min() == 0.0


def test_every_figure_is_drawn_from_complete_runs(full_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    assert figures.main(["--runs-dir", str(full_runs), "--out", str(out)]) == 0
    names = [name for name, _ in figures.FIGURES]
    for name in names:
        png = (out / f"{name}.png").read_bytes()
        assert png[:8] == PNG_SIGNATURE
        assert int.from_bytes(png[16:20], "big") == round(figures.WIDTH * figures.DPI)
    saved = read_json(out / figures.DATA_FILE)
    assert list(saved["figures"]) == names and saved["skipped"] == {}

    methods = saved["figures"]["test_accuracy"]["methods"]
    assert methods["untuned"]["mean"] == pytest.approx(400 / PRIMARY)
    assert methods["untuned"]["std"] is None
    assert methods["grpo"]["runs"] == ["grpo-g8-s1", "grpo-g8-s2", "grpo-g8-s3"]
    assert methods["grpo"]["mean"] == pytest.approx(520 / PRIMARY)
    assert methods["grpo"]["std"] == pytest.approx(20 / PRIMARY)
    gaps = saved["figures"]["method_gaps"]["gaps"]
    assert list(gaps) == ["grpo-untuned", "sft-untuned", "grpo-sft"]
    assert gaps["grpo-untuned"]["gap"] == pytest.approx(120 / PRIMARY)
    assert gaps["grpo-untuned"]["low"] < gaps["grpo-untuned"]["gap"] < gaps["grpo-untuned"]["high"]

    curves = saved["figures"]["validation_curves"]
    assert curves["untuned"] == 0.43
    assert curves["methods"]["grpo"]["mean"] == pytest.approx(
        {"0": 0.43, "50": 0.50, "100": 0.57, "150": 0.60}
    )
    assert curves["methods"]["grpo"]["std"]["100"] == pytest.approx(0.01)
    assert curves["methods"]["grpo"]["peak_step"] == 150
    assert curves["methods"]["sft"]["peak_step"] == 400
    training = saved["figures"]["training_curves"]
    assert training["reward"] == {"last_step": 40, "mean_at_last_step": pytest.approx(0.7)}
    assert training["tokens"]["mean_at_last_step"] == pytest.approx(250.0)

    rows = saved["figures"]["ablations"]["rows"]
    assert list(rows) == ["Main setting", "Group of 4", "KL term 0.04", "Format bonus"]
    assert rows["KL term 0.04"]["runs"] == ["grpo-g8-kl-ga2-s1"]
    assert rows["Format bonus"]["format_rate"]["mean"] == 0.91
    assert rows["Main setting"]["mean_len"]["mean"] == pytest.approx(212.0)
    assert saved["figures"]["probe_accuracy"]["methods"]["grpo"]["mean"] == pytest.approx(0.82)
    votes = saved["figures"]["majority_vote"]["rows"]
    assert [row["label"] for row in votes.values()] == ["Untuned", "SFT, seed 1", "GRPO, seed 1"]
    assert votes["grpo-g8-s1"]["vote"] == 0.47
    assert votes["grpo-g8-s1"]["greedy"] == pytest.approx(520 / PRIMARY)


def test_a_figure_waits_until_its_runs_are_scored(tmp_path: Path) -> None:
    runs, out = tmp_path / "runs", tmp_path / "figures"
    write_test(runs, "untuned", 0, 400)
    write_test(runs, "grpo-g8-s1", 150, 500)
    write_steps(runs, "grpo-g8-s1", figures.ROLLING_STEPS - 1, 0.5, 250.0)
    result = figures.draw_all(runs, out)
    assert list(result["figures"]) == ["test_accuracy", "method_gaps"]
    assert sorted(path.name for path in out.iterdir()) == [
        "figures.json",
        "method_gaps.png",
        "test_accuracy.png",
    ]
    assert result["skipped"] == {
        "validation_curves": "needs a trained run with a validation score",
        "training_curves": f"needs a GRPO run with {figures.ROLLING_STEPS} logged steps",
        "ablations": "needs test scores for the main GRPO setting and one ablation",
        "probe_accuracy": "needs probe scores for at least two methods",
        "majority_vote": "needs a model with both a greedy and a maj@8 test score",
    }
    assert result["figures"]["test_accuracy"]["methods"]["grpo"]["std"] is None


def figure_words(fig: Figure) -> list[str]:
    """Every piece of text placed on the figure itself, outside its axes."""
    return [text.get_text() for text in fig.texts]


def test_the_spread_note_appears_only_with_a_second_seed(full_runs: Path, tmp_path: Path) -> None:
    fig, _ = figures.accuracy_on_test(full_runs)
    assert figures.SPREAD_NOTE in figure_words(fig)
    runs = tmp_path / "single"
    write_test(runs, "untuned", 0, 400)
    write_test(runs, "grpo-g8-s1", 150, 500)
    fig, _ = figures.accuracy_on_test(runs)
    assert figures.SPREAD_NOTE not in figure_words(fig)


def test_nothing_to_draw_is_an_error_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "figures"
    write_test(tmp_path / "runs", "untuned", 0, 400)
    assert figures.main(["--runs-dir", str(tmp_path / "runs"), "--out", str(out)]) == 1
    assert figures.main(["--runs-dir", str(tmp_path / "missing"), "--out", str(out)]) == 1
    assert not out.exists()


def test_each_method_keeps_its_own_checked_color() -> None:
    # The three hexes passed the palette check together; changing one means checking again.
    assert figures.COLORS == {"untuned": "#1baf7a", "sft": "#eb6834", "grpo": "#2a78d6"}
    assert set(figures.COLORS) == set(figures.LABELS) == set(figures.METHOD_RUNS)


@pytest.mark.parametrize("name", [name for name, _ in figures.FIGURES])
def test_text_is_ink_and_bars_start_at_zero(name: str, full_runs: Path) -> None:
    fig, _ = dict(figures.FIGURES)[name](full_runs)
    fig.draw_without_rendering()  # tick labels get their text in a layout pass
    inks = {figures.INK, figures.INK_2, figures.MUTED}
    words = [text for text in fig.findobj(Text) if text.get_text().strip()]
    assert words
    assert {colors.to_hex(text.get_color()) for text in words} <= inks
    assert not any(re.search("[\u2013\u2014:]", text.get_text()) for text in words)
    for ax in fig.axes:
        if any(isinstance(patch, PathPatch) for patch in ax.patches):
            assert ax.get_xlim()[0] == 0
    assert {colors.to_hex(patch.get_facecolor()) for patch in bar_patches(fig)} <= set(
        figures.COLORS.values()
    )
