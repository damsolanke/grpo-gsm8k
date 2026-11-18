"""Tests for the final figures: what is drawn where, when a figure is skipped, and what is saved.

Marks carry a gid (such as "bar:grpo" or "gap:grpo-sft"), so the tests read positions, colors, and
label text back from the figure itself and not only from the numbers saved beside it.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib import colors
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.text import Text

import figures
from data import N_TEST, PILOT_TEST_COUNT, make_id
from utils import read_json, write_json, write_jsonl

PRIMARY = N_TEST - PILOT_TEST_COUNT
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
NAMES = [name for name, _ in figures.FIGURES]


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


@pytest.fixture
def edge_runs(tmp_path: Path) -> Path:
    """Scores that push marks and labels to the edges: zeros, ones, a losing method, a long run."""
    runs = tmp_path / "edge"
    write_test(runs, "untuned", 0, PRIMARY, format_rate=1.0, tokens=384)
    write_json(runs / "untuned" / "eval" / "probe_step0.json", {"acc_flex": 1.0})
    write_vote(runs, "untuned", 0, 1.0, 0.0)
    write_validation(runs, "untuned", {0: 0.99})
    for seed, right in ((1, 0), (2, PRIMARY)):
        run_id = f"grpo-g8-s{seed}"
        write_test(runs, run_id, 123450, right, format_rate=float(seed - 1), tokens=3.0)
        write_json(runs / run_id / "eval" / "probe_step123450.json", {"acc_flex": seed - 1.0})
        write_validation(runs, run_id, {61725: 0.02, 123450: 0.98 if seed == 2 else 0.0})
        write_steps(runs, run_id, 21, float(seed - 1), 384.0)
    write_vote(runs, "grpo-g8-s1", 123450, 0.0, 1.0)
    write_test(runs, "grpo-g8-format-s1", 50, PRIMARY, format_rate=1.0, tokens=384)
    return runs


def one(fig: Figure, gid: str) -> Any:
    """The single mark or label on a figure that carries this gid."""
    found = fig.findobj(lambda artist: isinstance(artist, Artist) and artist.get_gid() == gid)
    assert len(found) == 1, f"{len(found)} artists carry gid {gid!r}"
    return found[0]


def with_gid(fig: Figure, prefix: str) -> list[Artist]:
    """Every mark or label whose gid starts with `prefix`."""
    return fig.findobj(lambda artist: (artist.get_gid() or "").startswith(prefix))


def bar_patches(fig: Figure) -> list[PathPatch]:
    """Every bar drawn on a figure."""
    return [patch for ax in fig.axes for patch in ax.patches if isinstance(patch, PathPatch)]


def drawn_texts(fig: Figure) -> list[Text]:
    """Every piece of text that reaches the image: no hidden text, no tick label out of view."""
    fig.draw_without_rendering()  # tick labels get their text and place in a layout pass
    out_of_view: set[Text] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    out_of_view.update((tick.label1, tick.label2))
    return [
        text
        for text in fig.findobj(Text)
        if text.get_text().strip() and text.get_visible() and text not in out_of_view
    ]


def figure_words(fig: Figure) -> str:
    """The title, subtitle, and note of a figure as one line of text."""
    return " ".join(text.get_text() for text in fig.texts).replace("\n", " ")


def test_rolling_mean_uses_full_windows_only() -> None:
    """A mean is given only once a whole window of values is behind it."""
    assert figures.rolling_mean([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]
    assert figures.rolling_mean([3.0, 6.0], 2) == [4.5]
    assert figures.rolling_mean([3.0], 2) == []


def test_seed_stats_for_one_seed_and_for_several() -> None:
    """One seed has no deviation; several get the sample deviation."""
    assert figures.seed_stats([0.4]) == {"values": [0.4], "mean": 0.4, "std": None}
    stats = figures.seed_stats([0.40, 0.42, 0.44])
    assert stats["mean"] == pytest.approx(0.42)
    assert stats["std"] == pytest.approx(0.02)


def test_share_axis_holds_the_values_on_five_point_steps() -> None:
    """Limits land on multiples of 5 points, stay inside 0 to 100, and thin their ticks."""
    low, high, ticks = figures.share_axis([0.433, 0.601])
    assert (low, high) == (0.40, 0.65)
    assert ticks == pytest.approx([0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    low, high, ticks = figures.share_axis([0.01, 0.99])
    assert (low, high) == (0.0, 1.0)
    assert ticks == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert figures.share_axis([0.30, 0.47])[2] == pytest.approx(
        [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    )
    assert len(figures.share_axis([0.21, 0.74])[2]) <= 7
    low, high, _ = figures.share_axis([0.433, 0.665], headroom=0.19)
    assert (high - 0.665) / (high - low) >= 0.19  # a fifth of the axis is free above the top value
    assert figures.share_axis([0.5, 0.99], headroom=0.19)[1] == 1.0  # but never past 100 percent


def test_score_summary_tells_greedy_from_vote_and_takes_the_latest_step(tmp_path: Path) -> None:
    """A vote file is never read as the greedy score, and the highest step wins."""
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
    """A pass over the first few problems only is not a validation score."""
    run = tmp_path / "grpo-g8-s1"
    write_validation(tmp_path, "grpo-g8-s1", {100: 0.55, 50: 0.5})
    write_json(run / "eval" / "validation_step50_n16.json", {"acc_flex": 0.9})
    assert figures.validation_series(run) == {50: 0.5, 100: 0.55}


def test_step_series_keeps_the_later_entry_and_drops_what_is_not_a_number(tmp_path: Path) -> None:
    """A resumed run's second entry for a step wins, and a missing or NaN value is left out."""
    rows = [
        {"step": 1, "reward_mean": 0.1},
        {"step": 2, "reward_mean": 0.2},
        {"step": 2, "reward_mean": 0.3},
        {"step": 3, "reward_mean": None},
        {"step": 4, "reward_mean": math.nan},
        {"step": 5},
        {"step": 6, "reward_mean": 1},
    ]
    write_jsonl(tmp_path / "grpo-g8-s1" / "metrics.jsonl", rows)
    series = figures.step_series(tmp_path / "grpo-g8-s1", "reward_mean")
    assert series == {1: 0.1, 2: 0.3, 6: 1.0}
    assert figures.step_series(tmp_path / "sft-s1", "reward_mean") == {}


def test_a_seed_mean_exists_only_where_every_seed_has_a_value() -> None:
    """Two seeds at steps 1 to 3 and one at steps 1 to 2 share steps 1 and 2 only."""
    shared = figures.across_seeds([{1: 0.2, 2: 0.4, 3: 0.9}, {1: 0.4, 2: 0.6}, {2: 0.8, 1: 0.6}])
    assert list(shared) == [1, 2]
    assert shared[2]["values"] == [0.4, 0.6, 0.8]
    assert shared[2]["mean"] == pytest.approx(0.6)
    assert figures.across_seeds([]) == {}


def test_best_step_is_the_first_top_score_after_step_zero() -> None:
    """The untuned score at step 0 is never a run's best step, and a tie keeps the earlier save."""
    assert figures.best_step({0: 0.9, 50: 0.5, 100: 0.6, 150: 0.6}) == 100
    assert figures.best_step({0: 0.4}) is None


def test_a_rerun_under_the_fallback_config_replaces_its_original(tmp_path: Path) -> None:
    """With grpo-g8-s2 and grpo-g8-ga2-s2 both on disk, seed 2 is the rerun alone."""
    for name in ("grpo-g8-s1", "grpo-g8-s2", "grpo-g8-ga2-s2", "grpo-g8-kl-s1", "untuned"):
        (tmp_path / name).mkdir()
    (tmp_path / "grpo-g8-s3").write_text("a file, not a run")
    counted = figures.counted_runs(tmp_path, figures.METHOD_RUNS["grpo"])
    assert [run.name for run in counted] == ["grpo-g8-ga2-s2", "grpo-g8-s1"]
    assert figures.counted_runs(tmp_path / "missing", figures.METHOD_RUNS["grpo"]) == []
    write_json(tmp_path / "grpo-g8-s2" / "finished.json", {"step": 300})
    counted = figures.counted_runs(tmp_path, figures.METHOD_RUNS["grpo"])
    assert [run.name for run in counted] == ["grpo-g8-s1", "grpo-g8-s2"]  # a stray rerun folder
    write_json(tmp_path / "grpo-g8-ga2-s2" / "finished.json", {"step": 300})
    counted = figures.counted_runs(tmp_path, figures.METHOD_RUNS["grpo"])
    assert [run.name for run in counted] == ["grpo-g8-ga2-s2", "grpo-g8-s1"]


def test_run_label() -> None:
    """A run is named by its method and seed, and the untuned model by its method alone."""
    assert figures.run_label("untuned", "untuned") == "Untuned"
    assert figures.run_label("grpo", "grpo-g8-ga2-s2") == "GRPO, seed 2"


def test_wrapped_lines_fit_the_width_and_keep_every_word() -> None:
    """Text is broken at spaces only, and each line measures inside the width it was given."""
    text = "Share of the 300 held-out validation problems answered with the right number " * 3
    lines = figures.wrap_to(text, 3.0, 9.5)
    assert " ".join(lines) == " ".join(text.split())
    assert len(lines) > 3
    assert all(figures.text_inches(line, 9.5) <= 3.0 for line in lines)
    assert figures.wrap_to("", 3.0, 9.5) == []


def test_a_bar_starts_square_at_zero_and_ends_at_its_value() -> None:
    """The bar's left edge is the baseline, its tip is the value, and zero draws nothing."""
    fig = Figure(figsize=(6, 2))
    ax = figures.add_axes(fig, 1, 0.5, 4, 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.5, -0.5)
    figures.hbar(ax, 0, 0.42, "#2a78d6", gid="full")
    figures.hbar(ax, 1, 0.0, "#2a78d6", gid="empty")
    figures.hbar(ax, 1, 0.0004, "#2a78d6", gid="sliver")
    full, sliver = bar_patches(fig)
    xs = full.get_path().vertices[:, 0]
    assert xs.min() == 0.0 and xs.max() == pytest.approx(0.42)
    assert list(xs[[0, -2, -1]]) == [0.0, 0.0, 0.0]  # both corners of the start are on the baseline
    assert sorted(set(xs))[1] < 0.42  # the rounding starts before the tip
    assert sliver.get_path().vertices[:, 0].min() == 0.0
    ys = full.get_path().vertices[:, 1]
    assert (ys.min() + ys.max()) / 2 == pytest.approx(0.0)


def test_each_method_bar_shows_its_own_mean_spread_and_seeds(full_runs: Path) -> None:
    """On the test figure every bar, line, ring, and label sits at the number it stands for."""
    fig, data = figures.accuracy_on_test(full_runs)
    expected = {"untuned": [400], "sft": [470, 480, 490], "grpo": [500, 520, 540]}
    for row, (method, rights) in enumerate(expected.items()):
        values = [right / PRIMARY for right in rights]
        mean = sum(values) / len(values)
        bar = one(fig, f"bar:{method}")
        assert bar.get_path().vertices[:, 0].max() == pytest.approx(mean)
        ys = bar.get_path().vertices[:, 1]
        assert (ys.min() + ys.max()) / 2 == pytest.approx(row)
        assert colors.to_hex(bar.get_facecolor()) == figures.COLORS[method]
        assert one(fig, f"value:{method}").get_text() == f"{100 * mean:.1f}%"
        assert data["methods"][method]["mean"] == pytest.approx(mean)
        if len(values) > 1:
            deviation = (max(values) - min(values)) / 2  # three evenly spaced seeds
            assert one(fig, f"spread:{method}").get_xdata() == pytest.approx(
                [mean - deviation, mean + deviation]
            )
            assert list(one(fig, f"spread:{method}").get_ydata()) == [row, row]
            assert sorted(one(fig, f"seeds:{method}").get_xdata()) == pytest.approx(values)
            assert one(fig, f"detail:{method}").get_text() == (
                f"± {100 * deviation:.1f} over 3 seeds"
            )
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    assert labels == ["Untuned", "SFT", "GRPO"]
    assert not with_gid(fig, "detail:untuned")
    assert figures.SPREAD_NOTE in figure_words(fig)


def test_a_single_seed_is_named_and_gets_no_spread_marks(tmp_path: Path) -> None:
    """With one run per method there is no line, ring, or spread note, and the label says so."""
    write_test(tmp_path, "untuned", 0, 400)
    write_test(tmp_path, "grpo-g8-s1", 150, 500)
    fig, data = figures.accuracy_on_test(tmp_path)
    assert one(fig, "detail:grpo").get_text() == "one seed"
    assert not with_gid(fig, "spread:") and not with_gid(fig, "seeds:")
    assert figures.SPREAD_NOTE not in figure_words(fig)
    assert data["methods"]["grpo"]["std"] is None


def test_a_spread_line_stops_at_zero_and_at_one_hundred_percent(edge_runs: Path) -> None:
    """Seeds at 0 and 100 percent deviate by 71 points, drawn only as far as a share can go."""
    fig, data = figures.accuracy_on_test(edge_runs)
    assert data["methods"]["grpo"]["std"] == pytest.approx(0.7071, abs=1e-4)
    assert one(fig, "spread:grpo").get_xdata() == pytest.approx([0.0, 1.0])
    assert fig.axes[0].get_xlim() == (0.0, 1.0)
    assert one(fig, "detail:grpo").get_text() == "± 70.7 over 2 seeds"
    fig, _ = figures.ablations(edge_runs)
    assert one(fig, "spread:Main setting:format_rate").get_xdata() == pytest.approx([0.0, 1.0])
    assert not with_gid(fig, "spread:Main setting:mean_len")  # both seeds wrote 3 tokens


def test_each_gap_is_drawn_with_its_interval_and_every_seed_pairing(full_runs: Path) -> None:
    """The dot is the gap, the line is its interval, and the rings are the single-seed gaps."""
    fig, data = figures.method_gaps(full_runs)
    gaps = data["gaps"]
    assert list(gaps) == ["grpo-untuned", "sft-untuned", "grpo-sft"]
    for name, gap in gaps.items():
        assert one(fig, f"gap:{name}").get_xdata() == pytest.approx([100 * gap["gap"]])
        assert one(fig, f"interval:{name}").get_xdata() == pytest.approx(
            [100 * gap["low"], 100 * gap["high"]]
        )
        assert gap["low"] < gap["gap"] < gap["high"]
        assert one(fig, f"value:{name}").get_text() == f"{100 * gap['gap']:+.1f} points"
        assert one(fig, f"detail:{name}").get_text() == (
            f"{100 * gap['low']:+.1f} to {100 * gap['high']:+.1f}"
        )
    assert gaps["grpo-untuned"]["gap"] == pytest.approx(120 / PRIMARY)
    assert sorted(one(fig, "pairs:grpo-untuned").get_xdata()) == pytest.approx(
        [100 * right / PRIMARY for right in (100, 120, 140)]
    )
    pairs = one(fig, "pairs:grpo-sft").get_xdata()
    assert len(pairs) == 9
    assert sum(pairs) / 9 == pytest.approx(100 * gaps["grpo-sft"]["gap"])
    assert min(pairs) == pytest.approx(100 * 10 / PRIMARY)
    assert "not the choice of seed" in figure_words(fig)


def test_a_losing_method_gives_a_gap_left_of_zero(tmp_path: Path) -> None:
    """A negative gap is drawn left of the zero line, with a minus in its label."""
    write_test(tmp_path, "untuned", 0, 600)
    write_test(tmp_path, "grpo-g8-s1", 150, 500)
    fig, data = figures.method_gaps(tmp_path)
    assert data["gaps"]["grpo-untuned"]["gap"] == pytest.approx(-100 / PRIMARY)
    assert one(fig, "gap:grpo-untuned").get_xdata()[0] < 0 < fig.axes[0].get_xlim()[1]
    assert one(fig, "value:grpo-untuned").get_text() == "-8.2 points"
    assert not with_gid(fig, "pairs:")
    assert "One run per method so far" in figure_words(fig)


def test_validation_means_bars_and_best_steps_are_drawn_where_they_belong(full_runs: Path) -> None:
    """The thick line is the seed mean, its bars one deviation, and each ring a seed's best step."""
    fig, data = figures.validation_curves(full_runs)
    mean = one(fig, "mean:grpo")
    assert list(mean.get_xdata()) == [0, 50, 100, 150]
    assert mean.get_ydata() == pytest.approx([0.43, 0.50, 0.57, 0.60])
    assert colors.to_hex(mean.get_color()) == figures.COLORS["grpo"]
    segments = one(fig, "spread:grpo").get_segments()
    assert [list(segment[:, 0]) for segment in segments] == [[100, 100]]  # the seeds differ there
    assert segments[0][:, 1] == pytest.approx([0.56, 0.58])
    best = one(fig, "best:grpo")
    assert list(best.get_xdata()) == [150, 150, 150]
    assert best.get_ydata() == pytest.approx([0.60, 0.60, 0.60])
    assert one(fig, "seed:grpo-g8-s3").get_ydata() == pytest.approx([0.43, 0.50, 0.58, 0.60])
    assert one(fig, "peak:grpo").get_text() == "mean 60.0% at step 150"
    assert one(fig, "peak:grpo").get_ha() == "right"  # a peak at the last save reads leftward
    assert one(fig, "peak:grpo").get_va() == "bottom"  # and sits above its point
    assert one(fig, "mean:sft").get_ydata() == pytest.approx([0.43, 0.47, 0.49])
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["GRPO, 3 seeds", "SFT, 3 seeds"]
    assert data["methods"]["grpo"]["best_step"] == dict.fromkeys(
        ("grpo-g8-s1", "grpo-g8-s2", "grpo-g8-s3"), 150
    )
    assert data["methods"]["grpo"]["std"]["100"] == pytest.approx(0.01)
    assert data["untuned"] == 0.43


def test_the_panel_holds_both_ends_of_a_deviation_bar(tmp_path: Path) -> None:
    """Two seeds at 42 and 57 percent need a bar down to 38.9 percent, below either seed."""
    write_validation(tmp_path, "untuned", {0: 0.45})
    write_validation(tmp_path, "grpo-g8-s1", {50: 0.42})
    write_validation(tmp_path, "grpo-g8-s2", {50: 0.57})
    fig, data = figures.validation_curves(tmp_path)
    low_end, high_end = one(fig, "spread:grpo").get_segments()[0][:, 1]
    assert (low_end, high_end) == pytest.approx((0.495 - 0.10607, 0.495 + 0.10607), abs=1e-4)
    bottom, top = fig.axes[0].get_ylim()
    assert bottom <= low_end and high_end <= top
    assert data["methods"]["grpo"]["std"]["50"] == pytest.approx(0.10607, abs=1e-4)


def test_a_peak_under_the_top_of_the_panel_is_labeled_from_below(edge_runs: Path) -> None:
    """At 99 percent there is no room above the point, so the label hangs under it."""
    fig, _ = figures.validation_curves(edge_runs)
    peak = one(fig, "peak:grpo")
    assert peak.get_text() == "mean 99.0% at step 0"
    assert (peak.get_va(), peak.get_ha()) == ("top", "left")
    assert "120,000" in [text.get_text() for text in drawn_texts(fig)]  # step numbers get commas


def test_each_seed_gets_a_ring_at_its_own_best_step(tmp_path: Path) -> None:
    """Three seeds with best steps 50, 150, and 100 get rings there, at their own scores."""
    write_validation(tmp_path, "untuned", {0: 0.40})
    write_validation(tmp_path, "grpo-g8-s1", {50: 0.62, 100: 0.50, 150: 0.55})
    write_validation(tmp_path, "grpo-g8-s2", {50: 0.52, 100: 0.50, 150: 0.61})
    write_validation(tmp_path, "grpo-g8-s3", {50: 0.52, 100: 0.64, 150: 0.55})
    fig, data = figures.validation_curves(tmp_path)
    best = one(fig, "best:grpo")
    assert list(best.get_xdata()) == [50, 150, 100]
    assert best.get_ydata() == pytest.approx([0.62, 0.61, 0.64])
    assert best.get_markersize() > one(fig, "mean:grpo").get_markersize()
    assert best.get_markerfacecolor() == "none"  # a ring on a mean still shows the mean's dot
    assert data["methods"]["grpo"]["best_step"] == {
        "grpo-g8-s1": 50,
        "grpo-g8-s2": 150,
        "grpo-g8-s3": 100,
    }
    assert list(one(fig, "untuned:grpo").get_ydata()) == [0.40, 0.40]
    assert "Step 0 is the untuned model." in figure_words(fig)


def test_a_wide_axis_still_leaves_room_above_the_peak(tmp_path: Path) -> None:
    """From 43 to 66 percent the axis keeps enough room for the label to sit above its point."""
    write_validation(tmp_path, "untuned", {0: 0.433})
    for seed, top in ((1, 0.655), (2, 0.660), (3, 0.665)):
        write_validation(tmp_path, f"grpo-g8-s{seed}", {150: 0.55, 300: top})
    fig, _ = figures.validation_curves(tmp_path)
    peak = one(fig, "peak:grpo")
    assert peak.get_text() == "mean 66.0% at step 300"
    assert peak.get_va() == "bottom"


def test_without_an_untuned_score_the_figure_does_not_mention_one(tmp_path: Path) -> None:
    """No untuned validation file means no step 0, no green line, and no sentence about them."""
    write_validation(tmp_path, "grpo-g8-s1", {50: 0.5, 100: 0.6})
    fig, data = figures.validation_curves(tmp_path)
    assert data["untuned"] is None
    assert list(one(fig, "mean:grpo").get_xdata()) == [50, 100]
    assert not with_gid(fig, "untuned:")
    assert "untuned" not in figure_words(fig) and not fig.legends


def test_a_seed_that_stopped_early_does_not_bend_the_mean(full_runs: Path) -> None:
    """With seed 3 stopped after its first save, the mean ends there and still counts 3 seeds."""
    shutil.rmtree(full_runs / "grpo-g8-s3" / "eval")
    write_validation(full_runs, "grpo-g8-s3", {50: 0.44})
    write_steps(full_runs, "grpo-g8-s3", 25, 0.8, 250.0)
    fig, data = figures.validation_curves(full_runs)
    assert list(one(fig, "mean:grpo").get_xdata()) == [0, 50]
    assert one(fig, "mean:grpo").get_ydata() == pytest.approx([0.43, 0.48])
    assert list(one(fig, "seed:grpo-g8-s1").get_xdata()) == [0, 50, 100, 150]
    assert fig.axes[0].get_title(loc="left") == "GRPO, 3 seeds"
    assert one(fig, "peak:grpo").get_text() == "mean 48.0% at step 50"
    assert data["methods"]["grpo"]["best_step"]["grpo-g8-s3"] == 50
    fig, data = figures.training_curves(full_runs)
    assert list(one(fig, "mean:reward").get_xdata()) == [20, 21, 22, 23, 24, 25]
    assert data["reward"]["last_step"] == 25
    assert list(one(fig, "seed:reward:grpo-g8-s1").get_xdata())[-1] == 40


def test_training_curves_draw_the_seed_mean_inside_a_one_deviation_band(full_runs: Path) -> None:
    """Rewards of 0.6, 0.7, and 0.8 give a mean line at 0.7 inside a band from 0.6 to 0.8."""
    fig, data = figures.training_curves(full_runs)
    mean = one(fig, "mean:reward")
    assert list(mean.get_xdata()) == list(range(figures.ROLLING_STEPS, 41))
    assert mean.get_ydata() == pytest.approx([0.7] * 21)
    band = one(fig, "band:reward").get_paths()[0].vertices[:, 1]
    assert band.min() == pytest.approx(0.6) and band.max() == pytest.approx(0.8)
    assert one(fig, "end:reward").get_text() == "70%"
    assert one(fig, "end:tokens").get_text() == "250"
    assert one(fig, "mean:tokens").get_ydata() == pytest.approx([250.0] * 21)
    assert data["reward"]["mean_at_last_step"] == pytest.approx(0.7)
    assert data["reward"]["std"]["40"] == pytest.approx(0.1)
    assert data["reward"]["runs"]["grpo-g8-s2"]["40"] == pytest.approx(0.7)
    assert data["runs"] == ["grpo-g8-s1", "grpo-g8-s2", "grpo-g8-s3"]
    assert [text.get_text() for text in fig.legends[0].get_texts()][0] == "mean of 3 seeds"


def test_each_panel_heading_names_what_its_marks_show(full_runs: Path) -> None:
    """A heading sits over the panel that holds that measure's marks, in both panel figures."""
    fig, _ = figures.training_curves(full_runs)
    assert one(fig, "mean:reward").axes.get_title(loc="left") == "Sampled answers that were right"
    assert one(fig, "mean:tokens").axes.get_title(loc="left") == "Tokens per sampled answer"
    fig, _ = figures.ablations(full_runs)
    headings = {
        "acc_flex": "Test accuracy",
        "format_rate": "Ends with a #### line",
        "mean_len": "Tokens per answer",
    }
    for key, heading in headings.items():
        assert one(fig, f"value:Format bonus:{key}").axes.get_title(loc="left") == heading


def test_a_step_without_a_number_does_not_spoil_the_steps_after_it(tmp_path: Path) -> None:
    """One NaN reward leaves a gap of one step and every later mean stays a number."""
    rows = [
        {"step": step, "reward_mean": math.nan if step == 5 else 0.5, "completion_len_mean": 200.0}
        for step in range(1, 31)
    ]
    write_jsonl(tmp_path / "grpo-g8-s1" / "metrics.jsonl", rows)
    fig, data = figures.training_curves(tmp_path)
    assert one(fig, "mean:reward").get_ydata() == pytest.approx([0.5] * 10)
    assert one(fig, "end:reward").get_text() == "50%"
    assert not fig.legends  # one seed needs no key
    assert all(math.isfinite(value) for value in data["reward"]["mean"].values())


def test_only_the_rerun_of_a_seed_is_drawn(full_runs: Path) -> None:
    """An out-of-memory original left beside its rerun adds no fourth line and no fourth seed."""
    write_validation(full_runs, "grpo-g8-ga2-s2", {50: 0.52, 100: 0.57, 150: 0.60})
    write_steps(full_runs, "grpo-g8-ga2-s2", 40, 0.7, 250.0)
    fig, data = figures.validation_curves(full_runs)
    assert sorted(data["methods"]["grpo"]["runs"]) == ["grpo-g8-ga2-s2", "grpo-g8-s1", "grpo-g8-s3"]
    assert fig.axes[0].get_title(loc="left") == "GRPO, 3 seeds"
    assert not with_gid(fig, "seed:grpo-g8-s2")
    _, data = figures.training_curves(full_runs)
    assert data["runs"] == ["grpo-g8-ga2-s2", "grpo-g8-s1", "grpo-g8-s3"]


def test_ablation_bars_follow_their_rows_and_measures(full_runs: Path) -> None:
    """Each row's three bars end at its accuracy, format rate, and length, all in GRPO's color."""
    fig, data = figures.ablations(full_runs)
    rows = data["rows"]
    assert list(rows) == ["Main setting", "Group of 4", "KL term 0.04", "Format bonus"]
    assert rows["KL term 0.04"]["runs"] == ["grpo-g8-kl-ga2-s1"]
    expected = {
        "Main setting": (520 / PRIMARY, 0.0, 212.0),
        "Group of 4": (490 / PRIMARY, 0.0, 231.0),
        "KL term 0.04": (515 / PRIMARY, 0.0, 208.0),
        "Format bonus": (485 / PRIMARY, 0.91, 96.0),
    }
    for row, (label, values) in enumerate(expected.items()):
        for key, value in zip(("acc_flex", "format_rate", "mean_len"), values, strict=True):
            text = f"{value:.0f}" if key == "mean_len" else f"{100 * value:.1f}%"
            assert one(fig, f"value:{label}:{key}").get_text() == text
            assert one(fig, f"value:{label}:{key}").xy[1] == row
            if value > 0:
                bar = one(fig, f"bar:{label}:{key}")
                assert bar.get_path().vertices[:, 0].max() == pytest.approx(value)
                assert colors.to_hex(bar.get_facecolor()) == figures.COLORS["grpo"]
            else:
                assert not with_gid(fig, f"bar:{label}:{key}")
    assert one(fig, "spread:Main setting:acc_flex").get_xdata() == pytest.approx(
        [500 / PRIMARY, 540 / PRIMARY]
    )
    assert "Each change was trained once, with seed 1, and scored" in figure_words(fig)
    assert "The main setting is the mean of 3 seeds" in figure_words(fig)


def test_the_ablation_subtitle_says_what_the_run_ids_say() -> None:
    """The sentence names a seed only when every ablation ran once with that same seed."""
    main = {"Main setting": {"runs": ["grpo-g8-s1", "grpo-g8-s2"]}}
    same = main | {"Group of 4": {"runs": ["grpo-g4-s1"]}, "KL": {"runs": ["grpo-g8-kl-s1"]}}
    assert "trained once, with seed 1, and" in figures.how_trained(same)
    mixed = main | {"Group of 4": {"runs": ["grpo-g4-s1"]}, "KL": {"runs": ["grpo-g8-kl-s7"]}}
    assert figures.how_trained(mixed).startswith("Each change was trained once and scored")
    twice = main | {"Group of 4": {"runs": ["grpo-g4-s1", "grpo-g4-s2"]}}
    assert figures.how_trained(twice) == "A change trained with several seeds shows their mean."


def test_vote_marks_sit_at_the_greedy_vote_and_sample_scores(full_runs: Path) -> None:
    """Each model's ring, dot, and gray dot are at its three scores, and the label is their gap."""
    fig, data = figures.majority_vote(full_runs)
    rows = data["rows"]
    assert [row["label"] for row in rows.values()] == ["Untuned", "SFT, seed 1", "GRPO, seed 1"]
    expected = {
        "untuned": (400 / PRIMARY, 0.42, 0.30, "untuned"),
        "sft-s1": (480 / PRIMARY, 0.45, 0.35, "sft"),
        "grpo-g8-s1": (520 / PRIMARY, 0.47, 0.40, "grpo"),
    }
    for position, (run_id, (greedy, vote, sample, method)) in enumerate(expected.items()):
        assert one(fig, f"greedy:{run_id}").get_xdata() == pytest.approx([greedy])
        assert one(fig, f"vote:{run_id}").get_xdata() == pytest.approx([vote])
        assert one(fig, f"sample:{run_id}").get_xdata() == pytest.approx([sample])
        assert list(one(fig, f"vote:{run_id}").get_ydata()) == [position]
        assert colors.to_hex(one(fig, f"vote:{run_id}").get_markerfacecolor()) == (
            figures.COLORS[method]
        )
        assert one(fig, f"value:{run_id}").get_text() == f"{100 * (vote - greedy):+.1f} points"
        assert one(fig, f"detail:{run_id}").get_text() == (
            f"from {100 * greedy:.1f}% to {100 * vote:.1f}%"
        )
        sizes = [
            one(fig, f"{mark}:{run_id}").get_markersize() for mark in ("greedy", "vote", "sample")
        ]
        assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == 3  # the three nest


def test_every_figure_is_saved_with_the_numbers_it_drew(full_runs: Path, tmp_path: Path) -> None:
    """The command writes seven PNG files of the set width and one JSON file of their numbers."""
    out = tmp_path / "figures"
    assert figures.main(["--runs-dir", str(full_runs), "--out", str(out)]) == 0
    for name in NAMES:
        png = (out / f"{name}.png").read_bytes()
        assert png[:8] == PNG_SIGNATURE
        assert int.from_bytes(png[16:20], "big") == round(figures.WIDTH * figures.DPI)
    saved = read_json(out / figures.DATA_FILE)
    assert list(saved["figures"]) == NAMES
    assert saved["skipped"] == {} and saved["failed"] == {}
    assert saved["figures"]["test_accuracy"]["methods"]["grpo"]["runs"] == [
        "grpo-g8-s1",
        "grpo-g8-s2",
        "grpo-g8-s3",
    ]
    assert saved["figures"]["probe_accuracy"]["methods"]["grpo"]["mean"] == pytest.approx(0.82)
    assert saved["figures"]["method_gaps"]["gaps"]["grpo-sft"]["seeds"] == [3, 3]
    assert saved["figures"]["majority_vote"]["rows"]["grpo-g8-s1"]["vote"] == 0.47
    assert saved["figures"]["training_curves"]["tokens"]["mean"]["40"] == 250.0


def test_a_figure_waits_until_its_runs_are_scored(tmp_path: Path) -> None:
    """With two test scores only the two test figures are drawn, and each skip gives its reason."""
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
    assert result["failed"] == {}
    assert result["skipped"] == {
        "validation_curves": "needs a trained run with a validation score",
        "training_curves": f"needs a GRPO run with {figures.ROLLING_STEPS} logged steps",
        "ablations": "needs test scores for the main GRPO setting and one ablation",
        "probe_accuracy": "needs probe scores for at least two methods",
        "majority_vote": "needs a model with both a greedy and a maj@8 test score",
    }


def test_nothing_to_draw_is_an_error_and_writes_nothing(tmp_path: Path) -> None:
    """One scored method, or a missing runs folder, exits with 1 and creates no folder."""
    out = tmp_path / "figures"
    write_test(tmp_path / "runs", "untuned", 0, 400)
    assert figures.main(["--runs-dir", str(tmp_path / "runs"), "--out", str(out)]) == 1
    assert figures.main(["--runs-dir", str(tmp_path / "missing"), "--out", str(out)]) == 1
    assert not out.exists()


def test_an_unreadable_run_fails_its_figures_and_spares_the_rest(
    full_runs: Path, tmp_path: Path
) -> None:
    """A second greedy test file breaks the two figures built on the report, and only those."""
    out = tmp_path / "figures"
    assert figures.main(["--runs-dir", str(full_runs), "--out", str(out)]) == 0
    records = (full_runs / "grpo-g8-s1" / "eval" / "test_step150.jsonl").read_text()
    (full_runs / "grpo-g8-s1" / "eval" / "test_step100.jsonl").write_text(records)
    assert figures.main(["--runs-dir", str(full_runs), "--out", str(out)]) == 1
    saved = read_json(out / figures.DATA_FILE)
    assert sorted(saved["failed"]) == ["method_gaps", "test_accuracy"]
    assert "expected one greedy test file, found 2" in saved["failed"]["test_accuracy"]
    assert list(saved["figures"]) == [
        name for name in NAMES if name not in ("test_accuracy", "method_gaps")
    ]
    assert not (out / "test_accuracy.png").exists()  # the copy from the first call is gone
    assert (out / "ablations.png").is_file()


def test_a_summary_without_its_score_is_reported_not_raised(
    full_runs: Path, tmp_path: Path
) -> None:
    """A validation summary with no accuracy fails that figure with the missing key named."""
    write_json(full_runs / "sft-s2" / "eval" / "validation_step200.json", {"seconds": 12.0})
    result = figures.draw_all(full_runs, tmp_path / "figures")
    assert result["failed"] == {"validation_curves": "KeyError: 'acc_flex'"}
    assert len(result["figures"]) == len(NAMES) - 1


def test_a_null_where_a_score_belongs_is_reported_not_raised(
    full_runs: Path, tmp_path: Path
) -> None:
    """A null accuracy in one validation summary fails that figure and leaves the other six."""
    write_json(full_runs / "sft-s2" / "eval" / "validation_step200.json", {"acc_flex": None})
    result = figures.draw_all(full_runs, tmp_path / "figures")
    assert list(result["failed"]) == ["validation_curves"]
    assert result["failed"]["validation_curves"].startswith("TypeError")
    assert len(result["figures"]) == len(NAMES) - 1


def test_a_call_that_can_draw_nothing_leaves_earlier_figures_alone(
    full_runs: Path, tmp_path: Path
) -> None:
    """Pointed at a folder with no usable runs, the command deletes and rewrites nothing."""
    out = tmp_path / "figures"
    figures.draw_all(full_runs, out)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    assert len(before) == len(NAMES) + 1
    write_test(tmp_path / "other", "untuned", 0, 400)
    assert figures.main(["--runs-dir", str(tmp_path / "other"), "--out", str(out)]) == 1
    assert figures.main(["--runs-dir", str(tmp_path / "no such folder"), "--out", str(out)]) == 1
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_a_skipped_figure_loses_its_earlier_file(full_runs: Path, tmp_path: Path) -> None:
    """Once the vote scores are gone, the vote figure from an earlier call is removed."""
    out = tmp_path / "figures"
    figures.draw_all(full_runs, out)
    assert (out / "majority_vote.png").is_file()
    for path in full_runs.glob("*/eval/*_maj8.json"):
        path.unlink()
    result = figures.draw_all(full_runs, out)
    assert "majority_vote" in result["skipped"]
    assert not (out / "majority_vote.png").exists()
    assert "majority_vote" not in read_json(out / figures.DATA_FILE)["figures"]


def test_each_method_keeps_its_own_checked_color() -> None:
    """The three hexes passed the palette check as a set, so a change here means checking again."""
    assert figures.COLORS == {"untuned": "#1baf7a", "sft": "#eb6834", "grpo": "#2a78d6"}
    assert set(figures.COLORS) == set(figures.LABELS) == set(figures.METHOD_RUNS)


@pytest.mark.parametrize("runs_fixture", ["full_runs", "edge_runs"])
@pytest.mark.parametrize("name", NAMES)
def test_text_is_gray_or_black_and_nothing_leaves_the_figure(
    name: str, runs_fixture: str, request: pytest.FixtureRequest
) -> None:
    """Text never wears a method color, bars start at zero, and no ink reaches the image edge."""
    runs = request.getfixturevalue(runs_fixture)
    fig, _ = dict(figures.FIGURES)[name](runs)
    words = drawn_texts(fig)
    assert words
    assert {colors.to_hex(text.get_color()) for text in words} <= {figures.INK, figures.INK_2}
    assert not any(re.search("[\\u2013\\u2014:]", text.get_text()) for text in words)
    for ax in fig.axes:
        if any(isinstance(patch, PathPatch) for patch in ax.patches):
            assert ax.get_xlim()[0] == 0
    frame = fig.bbox
    boxes = [(text.get_text(), text.get_window_extent().padded(-1)) for text in words]
    for label, box in boxes:
        inside = box.x0 >= frame.x0 and box.x1 <= frame.x1 and box.y0 >= frame.y0
        assert inside and box.y1 <= frame.y1, f"{label!r} leaves the figure"
    for index, (label, box) in enumerate(boxes):
        for other, other_box in boxes[index + 1 :]:
            assert not box.overlaps(other_box), f"{label!r} is drawn over {other!r}"
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[:, :, :3]
    edges = (pixels[:3], pixels[-3:], pixels[:, :3], pixels[:, -3:])
    assert all((edge == 255).all() for edge in edges), "ink reaches the edge of the image"
