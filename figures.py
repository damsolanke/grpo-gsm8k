"""Final figures from saved scores. No model is loaded and nothing is scored here.

    python figures.py                                   # every figure the saved runs allow
    python figures.py --runs-dir runs --out results/figures

Each figure is drawn from files under runs/<run_id>/ (the eval summaries, the greedy test records,
and metrics.jsonl) and saved as a PNG. A figure whose runs are not scored yet is skipped with a log
line. A figure whose files cannot be read (two greedy test files in one run, a summary without its
score) is reported, the other figures are still drawn, and the exit code is 1. When at least one
figure is drawn, the older PNG of any figure that was not is removed, so the folder matches the
runs. When none can be drawn, nothing in the folder is touched. figures.json, written beside the
images, holds every number that was drawn.

A method keeps one color in every figure, blue for GRPO, orange for SFT, and green for the untuned
model. The three were checked as a set for red-green and blue-yellow color blindness. Where a
method has several seeds the mark is the seed mean, and the line or band through it reaches one
standard deviation to each side. A mean is drawn only where every seed has a value, so it never
mixes seed counts.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator

from evaluate import METHOD_RUNS, UNTUNED_RUN_ID, method_report
from utils import (
    RESULTS_DIR,
    RUNS_DIR,
    SEED_SUFFIX,
    counted_runs,
    read_json,
    read_jsonl,
    setup_logging,
    write_json,
)

LOGGER = logging.getLogger("figures")

FIGURES_DIR = RESULTS_DIR / "figures"
DATA_FILE = "figures.json"
DPI = 200
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]}

# One categorical color per method, validated together on a white surface.
COLORS = {"untuned": "#1baf7a", "sft": "#eb6834", "grpo": "#2a78d6"}
LABELS = {"untuned": "Untuned", "sft": "SFT", "grpo": "GRPO"}
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

GAP_LABELS = {
    "grpo-untuned": "GRPO minus untuned",
    "sft-untuned": "SFT minus untuned",
    "grpo-sft": "GRPO minus SFT",
}
MAIN_LABEL = "Main setting"
# Variants of the main GRPO setting, each matched with its out-of-memory fallback run.
ABLATIONS = (
    ("Group of 4", re.compile(r"grpo-g4(-ga2)?-s\d+")),
    ("KL term 0.04", re.compile(r"grpo-g8-kl(-ga2)?-s\d+")),
    ("Format bonus", re.compile(r"grpo-g8-format(-ga2)?-s\d+")),
)
SCORE_FILES = {
    "test": re.compile(r"test_step(\d+)\.json"),
    "probe": re.compile(r"probe_step(\d+)\.json"),
    "maj8": re.compile(r"test_step(\d+)_maj8\.json"),
}
VALIDATION_FILE = re.compile(r"validation_step(\d+)\.json")
ROLLING_STEPS = 20
TOKEN_LIMIT = 384
# What a figure's builder may raise when a run's files are not as the scripts leave them.
UNREADABLE = (ValueError, KeyError, TypeError)

WIDTH = 7.2  # figure width in inches
MARGIN = 0.3  # blank edge in inches
ROW = 0.5  # height of one bar row in inches
BAR_POINTS = 13.0  # bar thickness
BAR_RADIUS = 3.0  # rounding of a bar's data end, in points
SPREAD_NOTE = (
    "Bar is the seed mean. Line is one standard deviation to each side. Rings are single seeds."
)
# Text is measured at the resolution it is drawn at, since glyph widths shift a little with it.
_MEASURE = FigureCanvasAgg(Figure(figsize=(1, 1), dpi=DPI)).get_renderer()


class NotReady(Exception):
    """A figure's runs are not all scored yet; the message says what is missing."""


def pct(value: float, digits: int = 1) -> str:
    """A share as a percentage, such as 42.2% for 0.4223."""
    return f"{100 * value:.{digits}f}%"


def seed_stats(values: Sequence[float]) -> dict[str, Any]:
    """Per-seed values with their mean and sample standard deviation (None for a single seed)."""
    numbers = [float(value) for value in values]
    return {
        "values": numbers,
        "mean": statistics.fmean(numbers),
        "std": statistics.stdev(numbers) if len(numbers) > 1 else None,
    }


def rolling_mean(values: Sequence[float], window: int) -> list[float]:
    """Mean of every run of `window` consecutive values, so the result is `window - 1` shorter."""
    out: list[float] = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out


def share_axis(
    values: Sequence[float], above: float = 0.02, headroom: float = 0.0
) -> tuple[float, float, list[float]]:
    """Limits on 5-point steps that hold `values` (shares) with some room, and up to 7 ticks.

    `headroom` is the part of the axis to keep clear above the largest value, for a label there.
    It is given up only where the axis would have to pass 100 percent.
    """
    low = max(0, math.floor((min(values) - 0.02) * 20 + 1e-9))
    top = max(max(values) + above, (max(values) - headroom * low / 20) / (1 - headroom))
    high = min(20, math.ceil(top * 20 - 1e-9))
    step = next(size for size in (1, 2, 4, 5, 10, 20) if (high - low) / size <= 6)
    return low / 20, high / 20, [tick / 20 for tick in range(low, high + 1, step)]


def text_inches(text: str, size: float, bold: bool = False) -> float:
    """Width of one line of text in inches at `size` points, in the font in use right now."""
    font = FontProperties(size=size, weight="bold" if bold else "normal")
    return _MEASURE.get_text_width_height_descent(text, font, ismath=False)[0] / DPI


def wrap_to(text: str, inches: float, size: float) -> list[str]:
    """Break text at spaces into lines no wider than `inches` at `size` points."""
    lines: list[str] = []
    for word in text.split():
        if lines and text_inches(f"{lines[-1]} {word}", size) <= inches:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def score_summary(run_dir: Path, kind: str) -> dict[str, Any] | None:
    """A run's saved summary for "test", "probe", or "maj8", or None when it was not scored."""
    found = [
        (int(match.group(1)), path)
        for path in (run_dir / "eval").glob("*.json")
        if (match := SCORE_FILES[kind].fullmatch(path.name))
    ]
    return read_json(max(found)[1]) if found else None


def scored_runs(
    runs_dir: Path, pattern: re.Pattern[str], kind: str
) -> list[tuple[str, dict[str, Any]]]:
    """(run id, summary) for every counted run fitting `pattern` that has a `kind` score."""
    return [
        (run.name, summary)
        for run in counted_runs(runs_dir, pattern)
        if (summary := score_summary(run, kind)) is not None
    ]


def validation_series(run_dir: Path) -> dict[int, float]:
    """Flexible validation accuracy by training step, from full 300-problem passes only."""
    points = {
        int(match.group(1)): float(read_json(path)["acc_flex"])
        for path in (run_dir / "eval").glob("validation_step*.json")
        if (match := VALIDATION_FILE.fullmatch(path.name))
    }
    return dict(sorted(points.items()))


def step_series(run_dir: Path, key: str) -> dict[int, float]:
    """One logged number per training step, leaving out steps without a finite value.

    A step logged twice by a resumed run keeps the later entry.
    """
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return {}
    points = {int(row["step"]): row.get(key) for row in read_jsonl(path)}
    return {
        step: float(value)
        for step, value in sorted(points.items())
        if isinstance(value, int | float) and math.isfinite(value)
    }


def across_seeds(series: Sequence[Mapping[int, float]]) -> dict[int, dict[str, Any]]:
    """Seed statistics at every step that all the seeds reached, so no mean mixes seed counts."""
    if not series:
        return {}
    shared = sorted(set.intersection(*(set(one) for one in series)))
    return {step: seed_stats([one[step] for one in series]) for step in shared}


def best_step(points: Mapping[int, float]) -> int | None:
    """The step whose weights a run keeps: its top validation score after step 0, first on a tie."""
    saves = {step: points[step] for step in sorted(points) if step > 0}
    return max(saves, key=saves.__getitem__) if saves else None


def run_label(method: str, run_id: str) -> str:
    """Row label for one run, such as "GRPO, seed 1"; the untuned model has no seed."""
    match = SEED_SUFFIX.search(run_id)
    return LABELS[method] if match is None else f"{LABELS[method]}, seed {match.group(1)}"


def key_line(color: str, **style: Any) -> Line2D:
    """A legend sample for a line, a band, or a marker."""
    return Line2D([], [], color=color, **style)


def canvas(
    body: float,
    title: str,
    subtitle: str,
    *,
    note: str = "",
    key: tuple[Sequence[Line2D], Sequence[str]] | None = None,
) -> tuple[Figure, float]:
    """A white figure with `body` inches of plot under its title; also the plot's bottom edge.

    The subtitle and the note wrap to the figure width as measured in the font in use. `key` is a
    row of legend samples and their names under the subtitle, in two rows when one is too narrow,
    and `note` goes under the plot.
    """
    inner = WIDTH - 2 * MARGIN
    lines = wrap_to(subtitle, inner, 9.5)
    notes = wrap_to(note, inner, 8.5)
    columns = key_rows = 0
    if key:
        # per entry: a 1.8 em sample, a 0.8 em gap, the name, and 1.6 em before the next entry
        needed = sum(text_inches(name, 9) + 4.2 * 9 / 72 for name in key[1])
        columns = len(key[1]) if needed <= inner else math.ceil(len(key[1]) / 2)
        key_rows = math.ceil(len(key[1]) / columns)
    head = 0.5 + 0.17 * len(lines) + (0.2 + 0.22 * key_rows if key else 0.18)
    foot = 0.42 + (0.1 + 0.155 * len(notes) if notes else 0.0)
    height = head + body + foot
    fig = Figure(figsize=(WIDTH, height), dpi=DPI, facecolor=SURFACE)
    x = MARGIN / WIDTH
    fig.text(x, 1 - 0.2 / height, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(
        x,
        1 - 0.5 / height,
        "\n".join(lines),
        fontsize=9.5,
        color=INK_2,
        va="top",
        linespacing=1.3,
    )
    if key:
        fig.legend(
            *key,
            loc="upper left",
            bbox_to_anchor=(x - 0.008, 1 - (0.52 + 0.17 * len(lines)) / height),
            ncol=columns,
            frameon=False,
            fontsize=9,
            labelcolor=INK_2,
            handlelength=1.8,
            columnspacing=1.6,
            borderaxespad=0.0,
        )
    if notes:
        fig.text(
            x,
            0.12 / height,
            "\n".join(notes),
            fontsize=8.5,
            color=INK_2,
            va="bottom",
            linespacing=1.3,
        )
    return fig, foot


def add_axes(fig: Figure, left: float, bottom: float, width: float, height: float) -> Axes:
    """An axes placed in inches, with no box, no tick marks, and gray tick labels."""
    fig_width, fig_height = fig.get_size_inches()
    ax = fig.add_axes(
        (left / fig_width, bottom / fig_height, width / fig_width, height / fig_height)
    )
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=INK_2, labelsize=9)
    ax.set_axisbelow(True)
    return ax


def data_per_point(ax: Axes) -> tuple[float, float]:
    """Data units covered by one typographic point along x and along y, at the current limits."""
    fig_width, fig_height = ax.get_figure().get_size_inches()
    box = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return (
        abs(x1 - x0) / (box.width * fig_width * 72),
        abs(y1 - y0) / (box.height * fig_height * 72),
    )


def label_room(labels: Sequence[str]) -> float:
    """Inches to leave left of the plot for the longest row label."""
    return MARGIN + 0.14 + max(text_inches(label, 10) for label in labels)


def end_label_inches(main: str, detail: str = "") -> float:
    """Inches an end label takes right of its mark, with the gap before each of its parts."""
    width = 7 / 72 + text_inches(main, 10, bold=True)
    if detail:
        width += 5 / 72 + text_inches(detail, 9)
    return 1.03 * width


def rows_axes(fig: Figure, foot: float, labels: Sequence[str], left: float, width: float) -> Axes:
    """An axes with one labeled row per entry, first row on top, and a vertical hairline grid."""
    ax = add_axes(fig, left, foot, width, ROW * len(labels))
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", colors=INK, labelsize=10, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    return ax


def hbar(ax: Axes, y: float, value: float, color: str, gid: str) -> None:
    """A thin bar from zero with a square start and a rounded data end; nothing at zero."""
    if value <= 0:
        return
    per_x, per_y = data_per_point(ax)
    half = BAR_POINTS / 2 * per_y
    rx = min(BAR_RADIUS * per_x, value)
    ry = min(BAR_RADIUS * per_y, half)
    low, high = y - half, y + half
    vertices = [
        (0.0, low),
        (value - rx, low),
        (value, low),
        (value, low + ry),
        (value, high - ry),
        (value, high),
        (value - rx, high),
        (0.0, high),
        (0.0, low),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    bar = PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", zorder=2, gid=gid)
    ax.add_patch(bar)


def spread_ends(stats: Mapping[str, Any], top: float | None) -> tuple[float, float]:
    """One standard deviation to each side of the mean, kept between zero and `top`.

    A share cannot pass 100 percent and nothing here goes below zero, so the line stops there even
    when the deviation is larger.
    """
    spread = stats["std"] or 0.0
    high = stats["mean"] + spread
    return max(0.0, stats["mean"] - spread), high if top is None else min(top, high)


def reach(stats: Mapping[str, Any], top: float | None = 1.0, rings: bool = True) -> float:
    """The largest x a row's marks get to: the end of its spread line, or its highest ring."""
    end = spread_ends(stats, top)[1]
    return max(end, *stats["values"]) if rings else end


def seed_marks(
    ax: Axes,
    y: float,
    stats: Mapping[str, Any],
    gid: str,
    top: float | None = 1.0,
    rings: bool = True,
) -> None:
    """Draw the seed spread on a row; nothing for a single seed or for seeds that all agree.

    The line reaches one standard deviation to each side of the mean, within zero and `top`. With
    `rings`, each seed is also drawn as a ring.
    """
    if not stats["std"]:
        return
    low, high = spread_ends(stats, top)
    cap = 3.5 * data_per_point(ax)[1]
    ax.plot(
        [low, high],
        [y, y],
        color=INK,
        linewidth=1.2,
        solid_capstyle="butt",
        zorder=3,
        gid=f"spread:{gid}",
    )
    for end in (low, high):
        ax.plot([end, end], [y - cap, y + cap], color=INK, linewidth=1.2, zorder=3)
    if rings:
        ax.plot(
            stats["values"],
            [y] * len(stats["values"]),
            linestyle="none",
            marker="o",
            markersize=4.6,
            markerfacecolor=SURFACE,
            markeredgecolor=INK,
            markeredgewidth=1.0,
            zorder=4,
            clip_on=False,
            gid=f"seeds:{gid}",
        )


def end_label(ax: Axes, x: float, y: float, main: str, detail: str, gid: str) -> None:
    """A value just right of `x` on a row: `main` in bold ink, `detail` after it in gray.

    Both parts sit on a patch of the surface color, so a gridline that reaches the label breaks
    around the text instead of running through it.
    """
    first = ax.annotate(
        main,
        xy=(x, y),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=INK,
        bbox={"boxstyle": "square,pad=0.15", "facecolor": SURFACE, "edgecolor": "none"},
        annotation_clip=False,
        gid=f"value:{gid}",
    )
    if detail:
        ax.annotate(
            detail,
            xy=(1, 0.5),
            xycoords=first,
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK_2,
            bbox={"boxstyle": "square,pad=0.15", "facecolor": SURFACE, "edgecolor": "none"},
            annotation_clip=False,
            gid=f"detail:{gid}",
        )


def spread_detail(method: str, stats: Mapping[str, Any]) -> str:
    """The text after a mean accuracy: its seed spread, or that a trained method has one seed."""
    if stats["std"] is None:
        return "" if method == "untuned" else "one seed"
    return f"± {100 * stats['std']:.1f} over {len(stats['values'])} seeds"


def percent_axis(ax: Axes, ticks: Sequence[float], limit: float) -> None:
    """An x axis of shares from zero to `limit`, with percent labels at `ticks` and a baseline."""
    ax.set_xlim(0, limit)
    ax.set_xticks(list(ticks), [f"{100 * tick:.0f}%" for tick in ticks])
    ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)


def method_bars(
    stats: Mapping[str, Mapping[str, Any]], title: str, subtitle: str, note: str
) -> Figure:
    """One bar per method from zero, with seed spread and the value at the tip.

    `note` explains the spread marks, so it is left out when no method has a second seed.
    """
    methods = [method for method in METHOD_RUNS if method in stats]
    labels = [LABELS[method] for method in methods]
    ends = {m: (pct(stats[m]["mean"]), spread_detail(m, stats[m])) for m in methods}
    spread = any(stats[method]["std"] is not None for method in methods)
    fig, foot = canvas(ROW * len(methods), title, subtitle, note=note if spread else "")
    left = label_room(labels)
    room = max(end_label_inches(*ends[method]) for method in methods)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - MARGIN - room)
    top = max(0.1, math.ceil(max(reach(stats[m]) for m in methods) * 10 - 1e-9) / 10)
    step = 0.1 if top <= 0.6 else 0.2
    percent_axis(ax, [i * step for i in range(int(top / step + 1e-9) + 1)], top)
    for row, method in enumerate(methods):
        hbar(ax, row, stats[method]["mean"], COLORS[method], gid=f"bar:{method}")
        seed_marks(ax, row, stats[method], gid=method)
        end_label(ax, reach(stats[method]), row, *ends[method], gid=method)
    return fig


def accuracy_on_test(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Greedy accuracy of each method on the 1,219 unseen test problems."""
    report = method_report(runs_dir)
    stats = {
        method: {"runs": entry["runs"], **seed_stats(entry["acc_flex_1219"])}
        for method, entry in report["methods"].items()
    }
    if len(stats) < 2:
        raise NotReady("needs test scores for at least two methods")
    fig = method_bars(
        stats,
        "Accuracy on unseen GSM8K test problems",
        f"Share of the {report['n_problems']:,} test problems answered with the right number. "
        "Greedy decoding, up to 384 new tokens, each trained run scored at its best validation "
        "step.",
        SPREAD_NOTE,
    )
    return fig, {"n_problems": report["n_problems"], "methods": stats}


def probe_accuracy(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Greedy accuracy of each method on the 500 templated probe problems."""
    stats: dict[str, dict[str, Any]] = {}
    for method, pattern in METHOD_RUNS.items():
        scored = scored_runs(runs_dir, pattern, "probe")
        if scored:
            stats[method] = {
                "runs": [run_id for run_id, _ in scored],
                **seed_stats([summary["acc_flex"] for _, summary in scored]),
            }
    if len(stats) < 2:
        raise NotReady("needs probe scores for at least two methods")
    fig = method_bars(
        stats,
        "Accuracy on the probe set",
        "Share of 500 templated arithmetic word problems answered with the right number. None of "
        "them come from GSM8K, and no method trained on them.",
        SPREAD_NOTE,
    )
    return fig, {"n_problems": 500, "methods": stats}


def method_gaps(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Each gap between two methods: its bootstrap interval over problems and its seed pairings.

    The interval resamples test problems only, so the gap for every pairing of one seed with one
    seed is drawn under it to show how far the choice of seed moves the gap.
    """
    report = method_report(runs_dir)
    gaps: dict[str, dict[str, Any]] = {}
    for name in GAP_LABELS:
        if name in report["gaps"]:
            first, second = (report["methods"][m]["acc_flex_1219"] for m in name.split("-"))
            gaps[name] = {**report["gaps"][name], "pairs": [a - b for a in first for b in second]}
    if not gaps:
        raise NotReady("needs test scores for two methods")
    labels = [GAP_LABELS[name] for name in gaps]
    paired = any(len(gap["pairs"]) > 1 for gap in gaps.values())
    resamples = next(iter(gaps.values()))["resamples"]
    ends = {
        name: (
            f"{100 * gap['gap']:+.1f} points",
            f"{100 * gap['low']:+.1f} to {100 * gap['high']:+.1f}",
        )
        for name, gap in gaps.items()
    }
    fig, foot = canvas(
        ROW * len(gaps),
        "How far apart the methods are",
        f"Difference in accuracy on the same {report['n_problems']:,} test problems, in percentage "
        f"points. The line is a 95 percent paired bootstrap interval over problems ({resamples:,} "
        "resamples of correctness averaged over seeds).",
        note=(
            "The line covers the draw of test problems, not the choice of seed. Each ring is the "
            "gap for one pairing of single seeds."
            if paired
            else "One run per method so far. The line covers the draw of test problems, not the "
            "choice of seed."
        ),
    )
    left = label_room(labels)
    room = max(end_label_inches(*ends[name]) for name in gaps)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - MARGIN - room)
    drawn = [100 * v for gap in gaps.values() for v in (gap["low"], gap["high"], *gap["pairs"])]
    low, high = min(0.0, *drawn), max(0.0, *drawn)
    pad = 0.08 * (high - low) or 1.0
    ax.set_xlim(low - pad, high + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(lambda value, _: "0" if abs(value) < 1e-9 else f"{value:+g}")
    ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
    for row, (name, gap) in enumerate(gaps.items()):
        pairs = [100 * value for value in gap["pairs"]]
        line = row - 0.13 if len(pairs) > 1 else row
        interval = [100 * gap["low"], 100 * gap["high"]]
        ax.plot(
            interval,
            [line, line],
            color=INK,
            linewidth=1.5,
            solid_capstyle="round",
            zorder=3,
            gid=f"interval:{name}",
        )
        ax.plot(
            [100 * gap["gap"]],
            [line],
            marker="o",
            markersize=7.5,
            markerfacecolor=INK,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
            gid=f"gap:{name}",
        )
        if len(pairs) > 1:
            ax.plot(
                pairs,
                [row + 0.17] * len(pairs),
                linestyle="none",
                marker="o",
                markersize=4.6,
                markerfacecolor=SURFACE,
                markeredgecolor=INK_2,
                markeredgewidth=1.0,
                zorder=3,
                gid=f"pairs:{name}",
            )
        end_label(ax, max(interval[1], 0.0, *pairs), row, *ends[name], gid=name)
    return fig, {"n_problems": report["n_problems"], "gaps": gaps}


def validation_curves(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Validation accuracy during training, one panel per trained method, seeds and their mean."""
    start = validation_series(runs_dir / UNTUNED_RUN_ID).get(0)
    origin = {} if start is None else {0: start}
    lines: dict[str, dict[str, dict[int, float]]] = {}
    for method in ("grpo", "sft"):
        runs = {
            run.name: origin | points
            for run in counted_runs(runs_dir, METHOD_RUNS[method])
            if (points := validation_series(run))
        }
        if runs:
            lines[method] = runs
    if not lines:
        raise NotReady("needs a trained run with a validation score")
    several = any(len(runs) > 1 for runs in lines.values())
    handles: list[Line2D] = []
    names: list[str] = []
    # wider than a mean's dot and unfilled, so a ring that lands on a mean still shows both
    ring = {"linestyle": "none", "marker": "o", "markerfacecolor": "none", "markersize": 9}
    if several:
        handles += [
            key_line(INK_2, linewidth=1.5, marker="o", markersize=5.5, markeredgecolor=SURFACE),
            key_line(INK_2, linewidth=0.9, alpha=0.55),
            key_line(INK_2, **ring, markeredgewidth=1.2),
        ]
        names += ["seed mean", "single seed", "best step of a seed"]
    if start is not None:
        handles.append(key_line(COLORS["untuned"], linewidth=1.5))
        names.append("untuned model")
    body = 2.6
    fig, foot = canvas(
        body,
        "Validation accuracy during training",
        "Share of the 300 held-out validation problems answered with the right number, scored "
        "after every save."
        + (" Step 0 is the untuned model." if start is not None else "")
        + " The weights kept for testing are the ones from each seed's best step."
        + (" Bars on a mean reach one standard deviation to each side." if several else ""),
        key=(handles, names) if handles else None,
    )
    means = {method: across_seeds(list(runs.values())) for method, runs in lines.items()}
    drawn = [value for runs in lines.values() for run in runs.values() for value in run.values()]
    for mean in means.values():
        for entry in mean.values():
            drawn += [entry["mean"] - (entry["std"] or 0.0), entry["mean"] + (entry["std"] or 0.0)]
    low, high, ticks = share_axis(drawn, headroom=0.19)
    left, gap = MARGIN + 0.1 + text_inches("100%", 9), 0.45
    panel = (WIDTH - left - MARGIN - gap * (len(lines) - 1)) / len(lines)
    data: dict[str, Any] = {"untuned": start, "methods": {}}
    for column, (method, runs) in enumerate(lines.items()):
        mean, color = means[method], COLORS[method]
        steps = list(mean)
        last = max(step for run in runs.values() for step in run)
        ax = add_axes(fig, left + column * (panel + gap), foot + 0.22, panel, body - 0.5)
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.set_ylim(low, high)
        ax.set_yticks(ticks, [f"{100 * tick:.0f}%" for tick in ticks] if column == 0 else [])
        ax.set_xlim(-0.04 * last, 1.04 * last)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10], integer=True))
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        ax.set_xlabel("Training step", fontsize=9, color=INK_2, labelpad=4)
        ax.axhline(low, color=AXIS, linewidth=1.0, zorder=1)
        if start is not None:
            ax.axhline(
                start, color=COLORS["untuned"], linewidth=1.5, zorder=2, gid=f"untuned:{method}"
            )
        best = {run_id: best_step(run) for run_id, run in runs.items()}
        if len(runs) > 1:
            for run_id, run in runs.items():
                ax.plot(
                    list(run),
                    list(run.values()),
                    color=color,
                    linewidth=0.9,
                    alpha=0.55,
                    zorder=3,
                    gid=f"seed:{run_id}",
                )
            spread = [(step, entry) for step, entry in mean.items() if entry["std"]]
            if spread:
                bars = ax.errorbar(
                    [step for step, _ in spread],
                    [entry["mean"] for _, entry in spread],
                    yerr=[entry["std"] for _, entry in spread],
                    fmt="none",
                    ecolor=color,
                    elinewidth=1.2,
                    capsize=2.5,
                    zorder=4,
                )
                bars.lines[2][0].set_gid(f"spread:{method}")
        ax.plot(
            steps,
            [mean[step]["mean"] for step in steps],
            color=color,
            linewidth=1.5,
            marker="o",
            markersize=6.5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=5,
            clip_on=False,
            gid=f"mean:{method}",
        )
        if len(runs) > 1:
            marked = [(run_id, step) for run_id, step in best.items() if step is not None]
            ax.plot(
                [step for _, step in marked],
                [runs[run_id][step] for run_id, step in marked],
                **ring,
                color=color,
                markeredgewidth=1.2,
                zorder=6,
                clip_on=False,
                gid=f"best:{method}",
            )
        peak = max(steps, key=lambda step: mean[step]["mean"])
        spot = (peak - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0])
        reach_up = mean[peak]["mean"] + (mean[peak]["std"] or 0.0)
        above = (high - reach_up) / data_per_point(ax)[1] >= 24  # points a label needs
        ax.annotate(
            f"{'mean ' if len(runs) > 1 else ''}{pct(mean[peak]['mean'])} at step {peak:,}",
            xy=(peak, reach_up if above else mean[peak]["mean"] - (mean[peak]["std"] or 0.0)),
            xytext=(0, 7 if above else -7),
            textcoords="offset points",
            va="bottom" if above else "top",
            ha="left" if spot < 0.25 else "right" if spot > 0.75 else "center",
            fontsize=9,
            fontweight="bold",
            color=INK,
            path_effects=[withStroke(linewidth=3, foreground=SURFACE)],  # readable across a line
            gid=f"peak:{method}",
        )
        ax.set_title(
            f"{LABELS[method]}, {len(runs)} seed{'s' if len(runs) != 1 else ''}",
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=INK,
            pad=6,
        )
        data["methods"][method] = {
            "runs": {
                run_id: {str(step): value for step, value in run.items()}
                for run_id, run in runs.items()
            },
            "best_step": best,
            "mean": {str(step): entry["mean"] for step, entry in mean.items()},
            "std": {str(step): entry["std"] for step, entry in mean.items()},
            "peak_step": peak,
        }
    return fig, data


def smoothed(runs: Sequence[Path], key: str) -> dict[str, dict[int, float]]:
    """Each run's logged `key` as a mean over its last ROLLING_STEPS logged steps, by step."""
    out: dict[str, dict[int, float]] = {}
    for run in runs:
        points = step_series(run, key)
        rolled = rolling_mean(list(points.values()), ROLLING_STEPS)
        if rolled:
            out[run.name] = dict(zip(list(points)[ROLLING_STEPS - 1 :], rolled, strict=True))
    return out


def training_curves(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """GRPO training reward and completion length by step, smoothed, seeds and their mean."""
    runs = counted_runs(runs_dir, METHOD_RUNS["grpo"])
    panels = (
        ("tokens", "Tokens per sampled answer", smoothed(runs, "completion_len_mean")),
        ("reward", "Sampled answers that were right", smoothed(runs, "reward_mean")),
    )
    means = {name: across_seeds(list(series.values())) for name, _, series in panels}
    if not all(means.values()):
        raise NotReady(f"needs a GRPO run with {ROLLING_STEPS} logged steps")
    color = COLORS["grpo"]
    seeds = len(panels[0][2])
    height = 1.75
    fig, foot = canvas(
        2 * height + 0.35,
        "GRPO training, step by step",
        f"Each point is the mean of the last {ROLLING_STEPS} steps. The reward is 1 for a sampled "
        "answer whose final number is right and 0 otherwise, so the top panel is the share of "
        "sampled answers that were right.",
        key=(
            (
                [
                    key_line(color, linewidth=1.5),
                    key_line(color, linewidth=7, alpha=0.18, solid_capstyle="butt"),
                    key_line(color, linewidth=0.9, alpha=0.5),
                ],
                [f"mean of {seeds} seeds", "one standard deviation to each side", "single seed"],
            )
            if seeds > 1
            else None
        ),
    )
    ends = {name: list(mean.values())[-1]["mean"] for name, mean in means.items()}
    end_text = {"reward": pct(ends["reward"], 0), "tokens": f"{ends['tokens']:.0f}"}
    left = MARGIN + 0.1 + text_inches("100%", 9)
    room = 1.03 * max(8 / 72 + text_inches(text, 9.5, bold=True) for text in end_text.values())
    data: dict[str, Any] = {"window": ROLLING_STEPS, "runs": sorted(panels[0][2])}
    for row, (name, heading, series) in enumerate(panels):
        ax = add_axes(
            fig, left, foot + row * (height + 0.35), WIDTH - left - MARGIN - room, height - 0.25
        )
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        mean = means[name]
        steps = list(mean)
        values = [mean[step]["mean"] for step in steps]
        ax.set_xlim(0, max(step for run in series.values() for step in run))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], integer=True))
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        if name == "reward":
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_ylim(0, TOKEN_LIMIT * 1.08)
            ax.set_yticks([0, 100, 200, 300])
            ax.axhline(TOKEN_LIMIT, color=AXIS, linewidth=1.0, zorder=1)
            ax.annotate(
                f"{TOKEN_LIMIT}-token limit",
                xy=(0, TOKEN_LIMIT),
                xytext=(4, -3),
                textcoords="offset points",
                va="top",
                fontsize=8.5,
                color=INK_2,
            )
            ax.set_xlabel("Training step", fontsize=9, color=INK_2, labelpad=4)
        ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
        if seeds > 1:
            spread = [mean[step]["std"] for step in steps]
            ax.fill_between(
                steps,
                [value - std for value, std in zip(values, spread, strict=True)],
                [value + std for value, std in zip(values, spread, strict=True)],
                color=color,
                alpha=0.18,
                linewidth=0,
                zorder=2,
                gid=f"band:{name}",
            )
            for run_id, run in series.items():
                ax.plot(
                    list(run),
                    list(run.values()),
                    color=color,
                    linewidth=0.9,
                    alpha=0.5,
                    zorder=3,
                    gid=f"seed:{name}:{run_id}",
                )
        ax.plot(steps, values, color=color, linewidth=1.5, zorder=4, gid=f"mean:{name}")
        ax.plot(
            steps[-1:],
            values[-1:],
            marker="o",
            markersize=6.5,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=5,
            clip_on=False,
        )
        ax.annotate(
            end_text[name],
            xy=(steps[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            annotation_clip=False,
            path_effects=[withStroke(linewidth=3, foreground=SURFACE)],
            gid=f"end:{name}",
        )
        ax.set_title(heading, loc="left", fontsize=10, fontweight="bold", color=INK, pad=6)
        data[name] = {
            "runs": {
                run_id: {str(step): value for step, value in run.items()}
                for run_id, run in series.items()
            },
            "mean": {str(step): mean[step]["mean"] for step in steps},
            "std": {str(step): mean[step]["std"] for step in steps},
            "last_step": steps[-1],
            "mean_at_last_step": values[-1],
        }
    return fig, data


def how_trained(rows: Mapping[str, Mapping[str, Any]]) -> str:
    """One sentence on how often the ablations in `rows` were trained, read from their run ids."""
    runs = [row["runs"] for label, row in rows.items() if label != MAIN_LABEL]
    if any(len(run_ids) > 1 for run_ids in runs):
        return "A change trained with several seeds shows their mean."
    seeds = {match.group(1) for (run_id,) in runs if (match := SEED_SUFFIX.search(run_id))}
    with_seed = f", with seed {seeds.pop()}," if len(seeds) == 1 else ""
    return f"Each change was trained once{with_seed} and scored on the 1,219 test problems."


def ablations(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Each ablation beside the main GRPO setting: accuracy, strict format, and length."""
    measures = (
        ("Test accuracy", "acc_flex"),
        ("Ends with a #### line", "format_rate"),
        ("Tokens per answer", "mean_len"),
    )
    rows: dict[str, dict[str, Any]] = {}
    for label, pattern in ((MAIN_LABEL, METHOD_RUNS["grpo"]), *ABLATIONS):
        scored = scored_runs(runs_dir, pattern, "test")
        if scored:
            primary = [summary["subsets"]["primary_1219"] for _, summary in scored]
            rows[label] = {
                "runs": [run_id for run_id, _ in scored],
                **{key: seed_stats([entry[key] for entry in primary]) for _, key in measures},
            }
    if MAIN_LABEL not in rows or len(rows) < 2:
        raise NotReady("needs test scores for the main GRPO setting and one ablation")
    labels = list(rows)
    seeds = len(rows[MAIN_LABEL]["runs"])
    fig, foot = canvas(
        ROW * len(labels) + 0.3,
        "What each change to GRPO did",
        "One change at a time to the main setting (groups of 8 answers per problem, no KL term, "
        f"reward for the right number only). {how_trained(rows)}",
        note=(
            f"The main setting is the mean of {seeds} seeds, and a line is one standard "
            "deviation to each side."
            if seeds > 1
            else ""
        ),
    )
    left, gap = label_room(labels), 0.3
    panel = (WIDTH - left - MARGIN - gap * (len(measures) - 1)) / len(measures)
    for column, (heading, key) in enumerate(measures):
        ax = rows_axes(
            fig,
            foot,
            labels if column == 0 else [""] * len(labels),
            left + column * (panel + gap),
            panel,
        )
        top = None if key == "mean_len" else 1.0
        if key == "mean_len":
            ax.set_xlim(0, TOKEN_LIMIT * 1.45)
            ax.set_xticks([0, 100, 200, 300])
            ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
        else:
            full = max(reach(rows[label][key], rings=False) for label in labels) > 0.5
            percent_axis(ax, [0, 0.5, 1.0] if full else [0, 0.25, 0.5], 1.6 if full else 0.85)
        for row, label in enumerate(labels):
            stats = rows[label][key]
            text = f"{stats['mean']:.0f}" if key == "mean_len" else pct(stats["mean"])
            hbar(ax, row, stats["mean"], COLORS["grpo"], gid=f"bar:{label}:{key}")
            seed_marks(ax, row, stats, gid=f"{label}:{key}", top=top, rings=False)
            end_label(ax, reach(stats, top, rings=False), row, text, "", gid=f"{label}:{key}")
        ax.set_title(heading, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=6)
    return fig, {"n_problems": 1219, "rows": rows}


def majority_vote(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Greedy accuracy against the majority vote of 8 samples, for each model that has both."""
    rows: dict[str, dict[str, Any]] = {}
    for method, pattern in METHOD_RUNS.items():
        for run in counted_runs(runs_dir, pattern):
            greedy, vote = score_summary(run, "test"), score_summary(run, "maj8")
            if greedy is None or vote is None:
                continue
            voted = vote["subsets"]["primary_1219"]
            rows[run.name] = {
                "method": method,
                "label": run_label(method, run.name),
                "greedy": greedy["subsets"]["primary_1219"]["acc_flex"],
                "vote": voted["acc_maj"],
                "sample": voted["acc_sample_mean"],
            }
    if not rows:
        raise NotReady("needs a model with both a greedy and a maj@8 test score")
    labels = [row["label"] for row in rows.values()]
    ends = {
        run_id: (
            f"{100 * (row['vote'] - row['greedy']):+.1f} points",
            f"from {pct(row['greedy'])} to {pct(row['vote'])}",
        )
        for run_id, row in rows.items()
    }
    dot = {"linestyle": "none", "marker": "o", "clip_on": False}
    fig, foot = canvas(
        ROW * len(labels),
        "What a vote of 8 samples adds",
        "Accuracy on the 1,219 test problems. The vote takes the most common answer among 8 "
        "samples drawn at temperature 1.0, and the gray dot is how often one such sample is right.",
        key=(
            [
                key_line(INK, **dot, markersize=10, markerfacecolor=SURFACE, markeredgewidth=1.5),
                key_line(INK, **dot, markersize=7, markeredgecolor=SURFACE),
                key_line(MUTED, **dot, markersize=3.5),
            ],
            ["greedy answer", "vote of 8 samples", "one sample"],
        ),
    )
    left = label_room(labels)
    room = max(end_label_inches(*ends[run_id]) for run_id in rows)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - MARGIN - room)
    low, high, ticks = share_axis(
        [row[key] for row in rows.values() for key in ("greedy", "vote", "sample")]
    )
    ax.set_xlim(low, high)
    ax.set_xticks(ticks, [f"{100 * tick:.0f}%" for tick in ticks])
    for position, (run_id, row) in enumerate(rows.items()):
        color = COLORS[row["method"]]
        ax.plot([row["greedy"], row["vote"]], [position] * 2, color=color, linewidth=1.5, zorder=2)
        ax.plot(
            [row["greedy"]],
            [position],
            **dot,
            markersize=10,
            markerfacecolor=SURFACE,
            markeredgecolor=color,
            markeredgewidth=1.5,
            zorder=3,
            gid=f"greedy:{run_id}",
        )
        ax.plot(
            [row["vote"]],
            [position],
            **dot,
            markersize=7,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
            gid=f"vote:{run_id}",
        )
        # ring, dot, and small dot nest, so all three show even where the scores are equal
        ax.plot(
            [row["sample"]],
            [position],
            **dot,
            markersize=3.5,
            color=MUTED,
            zorder=5,
            gid=f"sample:{run_id}",
        )
        end_label(
            ax, max(row["greedy"], row["vote"], row["sample"]), position, *ends[run_id], gid=run_id
        )
    return fig, {"n_problems": 1219, "rows": rows}


FIGURES: tuple[tuple[str, Callable[[Path], tuple[Figure, dict[str, Any]]]], ...] = (
    ("test_accuracy", accuracy_on_test),
    ("method_gaps", method_gaps),
    ("validation_curves", validation_curves),
    ("training_curves", training_curves),
    ("ablations", ablations),
    ("probe_accuracy", probe_accuracy),
    ("majority_vote", majority_vote),
)


def draw_all(runs_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Draw every figure the saved runs allow; returns what was drawn, skipped, and unreadable.

    When at least one figure is drawn, a figure that is skipped or unreadable loses any PNG an
    earlier call left for it, so the folder never shows a figure the current runs do not support.
    When nothing can be drawn the folder is left as it is, since `runs_dir` is then most likely
    not the folder that was meant.
    """
    drawn: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    failed: dict[str, str] = {}
    undrawn: list[Path] = []
    with matplotlib.rc_context(FONT):
        for name, build in FIGURES:
            target = out_dir / f"{name}.png"
            try:
                fig, data = build(runs_dir)
            except NotReady as exc:
                skipped[name] = str(exc)
                LOGGER.info("skipped %s: %s", name, exc)
            except UNREADABLE as exc:
                failed[name] = f"{type(exc).__name__}: {exc}"
                LOGGER.error("could not draw %s from %s", name, runs_dir, exc_info=True)
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(target, dpi=DPI, facecolor=SURFACE)
                drawn[name] = data
                LOGGER.info("wrote %s", target)
                continue
            undrawn.append(target)
    result = {"figures": drawn, "skipped": skipped, "failed": failed}
    if drawn:
        for target in undrawn:
            if target.is_file():
                target.unlink()
                LOGGER.info("removed the earlier %s", target)
        write_json(out_dir / DATA_FILE, result)
    return result


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Final figures from saved scores.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR, help="folder for the PNG files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the figures; exit nonzero when none could be drawn or one could not be read."""
    args = parse_args(argv)
    setup_logging()
    result = draw_all(args.runs_dir, args.out)
    if not result["figures"]:
        LOGGER.error("no figure could be drawn from %s", args.runs_dir)
    return 0 if result["figures"] and not result["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
