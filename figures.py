"""Final figures from saved scores. No model is loaded and nothing is scored here.

    python figures.py                                   # every figure the saved runs allow
    python figures.py --runs-dir runs --out results/figures

Each figure is drawn from files under runs/<run_id>/ (the eval summaries, the greedy test records,
and metrics.jsonl) and saved as a PNG. A figure whose runs are not there yet is skipped with a log
line, so the command works at any point of Phase 2. figures.json, written beside the images, holds
every number that was drawn.

A method keeps one color in every figure, blue for GRPO, orange for SFT, and green for the untuned
model. The three were checked as a set for red-green and blue-yellow color blindness. Where a
method has several seeds the mark is the seed mean, the line through it reaches one standard
deviation to each side, and the small rings are the single seeds.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import statistics
import textwrap
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator

from evaluate import METHOD_RUNS, UNTUNED_RUN_ID, method_report
from utils import RESULTS_DIR, RUNS_DIR, read_json, read_jsonl, setup_logging, write_json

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
# One-seed variants of the main GRPO setting, each matched with its out-of-memory fallback run.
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
SEED_SUFFIX = re.compile(r"-s(\d+)")
ROLLING_STEPS = 20
TOKEN_LIMIT = 384

WIDTH = 7.2  # figure width in inches
MARGIN = 0.3  # blank edge in inches
ROW = 0.5  # height of one bar row in inches
BAR_POINTS = 13.0  # bar thickness
BAR_RADIUS = 3.0  # rounding of a bar's data end, in points
CHAR = 0.085  # width allowed for one label character, in inches
WRAP = int((WIDTH - 2 * MARGIN) / 0.061)  # subtitle characters per line
SPREAD_NOTE = (
    "Bar is the seed mean. Line is one standard deviation to each side. Rings are single seeds."
)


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


def share_axis(values: Sequence[float], above: float = 0.02) -> tuple[float, float, list[float]]:
    """Limits on 5-point steps that hold `values` (shares) with some room, and the ticks between."""
    low = max(0, math.floor((min(values) - 0.02) * 20 + 1e-9))
    high = min(20, math.ceil((max(values) + above) * 20 - 1e-9))
    step = 1 if high - low <= 6 else 2
    return low / 20, high / 20, [tick / 20 for tick in range(low, high + 1, step)]


def run_dirs(runs_dir: Path, pattern: re.Pattern[str]) -> list[Path]:
    """Run folders whose name fits `pattern`, in name order."""
    if not runs_dir.is_dir():
        return []
    return [
        path
        for path in sorted(runs_dir.iterdir())
        if path.is_dir() and pattern.fullmatch(path.name)
    ]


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
    """(run id, summary) for every run fitting `pattern` that has a `kind` score."""
    return [
        (run.name, summary)
        for run in run_dirs(runs_dir, pattern)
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
    """One logged number per training step; a step logged twice by a resumed run keeps the later."""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return {}
    points = {
        int(row["step"]): float(row[key]) for row in read_jsonl(path) if row.get(key) is not None
    }
    return dict(sorted(points.items()))


def across_seeds(series: Sequence[Mapping[int, float]]) -> dict[int, dict[str, Any]]:
    """Per step, the mean over the seeds that reached it and their spread when two or more did."""
    steps = sorted({step for one in series for step in one})
    return {step: seed_stats([one[step] for one in series if step in one]) for step in steps}


def run_label(method: str, run_id: str) -> str:
    """Row label for one run, such as "GRPO, seed 1"; the untuned model has no seed."""
    match = SEED_SUFFIX.search(run_id)
    return LABELS[method] if match is None else f"{LABELS[method]}, seed {match.group(1)}"


def canvas(
    body: float,
    title: str,
    subtitle: str,
    *,
    note: str = "",
    key: tuple[Sequence[Line2D], Sequence[str]] | None = None,
) -> tuple[Figure, float]:
    """A white figure with `body` inches of plot under its title; also the plot's bottom edge.

    The subtitle wraps to the figure width. `key` is a row of legend samples and their names under
    the subtitle, and `note` is one muted line under the plot.
    """
    lines = textwrap.wrap(subtitle, WRAP)
    head = 0.5 + 0.17 * len(lines) + (0.42 if key else 0.18)
    foot = 0.42 + (0.26 if note else 0.0)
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
            ncol=len(key[0]),
            frameon=False,
            fontsize=9,
            labelcolor=INK_2,
            handlelength=1.8,
            columnspacing=1.6,
            borderaxespad=0.0,
        )
    if note:
        fig.text(x, 0.12 / height, note, fontsize=8.5, color=MUTED, va="bottom")
    return fig, foot


def add_axes(fig: Figure, left: float, bottom: float, width: float, height: float) -> Axes:
    """An axes placed in inches, with no box, no tick marks, and muted tick labels."""
    fig_width, fig_height = fig.get_size_inches()
    ax = fig.add_axes(
        (left / fig_width, bottom / fig_height, width / fig_width, height / fig_height)
    )
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=9)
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
    return MARGIN + 0.12 + CHAR * max(len(label) for label in labels)


def rows_axes(fig: Figure, foot: float, labels: Sequence[str], left: float, width: float) -> Axes:
    """An axes with one labeled row per entry, first row on top, and a vertical hairline grid."""
    ax = add_axes(fig, left, foot, width, ROW * len(labels))
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", colors=INK, labelsize=10, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    return ax


def hbar(ax: Axes, y: float, value: float, color: str) -> None:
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
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", zorder=2))


def reach(stats: Mapping[str, Any]) -> float:
    """The largest x a row's marks get to: its highest seed, or the mean plus one deviation."""
    return max(*stats["values"], stats["mean"] + (stats["std"] or 0.0))


def seed_marks(ax: Axes, y: float, stats: Mapping[str, Any], rings: bool = True) -> None:
    """Draw the seed spread on a row; nothing for a single seed or for seeds that all agree.

    The line reaches one standard deviation to each side of the mean. With `rings`, each seed is
    also drawn as a ring.
    """
    if not stats["std"]:
        return
    low, high = stats["mean"] - stats["std"], stats["mean"] + stats["std"]
    cap = 3.5 * data_per_point(ax)[1]
    ax.plot([low, high], [y, y], color=INK, linewidth=1.2, solid_capstyle="butt", zorder=3)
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
        )


def end_label(ax: Axes, x: float, y: float, main: str, detail: str = "") -> None:
    """A value just right of `x` on a row: `main` in bold ink, `detail` after it in gray."""
    first = ax.annotate(
        main,
        xy=(x, y),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=INK,
        annotation_clip=False,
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
            annotation_clip=False,
        )


def spread_detail(stats: Mapping[str, Any]) -> str:
    """The text after a mean accuracy, such as "± 0.9 over 3 seeds"; empty for a single run."""
    if stats["std"] is None:
        return ""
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
    spread = any(stats[method]["std"] is not None for method in methods)
    fig, foot = canvas(ROW * len(methods), title, subtitle, note=note if spread else "")
    left = label_room(labels)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - 2.05)
    top = max(0.1, math.ceil(max(reach(stats[m]) for m in methods) * 10 - 1e-9) / 10)
    step = 0.1 if top <= 0.6 else 0.2
    percent_axis(ax, [i * step for i in range(int(top / step + 1e-9) + 1)], top)
    for row, method in enumerate(methods):
        hbar(ax, row, stats[method]["mean"], COLORS[method])
        seed_marks(ax, row, stats[method])
        end_label(
            ax, reach(stats[method]), row, pct(stats[method]["mean"]), spread_detail(stats[method])
        )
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
    """Each gap between two methods with its 95 percent paired bootstrap interval."""
    report = method_report(runs_dir)
    gaps = {name: report["gaps"][name] for name in GAP_LABELS if name in report["gaps"]}
    if not gaps:
        raise NotReady("needs test scores for two methods")
    labels = [GAP_LABELS[name] for name in gaps]
    resamples = next(iter(gaps.values()))["resamples"]
    fig, foot = canvas(
        ROW * len(gaps),
        "How far apart the methods are",
        f"Difference in accuracy on the same {report['n_problems']:,} test problems, in percentage "
        f"points. The line is a 95 percent paired bootstrap interval over problems ({resamples:,} "
        "resamples of correctness averaged over seeds).",
        note="An interval that stays clear of zero means the gap is not explained by which "
        "problems were drawn.",
    )
    left = label_room(labels)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - 2.6)
    low = min(0.0, *(100 * gap["low"] for gap in gaps.values()))
    high = max(0.0, *(100 * gap["high"] for gap in gaps.values()))
    pad = 0.08 * (high - low) or 1.0
    ax.set_xlim(low - pad, high + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(lambda value, _: "0" if abs(value) < 1e-9 else f"{value:+g}")
    ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
    for row, gap in enumerate(gaps.values()):
        ends = [100 * gap["low"], 100 * gap["high"]]
        ax.plot(ends, [row, row], color=INK, linewidth=1.5, solid_capstyle="round", zorder=3)
        ax.plot(
            [100 * gap["gap"]],
            [row],
            marker="o",
            markersize=7.5,
            markerfacecolor=INK,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
        )
        end_label(
            ax,
            max(ends[1], 0.0),
            row,
            f"{100 * gap['gap']:+.1f} points",
            f"{ends[0]:+.1f} to {ends[1]:+.1f}",
        )
    return fig, {"n_problems": report["n_problems"], "gaps": gaps}


def key_line(color: str, **style: Any) -> Line2D:
    """A legend sample for a line or a marker."""
    return Line2D([], [], color=color, **style)


def validation_curves(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Validation accuracy during training, one panel per trained method, seeds and their mean."""
    start = validation_series(runs_dir / UNTUNED_RUN_ID).get(0)
    origin = {} if start is None else {0: start}
    lines: dict[str, dict[str, dict[int, float]]] = {}
    for method in ("grpo", "sft"):
        runs = {
            run.name: origin | points
            for run in run_dirs(runs_dir, METHOD_RUNS[method])
            if (points := validation_series(run))
        }
        if runs:
            lines[method] = runs
    if not lines:
        raise NotReady("needs a trained run with a validation score")
    handles: list[Line2D] = []
    names: list[str] = []
    if any(len(runs) > 1 for runs in lines.values()):
        handles += [
            key_line(INK_2, linewidth=1.5, marker="o", markersize=5.5, markeredgecolor=SURFACE),
            key_line(INK_2, linewidth=0.9, alpha=0.55),
        ]
        names += ["seed mean, with one standard deviation", "single seed"]
    if start is not None:
        handles.append(key_line(COLORS["untuned"], linewidth=1.5))
        names.append("untuned model")
    body = 2.6
    fig, foot = canvas(
        body,
        "Validation accuracy during training",
        "Share of the 300 held-out validation problems answered with the right number, scored "
        "after every save. Step 0 is the untuned model. The weights kept for testing are the "
        "ones from each seed's best step.",
        key=(handles, names) if handles else None,
    )
    means = {method: across_seeds(list(runs.values())) for method, runs in lines.items()}
    drawn = [value for runs in lines.values() for run in runs.values() for value in run.values()]
    drawn += [e["mean"] + (e["std"] or 0.0) for mean in means.values() for e in mean.values()]
    low, high, ticks = share_axis(drawn, above=0.035)
    left, gap = MARGIN + 0.42, 0.45
    panel = (WIDTH - left - MARGIN - gap * (len(lines) - 1)) / len(lines)
    data: dict[str, Any] = {"untuned": start, "methods": {}}
    for column, (method, runs) in enumerate(lines.items()):
        mean, color = means[method], COLORS[method]
        steps = list(mean)
        ax = add_axes(fig, left + column * (panel + gap), foot + 0.22, panel, body - 0.5)
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.set_ylim(low, high)
        ax.set_yticks(ticks, [f"{100 * tick:.0f}%" for tick in ticks] if column == 0 else [])
        ax.set_xlim(-0.04 * steps[-1], 1.04 * steps[-1])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10], integer=True))
        ax.set_xlabel("Training step", fontsize=9, color=MUTED, labelpad=4)
        ax.axhline(low, color=AXIS, linewidth=1.0, zorder=1)
        if start is not None:
            ax.axhline(start, color=COLORS["untuned"], linewidth=1.5, zorder=2)
        if len(runs) > 1:
            for run in runs.values():
                ax.plot(list(run), list(run.values()), color=color, lw=0.9, alpha=0.55, zorder=3)
            spread = [(step, entry) for step, entry in mean.items() if entry["std"] is not None]
            ax.errorbar(
                [step for step, _ in spread],
                [entry["mean"] for _, entry in spread],
                yerr=[entry["std"] for _, entry in spread],
                fmt="none",
                ecolor=color,
                elinewidth=1.2,
                capsize=2.5,
                zorder=4,
            )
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
        )
        peak = max(steps, key=lambda step: mean[step]["mean"])
        ax.annotate(
            f"{pct(mean[peak]['mean'])} at step {peak:,}",
            xy=(peak, mean[peak]["mean"] + (mean[peak]["std"] or 0.0)),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=INK,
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
            "mean": {str(step): entry["mean"] for step, entry in mean.items()},
            "std": {str(step): entry["std"] for step, entry in mean.items()},
            "peak_step": peak,
        }
    return fig, data


def smoothed(runs: Sequence[Path], key: str) -> dict[str, dict[int, float]]:
    """Each run's logged `key` as a mean over the last ROLLING_STEPS steps, by step."""
    out: dict[str, dict[int, float]] = {}
    for run in runs:
        points = step_series(run, key)
        rolled = rolling_mean(list(points.values()), ROLLING_STEPS)
        if rolled:
            out[run.name] = dict(zip(list(points)[ROLLING_STEPS - 1 :], rolled, strict=True))
    return out


def training_curves(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """GRPO training reward and completion length by step, smoothed, seeds and their mean."""
    runs = run_dirs(runs_dir, METHOD_RUNS["grpo"])
    panels = (
        ("tokens", "Tokens per sampled answer", smoothed(runs, "completion_len_mean")),
        ("reward", "Sampled answers that were right", smoothed(runs, "reward_mean")),
    )
    if not all(series for _, _, series in panels):
        raise NotReady(f"needs a GRPO run with {ROLLING_STEPS} logged steps")
    color = COLORS["grpo"]
    height = 1.75
    fig, foot = canvas(
        2 * height + 0.35,
        "GRPO training, step by step",
        f"Each point is the mean of the last {ROLLING_STEPS} steps. The reward is 1 for a sampled "
        "answer that ends in the right number and 0 otherwise, so the top panel is the share of "
        "sampled answers that were right.",
        key=(
            (
                [key_line(color, linewidth=1.5), key_line(color, linewidth=0.9, alpha=0.5)],
                ["seed mean", "single seed"],
            )
            if len(panels[0][2]) > 1
            else None
        ),
    )
    left = MARGIN + 0.5
    data: dict[str, Any] = {"window": ROLLING_STEPS, "runs": sorted(panels[0][2])}
    for row, (name, heading, series) in enumerate(panels):
        ax = add_axes(
            fig, left, foot + row * (height + 0.35), WIDTH - left - MARGIN - 0.35, height - 0.25
        )
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        mean = {step: entry["mean"] for step, entry in across_seeds(list(series.values())).items()}
        last = max(mean)
        ax.set_xlim(0, last)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], integer=True))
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
                color=MUTED,
            )
            ax.set_xlabel("Training step", fontsize=9, color=MUTED, labelpad=4)
        ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
        if len(series) > 1:
            for run in series.values():
                ax.plot(list(run), list(run.values()), color=color, lw=0.9, alpha=0.5, zorder=3)
        ax.plot(list(mean), list(mean.values()), color=color, linewidth=1.5, zorder=4)
        ax.plot(
            [last],
            [mean[last]],
            marker="o",
            markersize=6.5,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=5,
            clip_on=False,
        )
        ax.annotate(
            pct(mean[last], 0) if name == "reward" else f"{mean[last]:.0f}",
            xy=(last, mean[last]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            annotation_clip=False,
        )
        ax.set_title(heading, loc="left", fontsize=10, fontweight="bold", color=INK, pad=6)
        data[name] = {"last_step": last, "mean_at_last_step": mean[last]}
    return fig, data


def ablations(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Each one-seed ablation beside the main GRPO setting: accuracy, strict format, and length."""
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
        "reward for the right number only). Each change was trained once, with seed 1, and "
        "scored on the 1,219 test problems.",
        note=(
            f"The main setting is the mean of {seeds} seeds, and its line is one standard "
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
        if key == "mean_len":
            ax.set_xlim(0, TOKEN_LIMIT * 1.45)
            ax.set_xticks([0, 100, 200, 300])
            ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
        else:
            full = max(reach(rows[label][key]) for label in labels) > 0.5
            percent_axis(ax, [0, 0.5, 1.0] if full else [0, 0.25, 0.5], 1.55 if full else 0.8)
        for row, label in enumerate(labels):
            stats = rows[label][key]
            hbar(ax, row, stats["mean"], COLORS["grpo"])
            seed_marks(ax, row, stats, rings=False)
            label = f"{stats['mean']:.0f}" if key == "mean_len" else pct(stats["mean"])
            end_label(ax, stats["mean"] + (stats["std"] or 0.0), row, label)
        ax.set_title(heading, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=6)
    return fig, {"n_problems": 1219, "rows": rows}


def majority_vote(runs_dir: Path) -> tuple[Figure, dict[str, Any]]:
    """Greedy accuracy against the majority vote of 8 samples, for each model that has both."""
    rows: dict[str, dict[str, Any]] = {}
    for method, pattern in METHOD_RUNS.items():
        for run in run_dirs(runs_dir, pattern):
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
    dot = {"linestyle": "none", "marker": "o"}
    fig, foot = canvas(
        ROW * len(labels),
        "What a vote of 8 samples adds",
        "Accuracy on the 1,219 test problems. The vote takes the most common answer among 8 "
        "samples drawn at temperature 1.0, and the gray dot is how often one such sample is right.",
        key=(
            [
                key_line(INK, **dot, markersize=7, markerfacecolor=SURFACE, markeredgewidth=1.5),
                key_line(INK, **dot, markersize=7.5, markeredgecolor=SURFACE),
                key_line(MUTED, **dot, markersize=4.5),
            ],
            ["greedy answer", "vote of 8 samples", "one sample"],
        ),
    )
    left = label_room(labels)
    ax = rows_axes(fig, foot, labels, left, WIDTH - left - 2.45)
    low, high, ticks = share_axis(
        [row[key] for row in rows.values() for key in ("greedy", "vote", "sample")]
    )
    ax.set_xlim(low, high)
    ax.set_xticks(ticks, [f"{100 * tick:.0f}%" for tick in ticks])
    for position, row in enumerate(rows.values()):
        color = COLORS[row["method"]]
        ax.plot([row["greedy"], row["vote"]], [position] * 2, color=color, linewidth=1.5, zorder=2)
        ax.plot([row["sample"]], [position], **dot, markersize=4.5, color=MUTED, zorder=3)
        ax.plot(
            [row["greedy"]],
            [position],
            **dot,
            markersize=7,
            markerfacecolor=SURFACE,
            markeredgecolor=color,
            markeredgewidth=1.5,
            zorder=4,
        )
        ax.plot(
            [row["vote"]],
            [position],
            **dot,
            markersize=7.5,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=5,
        )
        end_label(
            ax,
            max(row["greedy"], row["vote"], row["sample"]),
            position,
            f"{100 * (row['vote'] - row['greedy']):+.1f} points",
            f"from {pct(row['greedy'])} to {pct(row['vote'])}",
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
    """Draw every figure the saved runs allow; returns the numbers drawn and what was skipped."""
    drawn: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    with matplotlib.rc_context(FONT):
        for name, build in FIGURES:
            try:
                fig, data = build(runs_dir)
            except NotReady as exc:
                skipped[name] = str(exc)
                LOGGER.info("skipped %s: %s", name, exc)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_dir / f"{name}.png", dpi=DPI, facecolor=SURFACE)
            drawn[name] = data
            LOGGER.info("wrote %s", out_dir / f"{name}.png")
    result = {"figures": drawn, "skipped": skipped}
    if drawn:
        write_json(out_dir / DATA_FILE, result)
    return result


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Final figures from saved scores.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR, help="folder for the PNG files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the figures and exit nonzero when no figure could be drawn."""
    args = parse_args(argv)
    setup_logging()
    result = draw_all(args.runs_dir, args.out)
    if not result["figures"]:
        LOGGER.error("no figure could be drawn from %s", args.runs_dir)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
