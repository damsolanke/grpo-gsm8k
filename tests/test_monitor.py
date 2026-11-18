"""The reward-hacking watches: short completions, and reward rising while validation falls."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from transformers import TrainerControl, TrainerState

from data import build_prompt
from evaluate import score_record, summarize
from train_grpo import (
    DIVERGING_EXAMPLES,
    SHORT_SAVE_EVERY,
    DivergenceWatch,
    ShortCompletionWatch,
    record_event,
)
from utils import read_jsonl, write_json, write_jsonl


def fake_trainer(n: int = 4) -> SimpleNamespace:
    """A stand-in with the buffer GRPOTrainer keeps of its latest generation batch."""
    return SimpleNamespace(
        _logs={
            "prompt": deque(build_prompt(f"Question {i}?") for i in range(n)),
            "completion": deque([{"role": "assistant", "content": f"#### {i}"}] for i in range(n)),
            "rewards": {"correctness_reward": deque(float(i % 2) for i in range(n))},
            "advantages": deque(0.5 - i for i in range(n)),
        }
    )


def log_step(watch: ShortCompletionWatch, step: int, length: float | None) -> None:
    """Call on_log the way the Trainer does after an optimizer step."""
    state = TrainerState()
    state.global_step = step
    logs: dict[str, Any] = {"reward": 0.25, "completions/mean_length": length}
    watch.on_log(None, state, TrainerControl(), logs=logs)  # type: ignore[arg-type]


def test_short_step_saves_the_completions_it_trained_on(tmp_path: Path) -> None:
    """A step under 20 tokens writes its samples with question, reward, and advantage."""
    watch = ShortCompletionWatch(tmp_path)
    watch.attach(fake_trainer())
    log_step(watch, 7, 5.0)
    rows = read_jsonl(tmp_path / "monitor" / "short_step7.jsonl")
    assert len(rows) == 4
    assert rows[1] == {
        "step": 7,
        "question": "Question 1?",
        "completion": "#### 1",
        "rewards": {"correctness_reward": 1.0},
        "advantage": -0.5,
    }
    events = read_jsonl(tmp_path / "monitor" / "events.jsonl")
    assert events == [
        {
            "step": 7,
            "signal": "short",
            "mean_length": 5.0,
            "reward_mean": 0.25,
            "streak": 1,
            "samples": 4,
            "file": "short_step7.jsonl",
        }
    ]


def test_short_streak_is_saved_at_its_start_and_every_tenth_step(tmp_path: Path) -> None:
    """A long collapse leaves a few files, and a normal step starts the count again."""
    watch = ShortCompletionWatch(tmp_path)
    watch.attach(fake_trainer())
    log_step(watch, 1, 150.0)
    for step in range(2, 2 + 2 * SHORT_SAVE_EVERY):
        log_step(watch, step, 5.0)
    log_step(watch, 30, 150.0)
    log_step(watch, 31, 19.9)
    saved = sorted(path.name for path in (tmp_path / "monitor").glob("short_step*.jsonl"))
    assert saved == [
        "short_step11.jsonl",
        "short_step2.jsonl",
        "short_step21.jsonl",
        "short_step31.jsonl",
    ]
    streaks = [event["streak"] for event in read_jsonl(tmp_path / "monitor" / "events.jsonl")]
    assert streaks == [1, 10, 20, 1]


def test_short_watch_ignores_normal_steps_and_missing_buffers(tmp_path: Path) -> None:
    """Nothing is written for normal lengths, other logs, or a trainer without samples."""
    watch = ShortCompletionWatch(tmp_path)
    watch.attach(fake_trainer())
    log_step(watch, 1, 20.0)
    log_step(watch, 2, None)
    watch.on_log(None, TrainerState(), TrainerControl(), logs={"train_runtime": 9.0})  # type: ignore[arg-type]
    assert not (tmp_path / "monitor").exists()
    bare = ShortCompletionWatch(tmp_path)
    log_step(bare, 3, 4.0)
    bare.attach(SimpleNamespace(_logs={"prompt": deque(), "completion": deque()}))
    log_step(bare, 4, 4.0)
    assert not (tmp_path / "monitor").exists()


def write_validation(run_dir: Path, step: int, solved: set[int], n: int = 40) -> None:
    """Validation records for `n` problems, correct on the indices in `solved`."""
    records = [
        score_record(
            {"id": f"train-{i:05d}", "prompt": [], "target": "7"},
            f"step {step} answer\n#### {7 if i in solved else 0}",
            12,
            False,
        )
        for i in range(n)
    ]
    write_jsonl(run_dir / "eval" / f"validation_step{step}.jsonl", records)
    write_json(
        run_dir / "eval" / f"validation_step{step}.json", {"step": step, **summarize(records)}
    )


def write_rewards(run_dir: Path, windows: list[tuple[int, int, float]]) -> None:
    """A metrics.jsonl with a constant reward over each (first, last, reward) window of steps."""
    rows = [
        {"step": step, "reward_mean": reward}
        for first, last, reward in windows
        for step in range(first, last + 1)
    ]
    write_jsonl(run_dir / "metrics.jsonl", rows)


def test_divergence_saves_the_answers_that_were_lost(tmp_path: Path) -> None:
    """Reward up and validation down between two saves is recorded with real completions."""
    write_rewards(tmp_path, [(1, 50, 0.4), (51, 100, 0.6)])
    write_validation(tmp_path, 50, set(range(30)))  # 30 of 40 right
    write_validation(tmp_path, 100, set(range(25, 31)))  # 6 right; 25 lost, 1 gained
    event = DivergenceWatch(tmp_path).check(100)
    assert event == {
        "step": 100,
        "signal": "diverging",
        "compared_with_step": 50,
        "reward_before": 0.4,
        "reward_now": 0.6,
        "acc_before": 0.75,
        "acc_now": 0.15,
        "lost": 25,
        "gained": 1,
        "samples": DIVERGING_EXAMPLES,
        "file": "diverging_step100.jsonl",
    }
    rows = read_jsonl(tmp_path / "monitor" / "diverging_step100.jsonl")
    assert len(rows) == DIVERGING_EXAMPLES == 20
    assert rows[0]["id"] == "train-00000" and rows[0]["gold"] == 7.0
    assert rows[0]["before"] == {
        "step": 50,
        "pred_flexible": 7.0,
        "completion": "step 50 answer\n#### 7",
    }
    assert rows[0]["now"]["completion"] == "step 100 answer\n#### 0"
    assert rows[0]["now"]["pred_flexible"] == 0.0 and rows[0]["now"]["n_tokens"] == 12
    assert read_jsonl(tmp_path / "monitor" / "events.jsonl") == [event]


def test_divergence_needs_both_signals(tmp_path: Path) -> None:
    """Reward and accuracy moving together, in either direction, is not an event."""
    write_validation(tmp_path, 50, set(range(30)))
    write_validation(tmp_path, 100, set(range(20)))
    write_validation(tmp_path, 150, set(range(35)))
    write_rewards(tmp_path, [(1, 50, 0.6), (51, 100, 0.4), (101, 150, 0.7)])
    watch = DivergenceWatch(tmp_path)
    assert watch.check(50) is None  # no earlier validation
    assert watch.check(100) is None  # both fell
    assert watch.check(150) is None  # both rose
    assert watch.check(200) is None  # not validated yet
    assert not (tmp_path / "monitor").exists()


def test_divergence_compares_with_the_previous_save_only(tmp_path: Path) -> None:
    """Other validation files in eval/ are ignored, and a rerun step is listed once."""
    write_rewards(tmp_path, [(1, 50, 0.3), (51, 100, 0.5), (101, 150, 0.7)])
    write_validation(tmp_path, 50, set(range(10)))
    write_validation(tmp_path, 100, set(range(30)))
    write_validation(tmp_path, 150, set(range(28)))
    write_json(tmp_path / "eval" / "validation_step150_n16.json", {"step": 150, "acc_flex": 0.0})
    watch = DivergenceWatch(tmp_path)
    state = TrainerState()
    state.global_step = 150
    watch.on_save(None, state, TrainerControl())  # type: ignore[arg-type]
    watch.on_save(None, state, TrainerControl())  # type: ignore[arg-type]
    events = read_jsonl(tmp_path / "monitor" / "events.jsonl")
    assert len(events) == 1
    assert events[0]["compared_with_step"] == 100
    assert (events[0]["reward_before"], events[0]["reward_now"]) == (0.5, 0.7)
    assert (events[0]["lost"], events[0]["gained"], events[0]["samples"]) == (2, 0, 2)


def test_record_event_replaces_the_same_step_and_signal(tmp_path: Path) -> None:
    """Events are keyed by step and signal, so both signals can share a step."""
    record_event(tmp_path, {"step": 5, "signal": "short", "streak": 1})
    record_event(tmp_path, {"step": 5, "signal": "diverging", "lost": 3})
    record_event(tmp_path, {"step": 5, "signal": "short", "streak": 2})
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"step": 5, "signal": "diverging", "lost": 3},
        {"step": 5, "signal": "short", "streak": 2},
    ]
