"""StepLogger rows, the stops on NaN and collapsed lengths, and the finished-run marker."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from transformers import TrainerControl, TrainerState

from train_grpo import SHORT_COMPLETION_STEPS, StepLogger, TrainingHalted, finished_step

STEPLOG_FIELDS = {
    "step",
    "reward_mean",
    "reward_std",
    "kl",
    "completion_len_mean",
    "trunc_rate",
    "step_time",
    "peak_allocated_gb",
    "peak_reserved_gb",
}


def trl_logs(**overrides: Any) -> dict[str, Any]:
    """One step's log dict with the keys GRPOTrainer reports when beta is 0."""
    logs = {
        "loss": 0.01,
        "grad_norm": 2.5,
        "reward": 0.4,
        "reward_std": 0.49,
        "completions/mean_length": 210.0,
        "completions/clipped_ratio": 0.125,
        "step_time": 40.2,
    }
    logs.update(overrides)
    return logs


def log_step(logger: StepLogger, step: int, logs: dict[str, Any]) -> None:
    """Call on_log the way the Trainer does after an optimizer step."""
    state = TrainerState()
    state.global_step = step
    logger.on_log(None, state, TrainerControl(), logs=logs)  # type: ignore[arg-type]


def test_step_log_rows_follow_the_schema(tmp_path: Path) -> None:
    """Each logged step becomes one StepLog row; kl is null when beta is 0."""
    path = tmp_path / "metrics.jsonl"
    logger = StepLogger(path)
    log_step(logger, 1, trl_logs())
    log_step(logger, 1, {"train_runtime": 12.0})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert set(rows[0]) == STEPLOG_FIELDS
    assert rows[0]["reward_mean"] == 0.4 and rows[0]["kl"] is None
    assert rows[0]["completion_len_mean"] == 210.0 and rows[0]["trunc_rate"] == 0.125


@pytest.mark.parametrize("key", ["loss", "grad_norm", "reward"])
def test_nan_stops_the_run(tmp_path: Path, key: str) -> None:
    """A NaN loss, gradient norm, or reward raises TrainingHalted after the row is written."""
    path = tmp_path / "metrics.jsonl"
    with pytest.raises(TrainingHalted, match=key):
        log_step(StepLogger(path), 7, trl_logs(**{key: math.nan}))
    assert path.is_file()


def test_collapsed_completions_stop_after_twenty_steps(tmp_path: Path) -> None:
    """Mean length under 20 tokens for 20 straight steps stops the run; a longer step resets it."""
    logger = StepLogger(tmp_path / "metrics.jsonl")
    for step in range(1, SHORT_COMPLETION_STEPS):
        log_step(logger, step, trl_logs(**{"completions/mean_length": 5.0}))
    log_step(logger, 20, trl_logs(**{"completions/mean_length": 25.0}))
    for step in range(21, 21 + SHORT_COMPLETION_STEPS - 1):
        log_step(logger, step, trl_logs(**{"completions/mean_length": 5.0}))
    with pytest.raises(TrainingHalted, match="20 straight steps"):
        log_step(logger, 40, trl_logs(**{"completions/mean_length": 5.0}))


def test_finished_step_reads_the_marker(tmp_path: Path) -> None:
    """A run counts as finished once finished.json exists, and reports the step it ended at."""
    assert finished_step(tmp_path) is None
    (tmp_path / "finished.json").write_text(json.dumps({"step": 300, "time": "2026-11-17"}))
    assert finished_step(tmp_path) == 300
