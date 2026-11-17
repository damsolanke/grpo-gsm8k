"""The Kaggle runner's sanity-stage branching: batch 32, the accumulation fallback, and resumes.

Stages are faked, so these tests check only which configs run and what gets recorded.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from utils import REPO_ROOT

SANITY_VERDICT = {
    "early_steps": [1, 10],
    "late_steps": [21, 30],
    "early_mean": 0.3,
    "late_mean": 0.5,
    "gain": 0.2,
    "min_gain": 0.15,
}


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """kaggle/run_phase1.py loaded as a module, with its working folders moved under tmp_path."""
    spec = importlib.util.spec_from_file_location("run_phase1", REPO_ROOT / "kaggle/run_phase1.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve the module through sys.modules while the class is being built
    monkeypatch.setitem(sys.modules, "run_phase1", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setattr(module, "REPO", tmp_path / "grpo-gsm8k")
    monkeypatch.setattr(module, "LOG_DIR", tmp_path / "logs")
    (tmp_path / "grpo-gsm8k").mkdir()
    return module


def fake_stages(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, str]
) -> list[list[str]]:
    """Fake run_stage: each run id ends OK, PASS, FAIL, OOM, or CRASH; returns the commands."""
    commands: list[list[str]] = []

    def run_stage(name: str, command: list[str], env: dict[str, str]) -> tuple[int, float]:
        """Write what train_grpo.py would leave behind for the scripted outcome."""
        commands.append(command)
        run_dir = runner.REPO / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        outcome = outcomes[name]
        if outcome == "OOM":
            timing = {"sessions": [{"status": "out_of_memory"}], "train_hours": 0.01}
            (run_dir / "timing.json").write_text(json.dumps(timing))
            return runner.EXIT_OOM, 60.0
        if outcome == "OK":
            return 0, 60.0
        if outcome in ("PASS", "FAIL"):
            (run_dir / "sanity.json").write_text(json.dumps({"verdict": outcome, **SANITY_VERDICT}))
            return (0 if outcome == "PASS" else runner.EXIT_SANITY_FAIL), 60.0
        return 1, 60.0

    monkeypatch.setattr(runner, "run_stage", run_stage)
    return commands


def config_of(command: list[str]) -> str:
    """The --config argument of a train_grpo.py command."""
    return command[command.index("--config") + 1]


def recorded_path(runner: ModuleType) -> dict[str, str]:
    """The path entry saved in results/phase1_status.json."""
    status_file = runner.REPO / "results" / "phase1_status.json"
    return json.loads(status_file.read_text())["path"]


def test_batch_32_path_when_it_fits(runner: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """A passing batch-32 sanity run keeps grpo-g8 for the 300-step run."""
    commands = fake_stages(runner, monkeypatch, {"grpo-sanity-s1": "PASS"})
    path = runner.choose_path({}, runner.Status())
    assert path is runner.STANDARD
    assert [config_of(c) for c in commands] == ["configs/grpo-sanity.yaml"]
    assert recorded_path(runner)["main_run"] == "grpo-g8-s1"


def test_out_of_memory_switches_to_accumulation(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An out-of-memory exit reruns the sanity config with accumulation and keeps that path."""
    commands = fake_stages(
        runner, monkeypatch, {"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "PASS"}
    )
    status = runner.Status()
    path = runner.choose_path({}, status)
    assert path is runner.ACCUMULATED
    assert [config_of(c) for c in commands] == [
        "configs/grpo-sanity.yaml",
        "configs/grpo-sanity-ga2.yaml",
    ]
    recorded = recorded_path(runner)
    assert recorded["name"] == "batch-16-accumulation-2"
    assert recorded["main_run"] == "grpo-g8-ga2-s1"
    assert "ran out of GPU memory" in recorded["reason"]
    assert [stage["outcome"] for stage in status.data["stages"]] == ["OOM", "PASS"]

    main_commands = fake_stages(runner, monkeypatch, {"grpo-g8-ga2-s1": "OK"})
    runner.run_main({}, status, path)
    assert [config_of(c) for c in main_commands] == ["configs/grpo-g8-ga2.yaml"]


@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ({"grpo-sanity-s1": "FAIL"}, "FAIL"),
        ({"grpo-sanity-s1": "CRASH"}, "crashed"),
        ({"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "OOM"}, "also ran out of GPU memory"),
        ({"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "FAIL"}, "FAIL"),
    ],
)
def test_other_failures_still_stop(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, str], message: str
) -> None:
    """Only an out-of-memory exit at batch 32 leads to the fallback; everything else stops."""
    commands = fake_stages(runner, monkeypatch, outcomes)
    with pytest.raises(runner.StageError, match=message):
        runner.choose_path({}, runner.Status())
    assert len(commands) == len(outcomes)


def test_resumed_session_skips_the_known_out_of_memory_run(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With an earlier out-of-memory record restored, the batch-32 sanity run is not repeated."""
    earlier = runner.REPO / "runs" / "grpo-sanity-s1"
    earlier.mkdir(parents=True)
    (earlier / "timing.json").write_text(json.dumps({"sessions": [{"status": "out_of_memory"}]}))
    commands = fake_stages(runner, monkeypatch, {"grpo-sanity-ga2-s1": "PASS"})
    assert runner.choose_path({}, runner.Status()) is runner.ACCUMULATED
    assert [config_of(c) for c in commands] == ["configs/grpo-sanity-ga2.yaml"]


def test_paths_name_the_committed_configs(runner: ModuleType) -> None:
    """Both paths point at config files that exist, with the run ids the spec convention gives."""
    for path in (runner.STANDARD, runner.ACCUMULATED):
        assert (REPO_ROOT / path.sanity_config).is_file()
        assert (REPO_ROOT / path.main_config).is_file()
    assert runner.ACCUMULATED.sanity_run == "grpo-sanity-ga2-s1"
    assert runner.ACCUMULATED.main_run == "grpo-g8-ga2-s1"
    assert runner.STANDARD.main_run == "grpo-g8-s1"
