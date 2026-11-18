"""The Kaggle runner's branching between batch 32 and the gradient-accumulation fallback.

Stages are faked, so these tests check only which configs run, what is kept, and what is recorded.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

from utils import REPO_ROOT, load_yaml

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


def write_step_logs(run_dir: Path, peaks: list[float | None], step_time: float = 40.0) -> None:
    """metrics.jsonl rows like train_grpo.py writes, one per peak value."""
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"step": i + 1, "reward_mean": 0.4, "step_time": step_time, "peak_reserved_gb": peak}
        for i, peak in enumerate(peaks)
    ]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def leave_partial_run(run_dir: Path) -> None:
    """What an out-of-memory 300-step run leaves: logs plus a checkpoint and best/ weights."""
    write_step_logs(run_dir, [12.9] * 60)
    (run_dir / "train.log").write_text("step 60: out of memory\n")
    timing = {"sessions": [{"status": "out_of_memory"}], "train_hours": 0.7}
    (run_dir / "timing.json").write_text(json.dumps(timing))
    (run_dir / "checkpoints" / "checkpoint-50").mkdir(parents=True)
    (run_dir / "checkpoints" / "checkpoint-50" / "optimizer.pt").write_bytes(b"0")
    (run_dir / "best").mkdir()
    (run_dir / "best" / "model.safetensors").write_bytes(b"0")


def fake_stages(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, str]
) -> list[list[str]]:
    """Fake run_stage: each run id ends OK, PASS, FAIL, OOM, or CRASH; returns the commands."""
    commands: list[list[str]] = []

    def run_stage(
        name: str, command: list[str], env: dict[str, str], timeout: float | None = None
    ) -> tuple[int, float]:
        """Write what train_grpo.py would leave behind for the scripted outcome."""
        commands.append(command)
        run_dir = runner.REPO / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        outcome = outcomes[name]
        if outcome == "OK":
            return 0, 60.0
        if outcome == "OOM":
            if "sanity" in name:
                timing = {"sessions": [{"status": "out_of_memory"}], "train_hours": 0.01}
                (run_dir / "timing.json").write_text(json.dumps(timing))
            else:
                leave_partial_run(run_dir)
            return runner.EXIT_OOM, 60.0
        if outcome in ("PASS", "FAIL"):
            (run_dir / "sanity.json").write_text(json.dumps({"verdict": outcome, **SANITY_VERDICT}))
            return (0 if outcome == "PASS" else runner.EXIT_SANITY_FAIL), 60.0
        return 1, 60.0

    monkeypatch.setattr(runner, "run_stage", run_stage)
    return commands


def config_of(command: list[str]) -> str:
    """The --config argument of a train_grpo.py command."""
    return command[command.index("--config") + 1]


def recorded_path(runner: ModuleType) -> dict[str, object]:
    """The path entry saved in results/phase1_status.json."""
    status_file = runner.REPO / "results" / "phase1_status.json"
    return json.loads(status_file.read_text())["path"]


def test_batch_32_sanity_path_when_it_fits(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passing batch-32 sanity run is recorded as the batch-32 path."""
    commands = fake_stages(runner, monkeypatch, {"grpo-sanity-s1": "PASS"})
    assert runner.choose_path({}, runner.Status()) is runner.STANDARD
    assert [config_of(c) for c in commands] == ["configs/grpo-sanity.yaml"]
    assert recorded_path(runner)["sanity_run"] == "grpo-sanity-s1"


def test_sanity_out_of_memory_switches_to_accumulation(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An out-of-memory sanity exit reruns it with accumulation, and the 300-step run follows."""
    commands = fake_stages(
        runner,
        monkeypatch,
        {"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "PASS", "grpo-g8-ga2-s1": "OK"},
    )
    status = runner.Status()
    sanity_path = runner.choose_path({}, status)
    assert sanity_path is runner.ACCUMULATED
    main_path = runner.choose_main_path(status, sanity_path)
    assert main_path is runner.ACCUMULATED
    runner.run_main({}, status, main_path)
    assert [config_of(c) for c in commands] == [
        "configs/grpo-sanity.yaml",
        "configs/grpo-sanity-ga2.yaml",
        "configs/grpo-g8-ga2.yaml",
    ]
    recorded = recorded_path(runner)
    assert recorded["sanity_path"] == "batch-16-accumulation-2"
    assert "ran out of GPU memory" in str(recorded["sanity_reason"])
    assert recorded["main_run"] == "grpo-g8-ga2-s1"
    assert [stage["outcome"] for stage in status.data["stages"]] == ["OOM", "PASS", "ok"]


@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ({"grpo-sanity-s1": "FAIL"}, "FAIL"),
        ({"grpo-sanity-s1": "CRASH"}, "crashed"),
        ({"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "OOM"}, "also ran out of GPU memory"),
        ({"grpo-sanity-s1": "OOM", "grpo-sanity-ga2-s1": "FAIL"}, "FAIL"),
    ],
)
def test_other_sanity_failures_still_stop(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, str], message: str
) -> None:
    """Only an out-of-memory exit at batch 32 leads to the fallback; everything else stops."""
    commands = fake_stages(runner, monkeypatch, outcomes)
    with pytest.raises(runner.StageError, match=message):
        runner.choose_path({}, runner.Status())
    assert len(commands) == len(outcomes)


def test_resumed_session_skips_the_known_out_of_memory_sanity(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With an earlier out-of-memory record restored, the batch-32 sanity run is not repeated."""
    earlier = runner.REPO / "runs" / "grpo-sanity-s1"
    earlier.mkdir(parents=True)
    (earlier / "timing.json").write_text(json.dumps({"sessions": [{"status": "out_of_memory"}]}))
    commands = fake_stages(runner, monkeypatch, {"grpo-sanity-ga2-s1": "PASS"})
    assert runner.choose_path({}, runner.Status()) is runner.ACCUMULATED
    assert [config_of(c) for c in commands] == ["configs/grpo-sanity-ga2.yaml"]


@pytest.mark.parametrize(
    ("peaks", "expected", "phrase"),
    [
        ([11.2, 12.9], "STANDARD", "12.90 GB, within"),
        ([13.0, 13.5], "STANDARD", "13.50 GB, within"),
        ([12.0, 13.51], "ACCUMULATED", "13.51 GB, above"),
        ([None, None], "STANDARD", "no GPU memory peak"),
    ],
)
def test_sanity_peak_picks_the_main_config(
    runner: ModuleType, peaks: list[float | None], expected: str, phrase: str
) -> None:
    """Above 13.5 GB reserved by the batch-32 sanity run, the 300-step run uses accumulation."""
    write_step_logs(runner.REPO / "runs" / "grpo-sanity-s1", peaks)
    status = runner.Status()
    status.data["path"] = {"sanity_run": "grpo-sanity-s1"}
    path = runner.choose_main_path(status, runner.STANDARD)
    assert path is getattr(runner, expected)
    recorded = recorded_path(runner)
    assert recorded["main_run"] == path.main_run
    assert phrase in str(recorded["main_reason"])


def test_main_out_of_memory_restarts_with_accumulation_from_step_zero(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An out-of-memory grpo-g8 run keeps only its logs under runs/failed and grpo-g8-ga2 starts."""
    commands = fake_stages(runner, monkeypatch, {"grpo-g8-s1": "OOM", "grpo-g8-ga2-s1": "OK"})
    status = runner.Status()
    status.data["path"] = {"main_run": "grpo-g8-s1"}
    runner.run_main({}, status, runner.STANDARD)
    assert [config_of(c) for c in commands] == ["configs/grpo-g8.yaml", "configs/grpo-g8-ga2.yaml"]
    runs = runner.REPO / "runs"
    assert not (runs / "grpo-g8-s1").exists()
    kept = runs / "failed" / "grpo-g8-s1"
    assert {p.name for p in kept.iterdir()} == {"metrics.jsonl", "train.log", "timing.json"}
    recorded = recorded_path(runner)
    assert recorded["main_run"] == "grpo-g8-ga2-s1"
    assert recorded["restarted_from"] == "grpo-g8-s1"
    assert recorded["failed_logs"] == "runs/failed/grpo-g8-s1"
    assert 3.0 < float(recorded["restart_estimate_hours"]) < 5.0
    assert [stage["outcome"] for stage in status.data["stages"]] == ["OOM", "ok"]


def test_restart_waits_when_the_session_budget_is_short(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restart that would end past the 11.5-hour budget is recorded as not started."""
    commands = fake_stages(runner, monkeypatch, {"grpo-g8-s1": "OOM"})
    status = runner.Status()
    status.started = time.monotonic() - 9 * 3600
    status.data["path"] = {"main_run": "grpo-g8-s1"}
    runner.run_main({}, status, runner.STANDARD)
    assert [config_of(c) for c in commands] == ["configs/grpo-g8.yaml"]
    assert (runner.REPO / "runs" / "failed" / "grpo-g8-s1" / "train.log").is_file()
    last = status.data["stages"][-1]
    assert last["name"] == "grpo-g8-ga2-s1"
    assert last["outcome"].startswith("failed (not started")


def test_resumed_session_keeps_the_accumulated_main_run(runner: ModuleType) -> None:
    """After a restart in an earlier session, a new session goes straight to grpo-g8-ga2."""
    (runner.REPO / "runs" / "failed" / "grpo-g8-s1").mkdir(parents=True)
    write_step_logs(runner.REPO / "runs" / "grpo-sanity-s1", [11.0])
    status = runner.Status()
    status.data["path"] = {}
    assert runner.choose_main_path(status, runner.STANDARD) is runner.ACCUMULATED
    assert "earlier session" in str(recorded_path(runner)["main_reason"])


def test_other_main_failures_are_not_restarted(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash of grpo-g8, or running out of memory with accumulation, is recorded as is."""
    commands = fake_stages(runner, monkeypatch, {"grpo-g8-s1": "CRASH", "grpo-g8-ga2-s1": "OOM"})
    status = runner.Status()
    status.data["path"] = {}
    runner.run_main({}, status, runner.STANDARD)
    runner.run_main({}, status, runner.ACCUMULATED)
    assert [config_of(c) for c in commands] == ["configs/grpo-g8.yaml", "configs/grpo-g8-ga2.yaml"]
    assert (runner.REPO / "runs" / "grpo-g8-s1").is_dir()
    outcomes = [stage["outcome"] for stage in status.data["stages"]]
    assert outcomes == ["failed (exit code 1)", "failed (out of GPU memory)"]


def test_paths_and_constants_match_the_committed_configs(runner: ModuleType) -> None:
    """Both paths name existing configs; the restart estimate uses their step and save counts."""
    for path in (runner.STANDARD, runner.ACCUMULATED):
        assert (REPO_ROOT / path.sanity_config).is_file()
        trainer = load_yaml(REPO_ROOT / path.main_config)["trainer"]
        assert trainer["max_steps"] == runner.MAIN_STEPS
        assert trainer["max_steps"] // trainer["save_steps"] == runner.MAIN_SAVES
    assert runner.ACCUMULATED.sanity_run == "grpo-sanity-ga2-s1"
    assert runner.ACCUMULATED.main_run == "grpo-g8-ga2-s1"
    assert runner.STANDARD.main_run == "grpo-g8-s1"


def test_a_stage_past_its_time_limit_is_stopped(
    runner: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command that would run for a minute is ended after its one-second limit."""
    runner.REPO.mkdir(parents=True, exist_ok=True)
    # Short waits, so the test is quick even where the interrupt signal is ignored.
    monkeypatch.setattr(runner, "STOP_STEPS", ((signal.SIGINT, 3), (signal.SIGTERM, 5)))
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    code, seconds = runner.run_stage("sleeper", sleeper, dict(os.environ), timeout=1.0)
    assert code != 0 and seconds < 30
    code, seconds = runner.run_stage("quick", [sys.executable, "-c", "print(1)"], dict(os.environ))
    assert code == 0
    assert "1" in (runner.LOG_DIR / "quick.log").read_text()
