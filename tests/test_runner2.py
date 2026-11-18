"""The Phase 2 Kaggle runner: what it restores, which jobs it starts, and what it leaves behind.

Stages are faked, so these tests check only the order of commands, the skips, and the records.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from utils import REPO_ROOT

GRPO_HOURS = 3.3879


def load(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load a runner script as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve the module through sys.modules while the class is being built
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def phase2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """kaggle/phase2/run_phase2.py with its folders moved under tmp_path."""
    module = load("run_phase2", REPO_ROOT / "kaggle/phase2/run_phase2.py", monkeypatch)
    monkeypatch.setattr(module, "WORK", tmp_path / "working")
    monkeypatch.setattr(module, "INPUT", tmp_path / "input")
    monkeypatch.setattr(module, "REPO", tmp_path / "working" / "grpo-gsm8k")
    monkeypatch.setattr(module, "free_gb", lambda path: 100.0)
    (tmp_path / "working" / "grpo-gsm8k").mkdir(parents=True)
    (tmp_path / "input").mkdir()
    return module


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """kaggle/run_phase1.py, the helper module, pointed at the same folders."""
    module = load("run_phase1", REPO_ROOT / "kaggle/run_phase1.py", monkeypatch)
    monkeypatch.setattr(module, "WORK", tmp_path / "working")
    monkeypatch.setattr(module, "INPUT", tmp_path / "input")
    monkeypatch.setattr(module, "REPO", tmp_path / "working" / "grpo-gsm8k")
    monkeypatch.setattr(module, "LOG_DIR", tmp_path / "working" / "logs")
    return module


def write(path: Path, content: Any = "x") -> None:
    """Write a small file, JSON-encoding anything that is not a string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


def leave_finished_run(run_dir: Path, step: int = 150, *, checkpoint: bool = True) -> None:
    """What a finished training run leaves: logs, timing, best/ weights, and a checkpoint."""
    write(run_dir / "finished.json", {"step": 300})
    write(run_dir / "config.yaml", "method: grpo\n")
    write(run_dir / "timing.json", {"train_hours": GRPO_HOURS, "sessions": []})
    write(run_dir / "metrics.jsonl", json.dumps({"step": 1, "peak_reserved_gb": 11.2}) + "\n")
    write(run_dir / "best" / "model.safetensors")
    write(run_dir / "best" / "score.json", {"step": step, "acc_flex": 0.62})
    if checkpoint:
        write(run_dir / "checkpoints" / "checkpoint-300" / "optimizer.pt")


def phase1_output(input_dir: Path) -> Path:
    """The attached Phase 1 kernel output: GRPO seed 1 finished, the untuned model scored."""
    runs = input_dir / "grpo-gsm8k-phase1" / "grpo-gsm8k" / "runs"
    leave_finished_run(runs / "grpo-g8-s1")
    write(runs / "grpo-g8-s1" / "eval" / "validation_step150.json", {"acc_flex": 0.62})
    write(runs / "untuned" / "eval" / "test_step0.json", {"subsets": {}})
    write(runs / "untuned" / "eval" / "validation_step0.json", {"seconds": 234.0})
    write(runs.parent / "results" / "summary.csv", "run_id\nuntuned\n")
    return runs


def fake_stages(
    phase2: ModuleType,
    base: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[str, str] | None = None,
) -> list[list[str]]:
    """Fake run_stage: write what each script would leave and return the commands that ran."""
    outcomes = outcomes or {}
    commands: list[list[str]] = []

    def run_stage(name: str, command: list[str], env: dict[str, str]) -> tuple[int, float]:
        """Act out one stage by its name: a training run id or a scoring pass."""
        commands.append(command[1:])
        runs = phase2.REPO / "runs"
        outcome = outcomes.get(name, "OK")
        if name in ("pytest", "report"):
            return 0, 30.0
        for what in ("test", "probe", "maj8"):
            if name.startswith(f"{what}-"):
                run_id = name[len(what) + 1 :]
                stem = {"test": "test_step150", "probe": "probe_step150", "maj8": "test_step150"}
                suffix = "_maj8" if what == "maj8" else ""
                body = {"acc_flex": 0.5, "subsets": {"primary_1219": {"acc_flex": 0.6}}}
                if outcome == "OK":
                    write(runs / run_id / "eval" / f"{stem[what]}{suffix}.json", body)
                return (0 if outcome == "OK" else 1), 600.0
        run_dir = runs / name
        if outcome == "OOM":
            write(run_dir / "timing.json", {"sessions": [{"status": "out_of_memory"}]})
            write(run_dir / "train.log", "out of memory\n")
            write(run_dir / "checkpoints" / "checkpoint-50" / "optimizer.pt")
            return phase2.EXIT_OOM, 600.0
        if outcome == "CRASH":
            return 1, 60.0
        if "timing" in name:
            # The timing run saves nothing but its step log.
            write(run_dir / "finished.json", {"step": 20})
            write(run_dir / "metrics.jsonl", json.dumps({"step": 1, "step_time": 9.0}) + "\n")
            return 0, 120.0
        leave_finished_run(run_dir)
        return 0, 12600.0

    monkeypatch.setattr(base, "run_stage", run_stage)
    return commands


def runner_for(phase2: ModuleType, base: ModuleType) -> Any:
    """A Runner over whatever restore_outputs finds in the fake input folder."""
    runner = phase2.Runner(base, {}, phase2.Status())
    runner.weights = phase2.restore_outputs()
    return runner


def outcomes_of(runner: Any) -> dict[str, str]:
    """Job name to outcome for the current session."""
    return {job["name"]: job["outcome"] for job in runner.status.session["jobs"]}


def test_helpers_load_from_the_tarball_or_the_unpacked_dataset(
    phase2: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_phase1.py is found in either form the code dataset can take, ahead of older copies."""
    source = REPO_ROOT / "kaggle" / "run_phase1.py"
    old = tmp_path / "input" / "grpo-gsm8k-phase1" / "grpo-gsm8k" / "kaggle" / "run_phase1.py"
    write(old, "raise RuntimeError('the copy inside an old output must not be the one loaded')\n")
    dataset = tmp_path / "input" / "grpo-gsm8k-code"
    dataset.mkdir(parents=True)
    with tarfile.open(dataset / "grpo-gsm8k-code.tar.gz", "w:gz") as archive:
        archive.add(source, arcname="grpo-gsm8k/kaggle/run_phase1.py")
    monkeypatch.delitem(sys.modules, "run_phase1", raising=False)
    helpers = phase2.load_phase1_helpers()
    assert callable(helpers.install_pins) and callable(helpers.run_stage)
    (dataset / "grpo-gsm8k-code.tar.gz").unlink()
    write(dataset / "grpo-gsm8k" / "kaggle" / "run_phase1.py", source.read_text())
    monkeypatch.delitem(sys.modules, "run_phase1", raising=False)
    assert callable(phase2.load_phase1_helpers().find_code)
    (dataset / "grpo-gsm8k" / "kaggle" / "run_phase1.py").unlink()
    old.unlink()
    with pytest.raises(RuntimeError, match="no copy"):
        phase2.load_phase1_helpers()


def test_restore_copies_logs_and_only_the_weights_of_unfinished_runs(
    phase2: ModuleType, tmp_path: Path
) -> None:
    """Finished runs keep their weights in the input; an unfinished run brings its own along."""
    phase1 = phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "grpo-g8-s2", checkpoint=False)
    write(earlier / "grpo-g8-s2" / "eval" / "test_step150.json", {"subsets": {}})
    write(earlier / "grpo-g4-s1" / "checkpoints" / "checkpoint-100" / "optimizer.pt")
    write(earlier / "grpo-g4-s1" / "best" / "model.safetensors")
    write(earlier / "grpo-g4-s1" / "best" / "score.json", {"step": 100})
    write(earlier / "failed" / "grpo-g8-kl-s1" / "train.log", "out of memory\n")
    write(earlier.parent / "results" / "phase2_status.json", {"sessions": [{"outcome": "x"}]})
    weights = phase2.restore_outputs()
    runs = phase2.REPO / "runs"
    assert not (runs / "grpo-g8-s1" / "best").exists()
    assert not (runs / "grpo-g8-s1" / "checkpoints").exists()
    assert (runs / "grpo-g8-s1" / "eval" / "validation_step150.json").is_file()
    assert (runs / "grpo-g8-s1" / "timing.json").is_file()
    assert (runs / "grpo-g8-s2" / "eval" / "test_step150.json").is_file()
    assert not (runs / "grpo-g8-s2" / "best").exists()
    assert (runs / "grpo-g4-s1" / "checkpoints" / "checkpoint-100" / "optimizer.pt").is_file()
    assert (runs / "failed" / "grpo-g8-kl-s1" / "train.log").is_file()
    assert (runs / "untuned" / "eval" / "test_step0.json").is_file()
    assert weights == {
        "grpo-g8-s1": phase1 / "grpo-g8-s1" / "best",
        "grpo-g8-s2": earlier / "grpo-g8-s2" / "best",
        "grpo-g4-s1": runs / "grpo-g4-s1" / "best",
    }
    assert (phase2.REPO / "results" / "summary.csv").is_file()
    status = phase2.Status()
    status.load_earlier()
    status.record("pytest", "ok", 30.0)
    saved = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
    assert [session["outcome"] for session in saved["sessions"]] == ["x", "running"]


def test_a_roomy_session_runs_the_whole_plan_in_order(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scores, trains, deletes checkpoints, and votes, with the commands the scripts expect."""
    seed1 = str(phase1_output(tmp_path / "input") / "grpo-g8-s1" / "best")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    best = str(phase2.REPO / "runs" / "grpo-g8-s1" / "best")
    assert commands[:5] == [
        ["evaluate.py", "--checkpoint", seed1, "--final"],
        ["evaluate.py", "--checkpoint", seed1, "--probe"],
        ["evaluate.py", "--probe"],
        ["train_grpo.py", "--config", "configs/grpo-g8.yaml", "--seed", "2"],
        ["evaluate.py", "--checkpoint", best.replace("s1", "s2"), "--final"],
    ]
    assert ["train_sft.py", "--config", "configs/sft-timing.yaml", "--seed", "1"] in commands
    sft = ["train_sft.py", "--config", "configs/sft.yaml", "--seed", "3"]
    assert [*sft, "--fit-hours", str(GRPO_HOURS), "--timing-run", "runs/sft-timing-s1"] in commands
    assert commands.index(
        ["train_sft.py", "--config", "configs/sft-timing.yaml", "--seed", "1"]
    ) < (
        commands.index(
            [
                "train_sft.py",
                "--config",
                "configs/sft.yaml",
                "--seed",
                "1",
                "--fit-hours",
                str(GRPO_HOURS),
                "--timing-run",
                "runs/sft-timing-s1",
            ]
        )
    )
    assert commands[-3:] == [
        ["evaluate.py", "--final", "--maj8"],
        ["evaluate.py", "--final", "--maj8", "--checkpoint", seed1],
        ["evaluate.py", "--final", "--maj8", "--checkpoint", best.replace("grpo-g8", "sft")],
    ]
    assert not (phase2.REPO / "runs" / "grpo-g8-s1" / "best").exists()
    for run_id in ("grpo-g8-s2", "grpo-g8-s3", "sft-s1", "grpo-g4-s1", "grpo-g8-format-s1"):
        run_dir = phase2.REPO / "runs" / run_id
        assert (run_dir / "best" / "model.safetensors").is_file()
        assert not (run_dir / "checkpoints").exists()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-kl-s1"] == "ok" and outcomes["maj8 sft-s1"] == "ok"
    assert all(outcome == "ok" for outcome in outcomes.values())
    assert all(runner.done(job) for job in phase2.PLAN)
    commands.clear()
    again = runner_for(phase2, base)
    again.run_plan()
    assert commands == []
    assert set(outcomes_of(again).values()) == {"skipped (done earlier)"}


def test_jobs_that_do_not_fit_wait_for_another_session(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With 1.5 hours left only the short jobs start, and the status says what was left."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1.5)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["test grpo-g8-s1"] == "ok" and outcomes["probe untuned"] == "ok"
    assert outcomes["train sft-timing-s1"] == "ok"
    assert outcomes["train grpo-g8-s2"].startswith("not started (0.0 h used plus about 4.0 h")
    assert outcomes["train sft-s1"].startswith("not started")
    assert outcomes["maj8 untuned"].startswith("not started")
    assert outcomes["maj8 sft-s1"] == "waiting (no best/ weights for sft-s1 yet)"
    assert not any(command[0] == "train_grpo.py" for command in commands)


def test_out_of_memory_restarts_with_the_accumulation_config(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The KL ablation falls back to -ga2 from step 0, and later sessions treat that run as it."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch, {"grpo-g8-kl-s1": "OOM"})
    runner = runner_for(phase2, base)
    runner.run_plan()
    runs = phase2.REPO / "runs"
    kl = [c for c in commands if c[0] == "train_grpo.py" and "kl" in c[2]]
    assert [c[2] for c in kl] == ["configs/grpo-g8-kl.yaml", "configs/grpo-g8-kl-ga2.yaml"]
    assert (runs / "failed" / "grpo-g8-kl-s1" / "train.log").is_file()
    assert not (runs / "grpo-g8-kl-s1").exists()
    assert (runs / "grpo-g8-kl-ga2-s1" / "eval" / "test_step150.json").is_file()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-kl-s1"] == "OOM"
    assert outcomes["train grpo-g8-kl-ga2-s1"] == "ok"
    assert outcomes["probe grpo-g8-kl-ga2-s1"] == "ok"
    job = next(j for j in phase2.PLAN if j.run == "grpo-g8-kl-s1")
    assert runner.finished_run(job) == "grpo-g8-kl-ga2-s1" and runner.done(job)


def test_a_crashed_run_is_not_retried_or_scored(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any failure other than out of memory is recorded and left for a person to read."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    crashes = {"grpo-g8-s2": "CRASH", "sft-timing-s1": "CRASH"}
    commands = fake_stages(phase2, base, monkeypatch, crashes)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == "failed (exit code 1)"
    assert "test grpo-g8-s2" not in outcomes
    assert not any("grpo-g8-ga2.yaml" in command for command in commands)
    assert outcomes["train sft-s1"] == "waiting (the SFT timing run has not finished)"
    assert outcomes["train grpo-g8-s3"] == "ok"


def test_training_waits_when_the_disk_cannot_hold_its_peak(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With 16 GB free a training run could fill the disk, so only scoring and votes run."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 16.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 0.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == (
        "not started (only 16.0 GB of disk is free and a training run needs 17.5 GB at its peak)"
    )
    assert outcomes["test grpo-g8-s1"] == "ok" and outcomes["maj8 grpo-g8-s1"] == "ok"
    assert outcomes["train sft-timing-s1"] == "ok"
    assert not any(c[0].startswith("train_") and "timing" not in c[2] for c in commands)


def test_a_session_trains_two_runs_before_the_disk_is_too_full(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each finished run leaves 2 GB of weights, so the third training run of a session waits."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)

    def kept_gb(path: Path) -> float:
        """2 GB for every best/ under the given folder."""
        return 2.0 * len(list(path.glob("**/best/model.safetensors")))

    monkeypatch.setattr(base, "folder_gb", kept_gb)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 20.9 - kept_gb(phase2.WORK))
    fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == "ok" and outcomes["train grpo-g8-s3"] == "ok"
    assert outcomes["train sft-timing-s1"] == "ok"
    assert outcomes["train sft-s1"] == (
        "not started (only 16.9 GB of disk is free and a training run needs 17.5 GB at its peak)"
    )
    assert outcomes["train grpo-g8-format-s1"].startswith("not started (only 16.9 GB")
    assert outcomes["maj8 untuned"] == "ok" and outcomes["maj8 grpo-g8-s1"] == "ok"


def test_a_resumed_run_counts_what_it_already_holds(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that brings 8 GB of checkpoint and best/ needs only the rest of its peak."""
    phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    write(earlier / "grpo-g8-s2" / "checkpoints" / "checkpoint-150" / "optimizer.pt")
    write(earlier / "grpo-g8-s2" / "best" / "model.safetensors")
    write(earlier / "grpo-g8-s2" / "best" / "score.json", {"step": 150})
    monkeypatch.setattr(phase2, "SESSION_HOURS", 4.2)
    resumed = phase2.REPO / "runs" / "grpo-g8-s2"
    monkeypatch.setattr(base, "folder_gb", lambda path: 8.0 if path == resumed else 0.0)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 12.0)
    fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == "ok"  # needs 16 - 8 + 1.5 = 9.5 GB, and 12 are free
    assert outcomes["train grpo-g8-s3"].startswith("not started (only 12.0 GB of disk")


def test_seed_one_weights_are_carried_into_the_output_until_their_vote(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SFT seed 1 from this kernel's last session is copied forward; the Phase 1 run is not."""
    phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "sft-s1", step=1347, checkpoint=False)
    write(earlier / "sft-s1" / "eval" / "test_step1347.json", {"subsets": {}})
    write(earlier / "sft-s1" / "eval" / "probe_step1347.json", {"acc_flex": 0.4})
    monkeypatch.setattr(base, "folder_gb", lambda path: 4.0)
    runner = runner_for(phase2, base)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 3.0)
    runner.carry_forward()
    assert outcomes_of(runner) == {"carry sft-s1": "failed (no room for best/)"}
    monkeypatch.setattr(phase2, "free_gb", lambda path: 12.0)
    runner.carry_forward()
    carried = phase2.REPO / "runs" / "sft-s1" / "best"
    assert (carried / "model.safetensors").is_file() and (carried / "score.json").is_file()
    assert not (phase2.REPO / "runs" / "grpo-g8-s1" / "best").exists()
    assert runner.best("sft-s1") == carried
    write(phase2.REPO / "runs" / "sft-s1" / "eval" / "test_step1347_maj8.json", {"subsets": {}})
    again = runner_for(phase2, base)
    again.carry_forward()
    assert outcomes_of(again) == {}


def test_a_trained_run_from_an_earlier_session_is_only_scored(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose session ended before scoring is scored from the attached input, not retrained."""
    phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "grpo-g8-s2", checkpoint=False)
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    attached = str(earlier / "grpo-g8-s2" / "best")
    assert ["evaluate.py", "--checkpoint", attached, "--final"] in commands
    assert ["evaluate.py", "--checkpoint", attached, "--probe"] in commands
    assert ["train_grpo.py", "--config", "configs/grpo-g8.yaml", "--seed", "2"] not in commands
    assert not (phase2.REPO / "runs" / "grpo-g8-s2" / "best").exists()


def test_plan_covers_the_spec(phase2: ModuleType) -> None:
    """Three seeds per method, one run per ablation, and maj@8 for the untuned and seed-1 models."""
    trains = [(job.method, job.config, job.seed) for job in phase2.PLAN if job.kind == "train"]
    assert trains == [
        ("grpo", "configs/grpo-g8.yaml", 2),
        ("grpo", "configs/grpo-g8.yaml", 3),
        ("sft", "configs/sft.yaml", 1),
        ("sft", "configs/sft.yaml", 2),
        ("sft", "configs/sft.yaml", 3),
        ("grpo", "configs/grpo-g4.yaml", 1),
        ("grpo", "configs/grpo-g8-kl.yaml", 1),
        ("grpo", "configs/grpo-g8-format.yaml", 1),
    ]
    for job in phase2.PLAN:
        if job.kind in ("train", "timing"):
            assert (REPO_ROOT / job.config).is_file()
        if job.kind == "train":
            assert (REPO_ROOT / job.fallback).is_file()
    assert [job.run for job in phase2.PLAN if job.kind == "maj8"] == [
        "untuned",
        "grpo-g8-s1",
        "sft-s1",
    ]
    assert phase2.PLAN[0] == phase2.Job("score", "grpo-g8-s1")
    assert phase2.SESSION_HOURS <= phase2.MAX_SESSION_HOURS and phase2.OUTPUT_LIMIT_GB < 20


def test_estimates_leave_room_before_the_twelve_hour_stop(
    phase2: ModuleType, base: ModuleType
) -> None:
    """No single job is planned past half the ceiling, and the KL ablation is given extra time."""
    runner = phase2.Runner(base, {}, phase2.Status())
    estimates = {job.name: runner.estimate(job) for job in phase2.PLAN}
    assert estimates["train grpo-g8-s2"] == pytest.approx(4.05)
    assert estimates["train grpo-g8-kl-s1"] == pytest.approx(4.85)
    assert estimates["train sft-s1"] == pytest.approx(4.05)  # nothing measured yet: the cap
    assert estimates["score grpo-g8-s1"] == pytest.approx(0.45)
    assert estimates["maj8 untuned"] == pytest.approx(2.6)
    assert max(estimates.values()) < phase2.MAX_SESSION_HOURS / 2
    assert 12.0 - phase2.MAX_SESSION_HOURS >= 1.5


def test_sft_estimate_uses_the_timing_run_and_never_passes_the_cap(
    phase2: ModuleType, base: ModuleType, tmp_path: Path
) -> None:
    """Before the timing run the estimate is one GRPO run's time; after it, the measured time."""
    phase1_output(tmp_path / "input")
    runner = runner_for(phase2, base)
    assert runner.sft_hours() == pytest.approx(GRPO_HOURS)
    write(phase2.REPO / "configs" / "sft.yaml", "trainer:\n  max_steps: 1347\n  save_steps: 200\n")
    rows = [{"step": i, "step_time": 9.0 if i <= 2 else 2.0} for i in range(1, 21)]
    timing = phase2.REPO / "runs" / "sft-timing-s1" / "metrics.jsonl"
    write(timing, "".join(json.dumps(row) + "\n" for row in rows))
    measured = (1347 * 2.0 + 7 * (234.0 + 60.0)) * 1.15 / 3600
    assert runner.sft_hours() == pytest.approx(measured)
    job = next(j for j in phase2.PLAN if j.run == "sft-s1")
    assert runner.estimate(job) == pytest.approx(measured + 0.45)
    slow = [{"step": i, "step_time": 30.0} for i in range(1, 21)]
    write(timing, "".join(json.dumps(row) + "\n" for row in slow))
    assert runner.sft_hours() == pytest.approx(GRPO_HOURS)


def test_main_runs_a_whole_session_from_the_attached_inputs(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() loads the helpers, unpacks the code, restores Phase 1, works the plan, and reports."""
    phase1_output(tmp_path / "input")
    dataset = tmp_path / "input" / "grpo-gsm8k-code"
    dataset.mkdir(parents=True)
    with tarfile.open(dataset / "grpo-gsm8k-code.tar.gz", "w:gz") as archive:
        for name in ("train_grpo.py", "rewards.py", "evaluate.py", "data/splits.json"):
            archive.add(REPO_ROOT / name, arcname=f"grpo-gsm8k/{name}")
        archive.add(REPO_ROOT / "kaggle/run_phase1.py", arcname="grpo-gsm8k/kaggle/run_phase1.py")
        for name in ("configs/sft.yaml", *phase2.PHASE2_CODE):
            archive.add(REPO_ROOT / name, arcname=f"grpo-gsm8k/{name}")
        archival = tmp_path / "archival.txt"
        archival.write_text("node: abc1234\n")
        archive.add(archival, arcname="grpo-gsm8k/.git_archival.txt")
    (phase2.REPO).rmdir()  # main() creates it by unpacking the code
    monkeypatch.setattr(phase2, "SESSION_HOURS", 9.0)
    # Count the faked stage times as the hours used, so the budget adds up as it does on Kaggle.
    monkeypatch.setattr(
        phase2.Status,
        "hours",
        lambda self: sum(job["minutes"] for job in self.session["jobs"]) / 60,
    )
    monkeypatch.setattr(phase2, "setup_logging", lambda: None)
    monkeypatch.setattr(phase2, "load_phase1_helpers", lambda: base)
    monkeypatch.setattr(base, "gpu_inventory", lambda: ["Tesla T4, 15360 MiB, 570.1, 7.5"])
    monkeypatch.setattr(base, "install_pins", lambda env, status: status.record("pip", "ok", 1.0))
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch)
    phase2.main()
    assert commands[0] == ["-m", "pytest", "-q"] and commands[-1] == ["evaluate.py", "--report"]
    status = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
    session = status["sessions"][-1]
    assert session["gpus"] == ["Tesla T4, 15360 MiB, 570.1, 7.5"]
    assert session["code_commit"] == "abc1234"
    seed1 = tmp_path / "input" / "grpo-gsm8k-phase1" / "grpo-gsm8k" / "runs" / "grpo-g8-s1"
    assert session["weights_from"] == {"grpo-g8-s1": str(seed1 / "best")}
    outcomes = {job["name"]: job["outcome"] for job in session["jobs"]}
    assert outcomes["pytest"] == "ok" and outcomes["report"] == "ok"
    assert outcomes["test grpo-g8-s1"] == "ok" and outcomes["train grpo-g8-s2"] == "ok"
    assert outcomes["train grpo-g8-s3"] == "ok" and outcomes["train sft-timing-s1"] == "ok"
    # Scoring takes 10 faked minutes a pass and training 3.5 hours, so two GRPO runs and the
    # timing run use about 8.2 of the 9 hours, and the SFT run at its 3.39-hour cap waits.
    assert outcomes["train sft-s1"].startswith("not started (8.2 h used plus about 3.8 h needed")
    assert outcomes["maj8 untuned"].startswith("not started")
    assert session["outcome"].startswith("finished; left for a later session")
    assert "train sft-s1" in session["outcome"] and "ended" in session
    hours = json.loads((phase2.REPO / "results" / "t4_hours.json").read_text())
    assert (
        hours["sessions"][-1]["phase"] == 2
        and "train grpo-g8-s2" in hours["sessions"][-1]["job_minutes"]
    )
    assert (phase2.REPO / "train_grpo.py").is_file()


def test_main_leaves_a_record_when_the_code_is_missing(
    phase2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the code dataset the kernel still ends normally and says why."""
    (phase2.REPO).rmdir()
    monkeypatch.setattr(phase2, "setup_logging", lambda: None)
    monkeypatch.delitem(sys.modules, "run_phase1", raising=False)
    phase2.main()
    status = json.loads((phase2.WORK / "phase2_status.json").read_text())
    assert status["sessions"][-1]["outcome"].startswith("crashed: RuntimeError('no copy of")


def test_main_stops_at_once_on_an_older_code_dataset(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If Kaggle attaches the Phase 1 code, nothing runs and the record names what is missing."""
    dataset = tmp_path / "input" / "grpo-gsm8k-code" / "grpo-gsm8k"
    for name in ("train_grpo.py", "rewards.py", "evaluate.py", "data/splits.json"):
        write(dataset / name, (REPO_ROOT / name).read_text())
    write(dataset / "kaggle" / "run_phase1.py", (REPO_ROOT / "kaggle/run_phase1.py").read_text())
    write(dataset / ".git_archival.txt", "node: 050c543\n")
    (phase2.REPO).rmdir()
    monkeypatch.setattr(phase2, "setup_logging", lambda: None)
    monkeypatch.setattr(phase2, "load_phase1_helpers", lambda: base)
    commands = fake_stages(phase2, base, monkeypatch)
    phase2.main()
    status = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
    session = status["sessions"][-1]
    assert commands == [] and session["jobs"] == []
    assert session["code_commit"] == "050c543"
    assert session["outcome"].startswith("stopped: the attached code (commit 050c543) is older")
    assert "train_sft.py" in session["outcome"]
