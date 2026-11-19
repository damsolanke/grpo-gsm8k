"""The Phase 2 Kaggle runner: what it restores, which jobs it starts, and what it leaves behind.

Stages are faked, so these tests check only the order of commands, the skips, and the records.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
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

    def run_stage(
        name: str, command: list[str], env: dict[str, str], timeout: float | None = None
    ) -> tuple[int, float]:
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
        if outcome in ("USAGE", "STOPPED"):
            return (phase2.EXIT_OOM if outcome == "USAGE" else -2), 60.0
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


def test_restore_copies_logs_and_only_the_weights_a_later_session_needs(
    phase2: ModuleType, tmp_path: Path
) -> None:
    """Scored runs keep their weights in the input; unfinished and unscored runs bring theirs."""
    phase1 = phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "grpo-g8-s2", checkpoint=False)
    write(earlier / "grpo-g8-s2" / "eval" / "test_step150.json", {"subsets": {}})
    write(earlier / "grpo-g8-s2" / "eval" / "probe_step150.json", {"acc_flex": 0.5})
    leave_finished_run(earlier / "grpo-g8-s3")  # trained, and its session ended before scoring
    write(earlier / "grpo-sanity-s1" / "checkpoints" / "checkpoint-30" / "optimizer.pt")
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
    assert (runs / "grpo-g8-s3" / "best" / "model.safetensors").is_file()
    assert not (runs / "grpo-g8-s3" / "checkpoints").exists()
    assert (runs / "grpo-g4-s1" / "checkpoints" / "checkpoint-100" / "optimizer.pt").is_file()
    assert not (runs / "grpo-sanity-s1" / "checkpoints").exists()  # not a planned run
    assert (runs / "failed" / "grpo-g8-kl-s1" / "train.log").is_file()
    assert (runs / "untuned" / "eval" / "test_step0.json").is_file()
    assert weights == {
        "grpo-g8-s1": phase1 / "grpo-g8-s1" / "best",
        "grpo-g8-s2": earlier / "grpo-g8-s2" / "best",
        "grpo-g8-s3": runs / "grpo-g8-s3" / "best",
        "grpo-g4-s1": runs / "grpo-g4-s1" / "best",
    }
    assert (phase2.REPO / "results" / "summary.csv").is_file()
    status = phase2.Status()
    status.load_earlier()
    status.record("pytest", "ok", 30.0)
    saved = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
    assert [session["outcome"] for session in saved["sessions"]] == ["x", "running"]


def test_the_session_before_wins_over_phase1_whichever_way_the_mounts_sort(
    phase2: ModuleType, tmp_path: Path
) -> None:
    """Phase 1's older results/ and logs never overwrite the newer copies of the session before."""
    phase1 = phase1_output(tmp_path / "input" / "notebooks" / "adesolanke")
    write(phase1 / "grpo-g8-s1" / "eval.log", "validation\n")
    write(phase1.parent / "results" / "t4_hours.json", {"sessions": [{"hours": 4.085}]})
    # Session 3 found session 2 at /kaggle/input/grpo-gsm8k-phase2b, which sorts before Phase 1.
    before = tmp_path / "input" / "grpo-gsm8k-phase2b" / "grpo-gsm8k"
    shutil.copytree(phase1.parent, before)
    write(before / "runs" / "grpo-g8-s1" / "eval.log", "validation\ntest\nprobe\n")
    write(before / "results" / "summary.csv", "run_id\nuntuned\ngrpo-g8-s2\n")
    write(before / "results" / "t4_hours.json", {"sessions": [{"hours": 4.085}, {"hours": 8.581}]})
    shutil.rmtree(before / "runs" / "grpo-g8-s1" / "best")
    shutil.rmtree(before / "runs" / "grpo-g8-s1" / "checkpoints")
    folders = phase2.input_folders()
    assert folders.index(before) < folders.index(phase1.parent)
    weights = phase2.restore_outputs()
    results, runs = phase2.REPO / "results", phase2.REPO / "runs"
    assert (results / "summary.csv").read_text() == "run_id\nuntuned\ngrpo-g8-s2\n"
    assert len(json.loads((results / "t4_hours.json").read_text())["sessions"]) == 2
    assert (runs / "grpo-g8-s1" / "eval.log").read_text() == "validation\ntest\nprobe\n"
    assert weights == {"grpo-g8-s1": phase1 / "grpo-g8-s1" / "best"}


def test_hours_of_earlier_sessions_missing_from_the_record_are_put_back(
    phase2: ModuleType,
) -> None:
    """A t4_hours.json that lost sessions 1 and 2 gets them back from the status record."""
    results = phase2.REPO / "results"
    phase1 = {"started": "2026-11-17T21:04:15+00:00", "hours": 4.085}
    third = {"started": "2026-11-19T00:01:37+00:00", "ended": "2026-11-19T08:33:03+00:00"}
    write(results / "t4_hours.json", {"sessions": [phase1, {**third, "hours": 8.524}]})
    status = phase2.Status()
    status.session["started"] = "2026-11-19T09:00:00+00:00"
    status.earlier = [
        {
            "started": "2026-11-18T05:30:57+00:00",
            "ended": "2026-11-18T14:05:49+00:00",
            "gpus": ["Tesla T4"],
            "jobs": [{"name": "pytest", "minutes": 1.0}],
        },
        {"started": "2026-11-18T14:37:30+00:00", "ended": "2026-11-18T23:53:45+00:00", "jobs": []},
        {**third, "jobs": []},
        {
            "started": "2026-11-19T08:40:00+00:00",
            "jobs": [],
        },  # never ended, so its hours are unknown
    ]
    phase2.record_hours(status, ["Tesla T4"])
    hours = json.loads((results / "t4_hours.json").read_text())
    sessions = hours["sessions"]
    assert [s["started"][:13] for s in sessions] == [
        "2026-11-17T21",
        "2026-11-18T05",
        "2026-11-18T14",
        "2026-11-19T00",
        "2026-11-19T09",
    ]
    assert [s["hours"] for s in sessions[:4]] == [4.085, 8.581, 9.271, 8.524]
    assert sessions[1]["rebuilt_from"] == "phase2_status.json" and sessions[1]["phase"] == 2
    assert sessions[1]["job_minutes"] == {"pytest": 1.0} and sessions[1]["gpus"] == ["Tesla T4"]
    assert "rebuilt_from" not in sessions[3] and "rebuilt_from" not in sessions[4]
    assert hours["total_session_hours"] == pytest.approx(30.461 + sessions[4]["hours"], abs=1e-3)
    # A session not in the file yet, with an end time that cannot be read.
    status.earlier = [{"started": "2026-11-19T08:40:00+00:00", "ended": "not a time"}]
    phase2.record_hours(status, ["Tesla T4"])  # reported in the log, never raised
    assert len(json.loads((results / "t4_hours.json").read_text())["sessions"]) == 6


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
    """With 15 GB free a training run could fill the disk, so only scoring and votes run."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 15.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 0.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == (
        "not started (only 15.0 GB of disk is free and a training run needs 15.5 GB at its peak)"
    )
    assert outcomes["test grpo-g8-s1"] == "ok" and outcomes["maj8 grpo-g8-s1"] == "ok"
    assert outcomes["train sft-timing-s1"] == "ok"
    assert not any(c[0].startswith("train_") and "timing" not in c[2] for c in commands)


def test_a_session_trains_three_runs_before_the_disk_is_too_full(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each finished run leaves 2 GB of weights, so the fourth training run of a session waits."""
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
    assert outcomes["train sft-timing-s1"] == "ok" and outcomes["train sft-s1"] == "ok"
    assert outcomes["train sft-s2"] == (
        "not started (only 14.9 GB of disk is free and a training run needs 15.5 GB at its peak)"
    )
    assert outcomes["train grpo-g8-format-s1"].startswith("not started (only 14.9 GB")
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
    assert outcomes["train grpo-g8-s2"] == "ok"  # needs 14 - 8 + 1.5 = 7.5 GB, and 12 are free
    assert outcomes["train grpo-g8-s3"].startswith("not started (only 12.0 GB of disk")


def test_seed_one_weights_are_kept_in_the_output_until_their_vote(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SFT seed 1 from this kernel's last session is copied at restore; the Phase 1 run is not."""
    phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "sft-s1", step=1347, checkpoint=False)
    write(earlier / "sft-s1" / "eval" / "test_step1347.json", {"subsets": {}})
    write(earlier / "sft-s1" / "eval" / "probe_step1347.json", {"acc_flex": 0.4})
    kept = phase2.REPO / "runs" / "sft-s1" / "best"
    monkeypatch.setattr(phase2, "free_gb", lambda path: 3.0)
    cramped = runner_for(phase2, base)
    assert not kept.exists() and cramped.best("sft-s1") == earlier / "sft-s1" / "best"
    monkeypatch.setattr(phase2, "free_gb", lambda path: 12.0)
    runner = runner_for(phase2, base)
    assert (kept / "model.safetensors").is_file() and (kept / "score.json").is_file()
    assert not (phase2.REPO / "runs" / "grpo-g8-s1" / "best").exists()
    assert runner.best("sft-s1") == kept
    shutil.rmtree(kept)
    write(earlier / "sft-s1" / "eval" / "test_step1347_maj8.json", {"subsets": {}})
    voted = runner_for(phase2, base)
    assert not kept.exists() and voted.best("sft-s1") == earlier / "sft-s1" / "best"


def test_a_trained_run_from_an_earlier_session_is_only_scored(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose session ended before scoring is scored from its kept weights, not retrained."""
    phase1_output(tmp_path / "input")
    earlier = tmp_path / "input" / "grpo-gsm8k-phase2" / "grpo-gsm8k" / "runs"
    leave_finished_run(earlier / "grpo-g8-s2", checkpoint=False)
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch)
    runner = runner_for(phase2, base)
    job = next(j for j in phase2.PLAN if j.run == "grpo-g8-s2")
    assert runner.estimate(job) == pytest.approx(0.45)  # scoring only
    runner.run_plan()
    kept = str(phase2.REPO / "runs" / "grpo-g8-s2" / "best")
    assert ["evaluate.py", "--checkpoint", kept, "--final"] in commands
    assert ["evaluate.py", "--checkpoint", kept, "--probe"] in commands
    assert ["train_grpo.py", "--config", "configs/grpo-g8.yaml", "--seed", "2"] not in commands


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
    assert phase2.MAX_SESSION_HOURS < phase2.STOP_HOURS < 12.0


def test_the_two_kernels_attach_each_other_and_never_themselves() -> None:
    """Kaggle does not start a kernel that lists itself, so each kernel lists the other one."""
    first = json.loads((REPO_ROOT / "kaggle/phase2/kernel-metadata.json").read_text())
    second = json.loads((REPO_ROOT / "kaggle/phase2b/kernel-metadata.json").read_text())
    assert (first["id"], second["id"]) == (
        "adesolanke/grpo-gsm8k-phase2",
        "adesolanke/grpo-gsm8k-phase2b",
    )
    assert first["kernel_sources"] == ["adesolanke/grpo-gsm8k-phase1", second["id"]]
    assert second["kernel_sources"] == ["adesolanke/grpo-gsm8k-phase1", first["id"]]
    for metadata, folder in ((first, "kaggle/phase2"), (second, "kaggle/phase2b")):
        code = (REPO_ROOT / folder / metadata["code_file"]).resolve()
        assert code == (REPO_ROOT / "kaggle/phase2/run_phase2.py").resolve()  # one runner file
        assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"]
        assert metadata["dataset_sources"] == ["adesolanke/grpo-gsm8k-code"]
    same = set(first) - {"id", "title", "code_file", "kernel_sources"}
    assert {key: first[key] for key in same} == {key: second[key] for key in same}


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
    monkeypatch.setattr(phase2, "EARLIER_SESSIONS", 0)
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
    monkeypatch.setattr(phase2, "EARLIER_SESSIONS", 0)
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


def test_exit_code_two_without_an_out_of_memory_record_is_a_plain_failure(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python and argparse also exit with 2, so the fallback needs the run's own record as well."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    commands = fake_stages(phase2, base, monkeypatch, {"grpo-g8-s2": "USAGE"})
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == "failed (exit code 2)"
    assert not any("grpo-g8-ga2.yaml" in command for command in commands)
    assert outcomes["train grpo-g8-s3"] == "ok"


def test_out_of_memory_with_no_fallback_left_counts_as_failed(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The -ga2 config and the timing run have nothing to fall back to."""
    phase1_output(tmp_path / "input")
    monkeypatch.setattr(phase2, "SESSION_HOURS", 1000.0)
    monkeypatch.setattr(base, "folder_gb", lambda path: 5.0)
    out = {"grpo-g8-s2": "OOM", "grpo-g8-ga2-s2": "OOM", "sft-timing-s1": "OOM"}
    fake_stages(phase2, base, monkeypatch, out)
    runner = runner_for(phase2, base)
    runner.run_plan()
    outcomes = outcomes_of(runner)
    assert outcomes["train grpo-g8-s2"] == "OOM"
    assert outcomes["train grpo-g8-ga2-s2"] == "failed (out of GPU memory)"
    assert outcomes["train sft-timing-s1"] == "failed (out of GPU memory)"


def test_a_stage_stopped_at_the_time_limit_is_left_for_a_later_session(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stages get the time left to STOP_HOURS, and a run stopped there is not called a failure."""
    phase1_output(tmp_path / "input")
    limits: list[float] = []
    monkeypatch.setattr(phase2.Status, "hours", lambda self: 9.3)
    monkeypatch.setattr(
        base,
        "run_stage",
        lambda name, command, env, timeout=None: (limits.append(timeout), (0, 1.0))[1],
    )
    runner = runner_for(phase2, base)
    runner.stage("report", ["evaluate.py", "--report"])
    assert limits == [pytest.approx((phase2.STOP_HOURS - 9.3) * 3600)]
    monkeypatch.setattr(phase2.Status, "hours", lambda self: phase2.STOP_HOURS + 0.01)
    runner.stage("report", ["evaluate.py", "--report"])
    assert limits[-1] == phase2.MIN_STAGE_SECONDS
    fake_stages(phase2, base, monkeypatch, {"grpo-g8-s2": "STOPPED"})
    job = next(j for j in phase2.PLAN if j.run == "grpo-g8-s2")
    assert runner.train_once(job, job.config, job.run).startswith("stopped (session time limit)")


def chain(
    phase2: ModuleType,
    base: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcomes: dict[int, dict[str, str]] | None = None,
    stale: tuple[int, ...] = (),
    sessions: int = 8,
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Run main() session after session, each one attaching the output of the one before.

    Files carry sizes by name (2 GB of weights, 5.9 GB of optimizer state), free disk is what a
    20.9 GB session disk has left, and a faked stage takes about as long as the real one. Returns
    the status record of each session and every (session, records file) scored on the test split.
    """
    sizes = {"model.safetensors": 2.0, "optimizer.pt": 5.9}
    seconds = {"grpo": 12200.0, "sft": 5000.0, "test": 960.0, "probe": 360.0, "maj8": 7900.0}
    work, inputs = phase2.WORK, phase2.INPUT

    def fake_gb(path: Path) -> float:
        """Size of a folder from the names of the files in it."""
        return sum(sizes.get(f.name, 0.0) for f in Path(path).rglob("*") if f.is_file())

    code = inputs / "datasets" / "adesolanke" / "grpo-gsm8k-code" / "grpo-gsm8k"
    names = ("train_grpo.py", "rewards.py", "evaluate.py", "data/splits.json", "configs/sft.yaml")
    for name in (*names, "kaggle/run_phase1.py", *phase2.PHASE2_CODE):
        write(code / name, (REPO_ROOT / name).read_text())
    phase1 = inputs / "notebooks" / "adesolanke"
    phase1_output(phase1)
    write(
        phase1
        / "grpo-gsm8k-phase1"
        / "grpo-gsm8k"
        / "runs"
        / "untuned"
        / "eval"
        / "test_step0.jsonl",
        "",
    )
    monkeypatch.setattr(phase2, "setup_logging", lambda: None)
    monkeypatch.setattr(phase2, "load_phase1_helpers", lambda: base)
    monkeypatch.setattr(base, "gpu_inventory", lambda: ["Tesla T4, 15360 MiB, 570.1, 7.5"])
    monkeypatch.setattr(base, "install_pins", lambda env, status: status.record("pip", "ok", 240.0))
    monkeypatch.setattr(base, "folder_gb", fake_gb)
    monkeypatch.setattr(phase2, "free_gb", lambda path: 20.9 - fake_gb(work))
    monkeypatch.setattr(
        phase2.Status,
        "hours",
        lambda self: sum(job["minutes"] for job in self.session["jobs"]) / 60,
    )
    records: list[dict[str, Any]] = []
    finals: list[tuple[int, str]] = []
    for number in range(1, sessions + 1):
        planned = (outcomes or {}).get(number, {})

        def run_stage(
            name: str,
            command: list[str],
            env: dict[str, str],
            timeout: float | None = None,
            planned: dict[str, str] = planned,
            number: int = number,
        ) -> tuple[int, float]:
            """Act out one stage and check that it has the weights and the disk it needs."""
            args = command[1:]
            runs = phase2.REPO / "runs"
            outcome = planned.get(name, "OK")
            if name in ("pytest", "report"):
                return (0 if outcome == "OK" else 1), 60.0
            if args[0] == "evaluate.py":
                step, run_id = 0, "untuned"
                if "--checkpoint" in args:
                    best = Path(args[args.index("--checkpoint") + 1])
                    assert (best / "model.safetensors").is_file(), f"{best} is out of reach"
                    step, run_id = (
                        json.loads((best / "score.json").read_text())["step"],
                        best.parent.name,
                    )
                what = "maj8" if "--maj8" in args else "test" if "--final" in args else "probe"
                stem = f"{'test' if '--final' in args else 'probe'}_step{step}"
                stem += "_maj8" if what == "maj8" else ""
                if "--final" in args:
                    finals.append((number, f"{run_id}/{stem}"))
                    if (runs / run_id / "eval" / f"{stem}.jsonl").exists():
                        return 1, 5.0
                if outcome != "OK":
                    return 1, 60.0
                write(runs / run_id / "eval" / f"{stem}.jsonl", "")
                body = {
                    "acc_flex": 0.5,
                    "subsets": {"primary_1219": {"acc_flex": 0.6, "acc_maj": 0.65}},
                }
                write(runs / run_id / "eval" / f"{stem}.json", body)
                return 0, seconds[what]
            run_dir = runs / name
            method = "sft" if args[0] == "train_sft.py" else "grpo"
            if "timing" in name:
                write(run_dir / "finished.json", {"step": 20})
                rows = [{"step": i, "step_time": 2.0} for i in range(1, 21)]
                write(run_dir / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
                return 0, 180.0
            assert not (run_dir / "finished.json").is_file(), f"{name} was trained twice"
            if outcome == "OOM":
                write(run_dir / "timing.json", {"sessions": [{"status": "out_of_memory"}]})
                write(run_dir / "checkpoints" / "checkpoint-50" / "optimizer.pt")
                return phase2.EXIT_OOM, 1800.0
            if outcome == "STOPPED":
                write(run_dir / "config.yaml", f"method: {method}\n")
                write(run_dir / "checkpoints" / "checkpoint-100" / "optimizer.pt")
                write(run_dir / "best" / "model.safetensors")
                write(run_dir / "best" / "score.json", {"step": 100})
                return -2, 4000.0
            peak = fake_gb(work) - fake_gb(run_dir) + 13.8
            assert peak <= 20.9, f"{name} would fill the disk: {peak:.1f} GB at its peak"
            shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
            leave_finished_run(run_dir, step=150 if method == "grpo" else 1200)
            return 0, seconds[method]

        monkeypatch.setattr(base, "run_stage", run_stage)
        monkeypatch.setattr(phase2, "EARLIER_SESSIONS", number - 1)
        if number in stale:
            (code / "train_sft.py").rename(code / "hidden.py")
        phase2.main()
        if number in stale:
            (code / "hidden.py").rename(code / "train_sft.py")
        status = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
        assert len(status["sessions"]) == number
        assert fake_gb(work) <= phase2.OUTPUT_LIMIT_GB
        records.append(status["sessions"][-1])
        own = inputs / "notebooks" / "adesolanke" / "grpo-gsm8k-phase2"
        shutil.rmtree(own, ignore_errors=True)
        shutil.move(str(work), str(own))
        if status["sessions"][-1]["outcome"] == "finished":
            break
    return records, finals


def jobs_of(record: dict[str, Any]) -> dict[str, str]:
    """Job name to outcome for one session's record."""
    return {job["name"]: job["outcome"] for job in record["jobs"]}


def test_sessions_hand_the_plan_over_until_it_is_finished(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four sessions finish the plan: nothing trained or test-scored twice, no weights lost."""
    records, finals = chain(phase2, base, tmp_path, monkeypatch)
    assert len(records) == 4 and records[-1]["outcome"] == "finished"
    assert len(finals) == len(set(name for _, name in finals)) == 12  # 9 greedy scores, 3 votes
    first = jobs_of(records[0])
    assert first["train grpo-g8-s2"] == "ok" and first["train grpo-g8-s3"] == "ok"
    assert first["train sft-s2"].startswith("not started")
    trained = [name for record in records for name, out in jobs_of(record).items() if out == "ok"]
    assert sum(name.startswith("train ") for name in trained) == 9  # eight runs and the timing run
    assert max(sum(j["minutes"] for j in record["jobs"]) / 60 for record in records) < 10.6


def test_a_session_that_stops_early_passes_earlier_results_on(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old code dataset in session 2 and failed tests in session 4 cost time and nothing else."""
    records, finals = chain(
        phase2, base, tmp_path, monkeypatch, stale=(2,), outcomes={4: {"pytest": "FAIL"}}
    )
    assert records[1]["outcome"].startswith("stopped: the attached code") and not records[1]["jobs"]
    assert records[3]["outcome"] == "stopped: tests failed"
    assert records[-1]["outcome"] == "finished" and len(records) == 6
    assert len(finals) == len(set(name for _, name in finals)) == 12


def test_a_missing_earlier_output_stops_the_session_before_any_work(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session 2 without session 1's output would start over, so it stops and keeps what it has."""
    records, finals = chain(phase2, base, tmp_path, monkeypatch, sessions=1)
    own = phase2.INPUT / "notebooks" / "adesolanke" / "grpo-gsm8k-phase2"
    shutil.rmtree(own)
    monkeypatch.setattr(phase2, "EARLIER_SESSIONS", 1)
    commands = fake_stages(phase2, base, monkeypatch)
    phase2.main()
    status = json.loads((phase2.REPO / "results" / "phase2_status.json").read_text())
    assert status["sessions"][-1]["outcome"] == (
        "stopped: 0 earlier sessions are on record and 1 are expected, so an earlier output of "
        "this kernel is not attached"
    )
    assert commands == [] and (phase2.REPO / "runs" / "grpo-g8-s1" / "timing.json").is_file()


def test_failures_inside_the_chain_are_made_up_in_later_sessions(
    phase2: ModuleType, base: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed probe pass, an SFT run out of memory, and a run stopped at the time limit."""
    outcomes = {
        1: {"probe-grpo-g8-s2": "FAIL", "grpo-g8-s3": "STOPPED"},
        2: {"sft-s1": "OOM"},
    }
    records, finals = chain(phase2, base, tmp_path, monkeypatch, outcomes=outcomes)
    assert records[-1]["outcome"] == "finished"
    assert jobs_of(records[0])["probe grpo-g8-s2"] == "failed"
    assert jobs_of(records[0])["train grpo-g8-s3"].startswith("failed (exit code -2)")
    later = {name for record in records[1:] for name, out in jobs_of(record).items() if out == "ok"}
    assert {"probe grpo-g8-s2", "train grpo-g8-s3", "train sft-ga2-s1", "maj8 sft-s1"} <= later
    assert "sft-ga2-s1/test_step1200_maj8" in [name for _, name in finals]
    assert len(finals) == len(set(name for _, name in finals)) == 12
