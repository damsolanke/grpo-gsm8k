"""Phase 2 on one Kaggle T4: the remaining training runs and every score the results table needs.

Kaggle runs this as a script kernel with three inputs attached: the private dataset
adesolanke/grpo-gsm8k-code, the output of the Phase 1 kernel (GRPO seed 1 and the untuned scores),
and, from the second session on, the output of the session before. Kaggle does not start a kernel
that lists its own output as an input, so two kernels with this same file take turns
(grpo-gsm8k-phase2 and grpo-gsm8k-phase2b) and each attaches the other. It reuses the stage helpers
of kaggle/run_phase1.py, which it loads from the attached code.

The work is the list PLAN, in order: score GRPO seed 1 on the test split, train GRPO seeds 2 and 3,
time and train the three SFT seeds, train the three ablations, score the probe set, and take the
maj@8 votes. Every job is skipped when its result already exists, so a new session continues where
the last one stopped. A job starts only when its estimate fits into what is left of SESSION_HOURS,
and a training job only when the output folder has room for its weights. SESSION_HOURS therefore
caps how much of the weekly GPU quota one session can take.

A run that goes out of GPU memory restarts from step 0 with its -ga2 config. A finished run keeps
best/ and loses its checkpoints. Earlier outputs are restored whatever else happens, so a session
that stops early still passes them on. Logs and scores are copied. Weights are read in place from
the attached input, with two exceptions: an unfinished run brings its checkpoint along and resumes,
and a finished run with a score or a maj@8 vote still to come has its best/ copied, because the
next session attaches only this session's output and not the ones before it. The session disk
holds about 21 GB and a training run needs about 14 GB of it at its peak, so a training job starts
only when that much is free.

The kernel always ends normally, and a stage still running at STOP_HOURS is stopped so that it can.
A session that finds fewer earlier sessions on record than EARLIER_SESSIONS stops at once instead
of starting the plan over. grpo-gsm8k/results/phase2_status.json lists every session and job, and
the end of the log prints the summary table.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO = WORK / "grpo-gsm8k"
TARBALL = "grpo-gsm8k-code.tar.gz"
PHASE1_RUNNER = Path("kaggle") / "run_phase1.py"
# Files only the Phase 2 code has. Their absence means Kaggle attached an older dataset version.
PHASE2_CODE = ("train_sft.py", "data/probe.jsonl", "configs/sft-timing.yaml")
SEARCH_DEPTH = 6
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
UNTUNED = "untuned"
EXIT_OOM = 2
# Kaggle stops a session at 12 hours, and a session it stops may keep no output, so the last job has
# to end well before that. The margin covers a run that takes longer than its estimate.
MAX_SESSION_HOURS = 10.5
# Hours of GPU session this run may use. A number below the maximum leaves weekly quota for other
# work.
SESSION_HOURS = 10.5
# A stage still running this many hours into the session is stopped, so the kernel can close and
# keep its output. A training run stopped this way resumes from its checkpoint in a later session.
STOP_HOURS = 11.3
MIN_STAGE_SECONDS = 300.0
# Sessions that must already be on record when this one starts, set before each push. With fewer,
# the output of the session before is not attached.
EARLIER_SESSIONS = 3
# Kaggle keeps at most 20 GB of output, and the session disk had 20.9 GB free in Phase 1. A float32
# checkpoint with optimizer state is 5.9 GB and best/ is 2 GB. The Trainer writes a new checkpoint
# before it deletes the old one, so a run holds two checkpoints and best/ at its peak, 13.8 GB. The
# swap of best/ comes after the deletion and needs less.
OUTPUT_LIMIT_GB = 19.0
BEST_GB = 2.0
TRAINING_PEAK_GB = 14.0
DISK_MARGIN_GB = 1.5
WEIGHT_DIRS = ("checkpoints", "best", "best.tmp", "best.old")
# Seed-1 weights are needed again for maj@8.
KEEP_BEST = ("grpo-g8-s1", "grpo-g8-ga2-s1", "sft-s1", "sft-ga2-s1")
# Kernel outputs that every session attaches. Weights there never have to be copied.
ALWAYS_ATTACHED = ("grpo-gsm8k-phase1",)
GRPO_SEED1 = "grpo-g8-s1"
SFT_TIMING_RUN = "sft-timing-s1"
# Estimates in hours, used only to decide whether a job still fits into the session. GRPO and
# scoring times were measured in Phase 1 (3.39 h for 300 steps, 15.9 min for the test split). An
# SFT run is estimated from its timing run, and until that exists from its time cap.
HOURS = {"grpo": 3.6, "timing": 0.1, "test": 0.3, "probe": 0.15, "maj8": 2.6}
SFT_ESTIMATE_MARGIN = 1.15
CHECKPOINT_SECONDS = 60.0
DEFAULT_VALIDATION_SECONDS = 300.0
TIMING_WARMUP_STEPS = 2
# The KL ablation also runs a frozen reference model on every step, which Phase 1 did not time.
EXTRA_HOURS = {"grpo-g8-kl-s1": 0.8}
# Summary files of the full passes: test_step150.json, probe_step150.json, test_step150_maj8.json
SCORE_FILES = {
    "test": re.compile(r"test_step\d+\.json"),
    "probe": re.compile(r"probe_step\d+\.json"),
    "maj8": re.compile(r"test_step\d+_maj8\.json"),
}

LOGGER = logging.getLogger("phase2")


@dataclass(frozen=True)
class Job:
    """One unit of work. `run` is a run id, or for training jobs the id of the batch-32 run."""

    kind: str  # train, timing, score, probe, maj8
    run: str
    method: str = ""
    config: str = ""
    fallback: str = ""
    seed: int = 1

    @property
    def name(self) -> str:
        """Label used in logs and in the status file."""
        return f"{self.kind} {self.run}"


def train(method: str, stem: str, seed: int) -> Job:
    """A training job for configs/<stem>.yaml with its out-of-memory fallback configs/<stem>-ga2."""
    return Job(
        "train",
        f"{stem}-s{seed}",
        method=method,
        config=f"configs/{stem}.yaml",
        fallback=f"configs/{stem}-ga2.yaml",
        seed=seed,
    )


PLAN: tuple[Job, ...] = (
    Job("score", GRPO_SEED1),
    Job("probe", UNTUNED),
    train("grpo", "grpo-g8", 2),
    train("grpo", "grpo-g8", 3),
    Job("timing", SFT_TIMING_RUN, method="sft", config="configs/sft-timing.yaml"),
    train("sft", "sft", 1),
    train("sft", "sft", 2),
    train("sft", "sft", 3),
    train("grpo", "grpo-g4", 1),
    train("grpo", "grpo-g8-kl", 1),
    train("grpo", "grpo-g8-format", 1),
    Job("maj8", UNTUNED),
    Job("maj8", GRPO_SEED1),
    Job("maj8", "sft-s1"),
)
TRAIN_JOBS = {job.run: job for job in PLAN if job.kind == "train"}


class Status:
    """Job outcomes for every session, saved after each change."""

    def __init__(self) -> None:
        """Load earlier sessions from a restored status file and open a new one."""
        self.started = time.monotonic()
        self.session: dict[str, Any] = {"started": now(), "jobs": [], "outcome": "running"}
        self.earlier: list[dict[str, Any]] = []

    def path(self) -> Path:
        """Inside the repo's results/ once the code is unpacked, else at the top of the output."""
        if REPO.is_dir():
            return REPO / "results" / "phase2_status.json"
        return WORK / "phase2_status.json"

    def load_earlier(self) -> None:
        """Keep the sessions recorded by earlier versions of this kernel."""
        path = REPO / "results" / "phase2_status.json"
        if path.is_file():
            self.earlier = json.loads(path.read_text(encoding="utf-8")).get("sessions", [])

    def hours(self) -> float:
        """Hours since this session started."""
        return (time.monotonic() - self.started) / 3600

    def record(self, name: str, outcome: str, seconds: float, **detail: Any) -> None:
        """Add one job or stage outcome and save."""
        self.session["jobs"].append(
            {"name": name, "outcome": outcome, "minutes": round(seconds / 60, 1), **detail}
        )
        self.save()

    def save(self) -> None:
        """Write every session atomically."""
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        body = {"sessions": [*self.earlier, self.session]}
        tmp.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def now() -> str:
    """UTC timestamp for records."""
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def setup_logging() -> None:
    """Timestamped runner log lines to stdout and to /kaggle/working/phase2.log."""
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    WORK.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(WORK / "phase2.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


def input_folders() -> list[Path]:
    """Every folder under /kaggle/input down to a fixed depth (attached inputs can be symlinks)."""
    folders = []
    for dirpath, dirnames, _ in os.walk(INPUT, followlinks=True):
        folder = Path(dirpath)
        if len(folder.relative_to(INPUT).parts) >= SEARCH_DEPTH:
            dirnames[:] = []
        folders.append(folder)
    return sorted(folders)


def load_phase1_helpers() -> ModuleType:
    """Import kaggle/run_phase1.py from the attached code, for its stage helpers.

    The dataset holds either the tarball or the folder Kaggle unpacked it into. Earlier kernel
    outputs hold code copies too, so the dataset's own copy goes first.
    """
    folders = input_folders()
    copies = [f / PHASE1_RUNNER for f in folders if (f / PHASE1_RUNNER).is_file()]
    copies.sort(key=lambda path: "grpo-gsm8k-code" not in str(path))
    tarballs = [f / TARBALL for f in folders if (f / TARBALL).is_file()]
    if tarballs:
        scratch = Path(tempfile.mkdtemp(prefix="phase1-runner-"))
        with tarfile.open(tarballs[0]) as archive:
            member = archive.getmember(f"grpo-gsm8k/{PHASE1_RUNNER.as_posix()}")
            archive.extract(member, scratch, filter="data")
        source = scratch / "grpo-gsm8k" / PHASE1_RUNNER
    elif copies:
        source = copies[0]
    else:
        raise RuntimeError(f"no copy of {PHASE1_RUNNER} or {TARBALL} under {INPUT}")
    spec = importlib.util.spec_from_file_location("run_phase1", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve the module through sys.modules while the class is being built
    sys.modules["run_phase1"] = module
    spec.loader.exec_module(module)
    LOGGER.info("stage helpers loaded from %s", source)
    return module


def code_commit() -> str:
    """Commit of the unpacked code, as `git archive` recorded it."""
    archival = REPO / ".git_archival.txt"
    if not archival.is_file():
        return "unknown"
    return archival.read_text(encoding="utf-8").partition("node:")[2].strip() or "unknown"


def missing_phase2_code() -> list[str]:
    """Phase 2 files that the unpacked code lacks; empty when the code is new enough."""
    return [name for name in PHASE2_CODE if not (REPO / name).is_file()]


def read_json(path: Path) -> Any:
    """Parse a JSON file, or None when it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def free_gb(path: Path) -> float:
    """Free disk space at a path in GB (1e9 bytes)."""
    return shutil.disk_usage(path).free / 1e9


def has_weights(run_dir: Path) -> bool:
    """True when a run folder holds a complete best/ (weights and its score)."""
    best = run_dir / "best"
    return (best / "model.safetensors").is_file() and (best / "score.json").is_file()


def is_finished(run_dir: Path) -> bool:
    """True when a training run wrote its finished.json."""
    return (run_dir / "finished.json").is_file()


def score_file(run_dir: Path, what: str) -> Path | None:
    """Summary JSON of a run's test, probe, or maj@8 pass, when it exists."""
    files = sorted(
        path for path in (run_dir / "eval").glob("*.json") if SCORE_FILES[what].fullmatch(path.name)
    )
    return files[-1] if files else None


def always_attached(path: Path) -> bool:
    """True for a path inside a kernel output that every session attaches (Phase 1's)."""
    return any(part in ALWAYS_ATTACHED for part in path.parts)


def needed_later(run_id: str, run_dir: Path) -> bool:
    """Whether a finished run's best/ still has a use: a greedy score, or seed 1's maj@8 vote."""
    if score_file(run_dir, "test") is None or score_file(run_dir, "probe") is None:
        return True
    return run_id in KEEP_BEST and score_file(run_dir, "maj8") is None


def restore_outputs() -> dict[str, Path]:
    """Bring earlier results into the working folder and say where each run's best/ can be read.

    Logs, configs, and scores of every run are copied, along with results/. Weights stay in the
    attached input and are scored from there, so the disk is free for training, with two
    exceptions. A planned run that has not finished brings its checkpoint and best/ along and
    resumes. A finished run with a score or a maj@8 vote still to come has its best/ copied, because
    a later session attaches only this session's output and could not reach it otherwise.

    The Phase 1 output is copied first. The session before passes everything from Phase 1 on with
    what came after, so its copies of results/ and of the logs have to be the ones left standing.
    Kaggle mounts the two outputs under paths that can sort either way round.
    """
    sources: dict[str, Path] = {}
    for folder in sorted(input_folders(), key=lambda path: not always_attached(path)):
        if folder.name != "grpo-gsm8k" or not (folder / "runs").is_dir():
            continue
        for run_dir in sorted(p for p in (folder / "runs").iterdir() if p.is_dir()):
            target = REPO / "runs" / run_dir.name
            if run_dir.name == "failed":
                shutil.copytree(run_dir, target, dirs_exist_ok=True)
                continue
            shutil.copytree(
                run_dir, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*WEIGHT_DIRS)
            )
            if not any((run_dir / name).is_dir() for name in WEIGHT_DIRS):
                continue
            # When two attached outputs hold a run's weights, the finished copy counts.
            known = sources.get(run_dir.name)
            if known is None or is_finished(run_dir) or not is_finished(known):
                sources[run_dir.name] = run_dir
        if (folder / "results").is_dir():
            shutil.copytree(folder / "results", REPO / "results", dirs_exist_ok=True)
        LOGGER.info("restored earlier results from %s", folder)
    planned = {run for job in TRAIN_JOBS.values() for run in (job.run, fallback_run(job))}
    weights: dict[str, Path] = {}
    for run_id, run_dir in sources.items():
        target = REPO / "runs" / run_id
        if not is_finished(target):
            if run_id in planned:
                for name in WEIGHT_DIRS:
                    if (run_dir / name).is_dir():
                        shutil.copytree(run_dir / name, target / name, dirs_exist_ok=True)
                LOGGER.info("%s has not finished; its weights are copied so it can resume", run_id)
            if has_weights(target):
                weights[run_id] = target / "best"
            continue
        if not has_weights(run_dir):
            continue
        weights[run_id] = run_dir / "best"
        if always_attached(run_dir) or not needed_later(run_id, target):
            continue
        if free_gb(WORK) < BEST_GB + DISK_MARGIN_GB:
            LOGGER.warning("no room to copy %s/best for a later session", run_id)
            continue
        shutil.copytree(run_dir / "best", target / "best", dirs_exist_ok=True)
        weights[run_id] = target / "best"
        LOGGER.info("%s has scoring still to come; its best/ is copied into this output", run_id)
    return weights


class Runner:
    """Runs the plan inside one session's time and output budget."""

    def __init__(self, base: ModuleType, env: dict[str, str], status: Status) -> None:
        """Keep the Phase 1 helpers, the stage environment, and the status record."""
        self.base = base
        self.env = env
        self.status = status
        self.weights: dict[str, Path] = {}

    # ----- where things are -------------------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        """A run's folder in the working copy of the repo."""
        return REPO / "runs" / run_id

    def finished_run(self, job: Job) -> str | None:
        """Run id that finished for a training job: the batch-32 run or its -ga2 fallback."""
        for run_id in (job.run, fallback_run(job)):
            if run_id and (self.run_dir(run_id) / "finished.json").is_file():
                return run_id
        return None

    def best(self, run_id: str) -> Path | None:
        """Folder holding a run's best weights, in the working folder or an attached input."""
        local = self.run_dir(run_id)
        if has_weights(local):
            return local / "best"
        return self.weights.get(run_id)

    def actual(self, run_id: str) -> str:
        """The run that finished for a planned run id: itself, or its -ga2 fallback."""
        job = TRAIN_JOBS.get(run_id)
        return (self.finished_run(job) if job else None) or run_id

    def scored(self, run_id: str, what: str) -> bool:
        """Whether a run already has its greedy test score, probe score, or maj@8 vote."""
        return self.latest_summary(run_id, what) is not None

    # ----- deciding ---------------------------------------------------------------------------

    def done(self, job: Job) -> bool:
        """True when nothing is left to do for a job."""
        if job.kind == "train":
            run_id = self.finished_run(job)
            return bool(run_id) and self.scored(run_id, "test") and self.scored(run_id, "probe")
        if job.kind == "timing":
            return (self.run_dir(job.run) / "finished.json").is_file()
        if job.kind == "score":
            return self.scored(job.run, "test") and self.scored(job.run, "probe")
        if job.kind == "probe":
            return self.scored(job.run, "probe")
        return self.scored(self.actual(job.run), "maj8")

    def blocked(self, job: Job) -> str | None:
        """Why a job cannot start yet, or None."""
        if job.kind in ("score", "maj8") and job.run != UNTUNED:
            if self.best(self.actual(job.run)) is None:
                return f"no best/ weights for {job.run} yet"
        if job.kind == "train" and job.method == "sft":
            if not (self.run_dir(SFT_TIMING_RUN) / "finished.json").is_file():
                return "the SFT timing run has not finished"
            if read_json(self.run_dir(GRPO_SEED1) / "timing.json") is None:
                return f"{GRPO_SEED1}/timing.json is missing, so the SFT time cap is unknown"
        return None

    def sft_hours(self) -> float:
        """Hours one SFT run should take, never more than its cap of one GRPO run's time.

        Once the timing run has finished, this is the config's steps at the measured step time plus
        a validation and a checkpoint per save, with a margin. Before that it is the cap itself.
        """
        cap = float(
            (read_json(self.run_dir(GRPO_SEED1) / "timing.json") or {}).get(
                "train_hours", HOURS["grpo"]
            )
        )
        times = [
            row["step_time"]
            for row in self.base.read_jsonl(self.run_dir(SFT_TIMING_RUN) / "metrics.jsonl")
            if row.get("step_time") and int(row["step"]) > TIMING_WARMUP_STEPS
        ]
        config = REPO / "configs" / "sft.yaml"
        if not times or not config.is_file():
            return cap
        text = config.read_text(encoding="utf-8")
        steps = int(re.search(r"^\s*max_steps:\s*(\d+)", text, re.M).group(1))  # type: ignore[union-attr]
        save_steps = int(re.search(r"^\s*save_steps:\s*(\d+)", text, re.M).group(1))  # type: ignore[union-attr]
        untuned = read_json(self.run_dir(UNTUNED) / "eval" / "validation_step0.json") or {}
        validation = float(untuned.get("seconds", DEFAULT_VALIDATION_SECONDS))
        seconds = steps * sum(times) / len(times)
        seconds += math.ceil(steps / save_steps) * (validation + CHECKPOINT_SECONDS)
        return min(cap, seconds * SFT_ESTIMATE_MARGIN / 3600)

    def estimate(self, job: Job) -> float:
        """Hours a job should take, including the scoring that follows a training run."""
        if job.kind == "train":
            scoring = HOURS["test"] + HOURS["probe"]
            if self.finished_run(job):
                return scoring
            training = self.sft_hours() if job.method == "sft" else HOURS[job.method]
            return training + EXTRA_HOURS.get(job.run, 0.0) + scoring
        if job.kind == "score":
            return HOURS["test"] + HOURS["probe"]
        return HOURS[job.kind]

    def fits(self, job: Job) -> str | None:
        """Why a job does not fit into this session, or None when it does."""
        used, needed = self.status.hours(), self.estimate(job)
        if used + needed > SESSION_HOURS:
            return (
                f"{used:.1f} h used plus about {needed:.1f} h needed would pass the "
                f"{SESSION_HOURS} h session budget"
            )
        if job.kind == "train" and not self.finished_run(job):
            # A run that resumes already holds a checkpoint and best/, which count toward its peak.
            present = sum(
                self.base.folder_gb(folder)
                for folder in (self.run_dir(job.run), self.run_dir(fallback_run(job)))
                if folder.is_dir()
            )
            free = free_gb(WORK)
            peak = max(0.0, TRAINING_PEAK_GB - present) + DISK_MARGIN_GB
            if free < peak:
                return (
                    f"only {free:.1f} GB of disk is free and a training run needs {peak:.1f} GB "
                    "at its peak"
                )
            size = self.base.folder_gb(WORK)
            if size + BEST_GB > OUTPUT_LIMIT_GB:
                return (
                    f"the output is {size:.1f} GB and another best/ would pass the "
                    f"{OUTPUT_LIMIT_GB} GB limit"
                )
        return None

    # ----- doing ------------------------------------------------------------------------------

    def stage(self, name: str, command: list[str]) -> tuple[int, float]:
        """Run one command in the repo through the Phase 1 stage helper, stopped at STOP_HOURS."""
        left = (STOP_HOURS - self.status.hours()) * 3600
        return self.base.run_stage(
            name, [sys.executable, *command], self.env, timeout=max(left, MIN_STAGE_SECONDS)
        )

    def train_once(self, job: Job, config: str, run_id: str, *, last: bool = True) -> str:
        """Run or resume one training config and record what it left behind.

        Returns ok, OOM (out of GPU memory with a fallback config still to try), or the failure.
        Exit code 2 alone does not mean out of memory, so the run's own record has to say it too.
        """
        script = "train_sft.py" if job.method == "sft" else "train_grpo.py"
        command = [script, "--config", config, "--seed", str(job.seed)]
        if job.method == "sft" and job.kind == "train":
            fit_hours = read_json(self.run_dir(GRPO_SEED1) / "timing.json")["train_hours"]
            command += ["--fit-hours", str(fit_hours), "--timing-run", f"runs/{SFT_TIMING_RUN}"]
        code, seconds = self.stage(run_id, command)
        run_dir = self.run_dir(run_id)
        best = read_json(run_dir / "best" / "score.json") or {}
        timing = read_json(run_dir / "timing.json") or {}
        if code == 0:
            outcome = "ok"
        elif code == EXIT_OOM and self.base.ran_out_of_memory(run_dir):
            outcome = "failed (out of GPU memory)" if last else "OOM"
        elif code < 0 and self.status.hours() >= STOP_HOURS:
            outcome = "stopped (session time limit); it resumes from its checkpoint"
        else:
            outcome = f"failed (exit code {code})"
        self.status.record(
            f"train {run_id}",
            outcome,
            seconds,
            best_step=best.get("step"),
            best_acc_flex=best.get("acc_flex"),
            train_hours=timing.get("train_hours"),
            peak_reserved_gb=self.base.run_peak_gb(run_dir),
        )
        return outcome

    def run_train(self, job: Job) -> None:
        """Train a run (with its out-of-memory fallback), drop its checkpoints, and score it."""
        run_id = self.finished_run(job)
        if run_id is None:
            run_id = self.train_with_fallback(job)
        if run_id is None:
            return
        checkpoints = self.run_dir(run_id) / "checkpoints"
        if checkpoints.is_dir():
            shutil.rmtree(checkpoints)
            LOGGER.info("%s finished; its checkpoints are deleted and best/ is kept", run_id)
        self.run_score(run_id)

    def train_with_fallback(self, job: Job) -> str | None:
        """Run id that finished training in this session, or None when none did."""
        fallback_id = fallback_run(job)
        failed_before = (REPO / "runs" / "failed" / job.run).exists()
        resumed_fallback = self.run_dir(fallback_id).is_dir()
        if not (failed_before or resumed_fallback):
            outcome = self.train_once(job, job.config, job.run, last=False)
            if outcome == "ok":
                return job.run
            if outcome != "OOM":
                return None
            kept = self.base.archive_failed_run(job.run)
            LOGGER.warning(
                "%s ran out of GPU memory; its logs are in %s and %s starts from step 0",
                job.run,
                kept,
                fallback_id,
            )
            reason = self.fits(job)
            if reason is not None:
                self.status.record(f"train {fallback_id}", f"not started ({reason})", 0.0)
                return None
        outcome = self.train_once(job, job.fallback, fallback_id)
        return fallback_id if outcome == "ok" else None

    def run_timing(self, job: Job) -> None:
        """The 20-step SFT timing run."""
        self.train_once(job, job.config, job.run)

    def run_score(self, run_id: str) -> None:
        """Greedy test score (once) and probe score for a run's best/ weights."""
        best = self.best(run_id)
        if best is None:
            self.status.record(f"score {run_id}", "failed (no best/ weights)", 0.0)
            return
        for what, flag, key in (("test", "--final", "subsets"), ("probe", "--probe", "acc_flex")):
            if self.scored(run_id, what):
                continue
            code, seconds = self.stage(
                f"{what}-{run_id}", ["evaluate.py", "--checkpoint", str(best), flag]
            )
            summary = self.latest_summary(run_id, what) or {}
            detail = (
                {"acc_flex_1219": summary.get(key, {}).get("primary_1219", {}).get("acc_flex")}
                if what == "test"
                else {"probe_acc": summary.get(key)}
            )
            self.status.record(
                f"{what} {run_id}", "ok" if code == 0 else "failed", seconds, **detail
            )

    def run_probe(self, job: Job) -> None:
        """Probe score for the untuned model."""
        code, seconds = self.stage(f"probe-{job.run}", ["evaluate.py", "--probe"])
        summary = self.latest_summary(job.run, "probe") or {}
        self.status.record(
            job.name, "ok" if code == 0 else "failed", seconds, probe_acc=summary.get("acc_flex")
        )

    def run_maj8(self, job: Job) -> None:
        """maj@8 vote on the test split for the untuned model or a run's best/ weights."""
        run_id = self.actual(job.run)
        command = ["evaluate.py", "--final", "--maj8"]
        if run_id != UNTUNED:
            command += ["--checkpoint", str(self.best(run_id))]
        code, seconds = self.stage(f"maj8-{run_id}", command)
        summary = self.latest_summary(run_id, "maj8") or {}
        self.status.record(
            job.name,
            "ok" if code == 0 else "failed",
            seconds,
            maj8_1219=summary.get("subsets", {}).get("primary_1219", {}).get("acc_maj"),
        )

    def latest_summary(self, run_id: str, what: str) -> dict[str, Any] | None:
        """Summary JSON of a run's test, probe, or maj@8 pass, when it exists."""
        path = score_file(self.run_dir(run_id), what)
        return read_json(path) if path else None

    def run_plan(self) -> None:
        """Go through the plan once, doing every job that is ready and fits."""
        for job in PLAN:
            if self.done(job):
                self.status.record(job.name, "skipped (done earlier)", 0.0)
                continue
            reason = self.blocked(job)
            if reason is not None:
                self.status.record(job.name, f"waiting ({reason})", 0.0)
                continue
            reason = self.fits(job)
            if reason is not None:
                self.status.record(job.name, f"not started ({reason})", 0.0)
                continue
            LOGGER.info("job %s starting, about %.1f h", job.name, self.estimate(job))
            handler = {
                "train": self.run_train,
                "timing": self.run_timing,
                "score": lambda j: self.run_score(j.run),
                "probe": self.run_probe,
                "maj8": self.run_maj8,
            }[job.kind]
            handler(job)


def fallback_run(job: Job) -> str:
    """Run id of a training job's -ga2 fallback, or an empty string when it has none."""
    return f"{Path(job.fallback).stem}-s{job.seed}" if job.fallback else ""


def earlier_hours(
    recorded: list[dict[str, Any]], earlier: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Hour records for earlier Phase 2 sessions that t4_hours.json lacks, from the status record.

    The hours come from each session's start and end time, which is how this session counts its own.
    """
    known = {session.get("started") for session in recorded}
    added = []
    for session in earlier:
        if session.get("started") in known or not session.get("ended"):
            continue
        seconds = (
            datetime.fromisoformat(session["ended"]) - datetime.fromisoformat(session["started"])
        ).total_seconds()
        added.append(
            {
                "started": session["started"],
                "ended": session["ended"],
                "gpus": session.get("gpus", []),
                "hours": round(seconds / 3600, 3),
                "phase": 2,
                "job_minutes": {job["name"]: job["minutes"] for job in session.get("jobs", [])},
                "rebuilt_from": "phase2_status.json",
            }
        )
    return added


def record_hours(status: Status, gpus: list[str]) -> None:
    """Append this session's wall-clock GPU hours to results/t4_hours.json.

    An earlier Phase 2 session missing from the file is put back from the status record first, so a
    file that an older output overwrote heals in the next session.
    """
    if not REPO.is_dir():
        return
    path = REPO / "results" / "t4_hours.json"
    hours = read_json(path) or {"sessions": []}
    try:
        hours["sessions"].extend(earlier_hours(hours["sessions"], status.earlier))
    except Exception as exc:  # this session's own hours still have to be saved
        LOGGER.warning("earlier sessions were not put back into %s: %r", path, exc)
    hours["sessions"].append(
        {
            "started": status.session["started"],
            "ended": now(),
            "gpus": gpus,
            "hours": round(status.hours(), 3),
            "phase": 2,
            "job_minutes": {job["name"]: job["minutes"] for job in status.session["jobs"]},
        }
    )
    hours["sessions"].sort(key=lambda session: str(session.get("started", "")))
    hours["total_session_hours"] = round(sum(s["hours"] for s in hours["sessions"]), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hours, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "this session used %.2f GPU hours; all sessions %.2f",
        status.hours(),
        hours["total_session_hours"],
    )


def main() -> None:
    """Run every job that fits and leave a status record whatever happens."""
    setup_logging()
    status = Status()
    gpus: list[str] = []
    base: ModuleType | None = None
    try:
        try:
            base = load_phase1_helpers()
            base.unpack(base.find_code())
        finally:
            # Whatever stops this session, its output has to pass the earlier results on, because
            # the next session attaches nothing older.
            weights = restore_outputs()
            status.load_earlier()
        status.session["code_commit"] = code_commit()
        if len(status.earlier) < EARLIER_SESSIONS:
            raise base.StageError(
                f"{len(status.earlier)} earlier sessions are on record and {EARLIER_SESSIONS} are "
                "expected, so an earlier output of this kernel is not attached"
            )
        missing = missing_phase2_code()
        if missing:
            raise base.StageError(
                f"the attached code (commit {code_commit()}) is older than this runner; it lacks "
                f"{missing}"
            )
        runner = Runner(base, base.child_env(), status)
        runner.weights = weights
        status.session["weights_from"] = {run: str(path) for run, path in runner.weights.items()}
        gpus = base.gpu_inventory()
        status.session["gpus"] = gpus
        LOGGER.info("GPUs: %s; free disk %.1f GB", gpus, shutil.disk_usage(WORK).free / 1e9)
        if not gpus:
            raise base.StageError("no GPU visible; the kernel needs the T4 accelerator")
        base.install_pins(runner.env, status)
        code, seconds = runner.stage("pytest", ["-m", "pytest", "-q"])
        status.record("pytest", "ok" if code == 0 else "failed", seconds)
        if code != 0:
            raise base.StageError("tests failed")
        runner.run_plan()
        code, seconds = runner.stage("report", ["evaluate.py", "--report"])
        status.record("report", "ok" if code == 0 else "failed", seconds)
        failed = [j["name"] for j in status.session["jobs"] if j["outcome"].startswith("failed")]
        left = [
            j["name"]
            for j in status.session["jobs"]
            if j["outcome"].startswith(("not started", "waiting", "stopped"))
        ]
        outcome = "finished" if not failed else f"finished with failed jobs {failed}"
        status.session["outcome"] = outcome + (f"; left for a later session {left}" if left else "")
    except Exception as exc:
        # Any stop or crash still has to leave the status record and the output behind.
        stage_error = base is not None and isinstance(exc, base.StageError)
        if stage_error:
            LOGGER.error("stopping: %s", exc)
        else:
            LOGGER.exception("runner crashed")
        status.session["outcome"] = f"stopped: {exc}" if stage_error else f"crashed: {exc!r}"
    finally:
        status.session["ended"] = now()
        status.save()
        record_hours(status, gpus)
        if REPO.is_dir() and base is not None:
            size = base.folder_gb(WORK)
            log = LOGGER.warning if size > OUTPUT_LIMIT_GB else LOGGER.info
            log("output under %s is %.1f GB", WORK, size)
            summary = REPO / "results" / "summary.csv"
            if summary.is_file():
                LOGGER.info("results/summary.csv:\n%s", summary.read_text(encoding="utf-8"))
        LOGGER.info("outcome: %s", status.session["outcome"])
        LOGGER.info("status record: %s", status.path())


if __name__ == "__main__":
    main()
