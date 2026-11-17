"""Phase 1 on one Kaggle T4: tests, untuned validation, sanity run, GRPO seed 1, untuned test score.

Kaggle runs this as a script kernel with the private dataset adesolanke/grpo-gsm8k-code attached. It
unpacks the code to /kaggle/working/grpo-gsm8k, installs the pinned versions wherever the image
differs, and runs each stage as its own process so GPU memory is released between stages. Only GPU 0
is used. Everything it writes stays under /kaggle/working, which Kaggle keeps as the version's
output.

The kernel always ends normally so the output survives a failed stage. Read
grpo-gsm8k/results/phase1_status.json or the end of the log to see what happened. A session that ran
out of time can continue in a new version with this kernel's earlier output attached as an input.
Finished stages are then skipped and the GRPO run resumes from its last checkpoint.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO = WORK / "grpo-gsm8k"
LOG_DIR = WORK / "logs"
TARBALL = "grpo-gsm8k-code.tar.gz"
CODE_MARKERS = ("train_grpo.py", "rewards.py", "evaluate.py", "data/splits.json")
SEARCH_DEPTH = 6
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 1
SANITY_CONFIG = "configs/grpo-sanity.yaml"
MAIN_CONFIG = "configs/grpo-g8.yaml"
SANITY_RUN = f"grpo-sanity-s{SEED}"
MAIN_RUN = f"grpo-g8-s{SEED}"
# The spec pins torch 2.11.0 built for CUDA 12.8; this index serves that build.
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
EXIT_SANITY_FAIL = 4
OUTPUT_WARN_GB = 18.0

LOGGER = logging.getLogger("phase1")


class StageError(RuntimeError):
    """A stage failed in a way that makes the later stages pointless."""


class Status:
    """Stage outcomes, saved after every change so a lost session still leaves a record."""

    def __init__(self) -> None:
        """Start an empty record for this session."""
        self.data: dict[str, Any] = {"started": now(), "stages": [], "outcome": "running"}
        self.started = time.monotonic()

    def path(self) -> Path:
        """Inside the repo's results/ once the code is unpacked, else at the top of the output."""
        if REPO.is_dir():
            return REPO / "results" / "phase1_status.json"
        return WORK / "phase1_status.json"

    def record(self, name: str, outcome: str, seconds: float, **detail: Any) -> None:
        """Add one stage outcome and save."""
        self.data["stages"].append(
            {"name": name, "outcome": outcome, "minutes": round(seconds / 60, 1), **detail}
        )
        self.save()

    def save(self) -> None:
        """Write the record atomically."""
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def now() -> str:
    """UTC timestamp for records."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def setup_logging() -> None:
    """Timestamped runner log lines to stdout and to /kaggle/working/phase1.log."""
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
    file_handler = logging.FileHandler(WORK / "phase1.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


def walk_inputs() -> list[Path]:
    """Every folder under /kaggle/input down to a fixed depth (attached inputs can be symlinks)."""
    folders = []
    for dirpath, dirnames, _ in os.walk(INPUT, followlinks=True):
        folder = Path(dirpath)
        if len(folder.relative_to(INPUT).parts) >= SEARCH_DEPTH:
            dirnames[:] = []
        folders.append(folder)
    return sorted(folders)


def find_code() -> Path:
    """The code tarball, or the folder Kaggle unpacked it into when the dataset was uploaded."""
    folders = walk_inputs()
    tarballs = [folder / TARBALL for folder in folders if (folder / TARBALL).is_file()]
    if tarballs:
        return tarballs[0]
    unpacked = [f for f in folders if all((f / marker).is_file() for marker in CODE_MARKERS)]
    # An earlier output of this kernel also holds a code copy, so the dataset's own copy goes first.
    unpacked.sort(key=lambda f: "grpo-gsm8k-code" not in str(f))
    if unpacked:
        return unpacked[0]
    raise StageError(f"neither {TARBALL} nor an unpacked copy of it is under {INPUT}")


def unpack(source: Path) -> None:
    """Copy the code into /kaggle/working/grpo-gsm8k, leaving any runs/ and results/ in place."""
    with tempfile.TemporaryDirectory() as tmp:
        if source.is_file():
            with tarfile.open(source) as archive:
                archive.extractall(tmp, filter="data")
            code = Path(tmp) / "grpo-gsm8k"
        else:
            code = source
        if not all((code / marker).is_file() for marker in CODE_MARKERS):
            raise StageError(f"{source} does not hold the project code")
        shutil.copytree(code, REPO, dirs_exist_ok=True)
    commit = "unknown"
    archival = REPO / ".git_archival.txt"
    if archival.is_file():
        commit = archival.read_text(encoding="utf-8").partition("node:")[2].strip() or commit
    LOGGER.info("code from %s unpacked to %s (commit %s)", source, REPO, commit)


def restore_previous_outputs() -> list[str]:
    """Copy runs/ and results/ from an attached earlier output of this kernel, to resume."""
    restored = []
    for folder in walk_inputs():
        if folder.name != "grpo-gsm8k" or not (folder / "runs").is_dir():
            continue
        for part in ("runs", "results"):
            if (folder / part).is_dir():
                shutil.copytree(folder / part, REPO / part, dirs_exist_ok=True)
        restored.append(str(folder))
        LOGGER.info("restored runs/ and results/ from %s", folder)
    return restored


def gpu_inventory() -> list[str]:
    """GPU name, memory, and driver per visible GPU, from nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def child_env() -> dict[str, str]:
    """Environment for every stage: GPU 0 only, unbuffered output, no progress bars."""
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        TQDM_DISABLE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        # The 384-token run sits closer to the T4's 15 GB than the 320-token pilot did; expandable
        # segments cut allocator fragmentation without changing any computation.
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    return env


def run_stage(name: str, command: list[str], env: dict[str, str]) -> tuple[int, float]:
    """Run one command in the repo, echo its output to the kernel log, and keep a stage log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("stage %s starting: %s", name, " ".join(command))
    start = time.monotonic()
    with (LOG_DIR / f"{name}.log").open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            print(line, end="", flush=True)
        code = process.wait()
    seconds = time.monotonic() - start
    LOGGER.info("stage %s ended with exit code %d after %.1f min", name, code, seconds / 60)
    return code, seconds


def read_pins(path: Path) -> dict[str, str]:
    """Package name to exact version from requirements.txt; every line must be an == pin."""
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, separator, version = line.partition("==")
        if not separator:
            raise StageError(f"requirements.txt line is not an exact pin: {line}")
        pins[name.strip().lower()] = version.strip()
    return pins


def installed_version(name: str) -> str | None:
    """Installed version of a distribution without its local label (2.11.0+cu128 reads 2.11.0)."""
    try:
        return metadata.version(name).split("+", 1)[0]
    except metadata.PackageNotFoundError:
        return None


def install_pins(env: dict[str, str], status: Status) -> None:
    """Install requirements.txt where the image differs, then check the stack on the GPU."""
    pins = read_pins(REPO / "requirements.txt")
    differ = {
        name: f"{installed_version(name)} -> {version}"
        for name, version in pins.items()
        if installed_version(name) != version
    }
    if differ:
        LOGGER.info("image differs from the pins: %s", differ)
        command = [sys.executable, "-m", "pip", "install", "--no-input", "--progress-bar", "off"]
        command += ["-r", str(REPO / "requirements.txt")]
        if "torch" in differ:
            command += ["--extra-index-url", TORCH_INDEX]
        code, seconds = run_stage("pip-install", command, env)
        status.record("pip-install", "ok" if code == 0 else "failed", seconds, changed=differ)
        if code != 0:
            raise StageError("pip install of the pinned versions failed")
        if "torch" in differ:
            # The image's torchvision and torchaudio are built for its own torch and break on import
            # against another one; nothing in this project uses them.
            extras = [name for name in ("torchvision", "torchaudio") if installed_version(name)]
            if extras:
                run_stage(
                    "pip-uninstall", [sys.executable, "-m", "pip", "uninstall", "-y", *extras], env
                )
    else:
        LOGGER.info("image already matches every pin in requirements.txt")
        status.record("pip-install", "skipped", 0.0, changed={})
    check = (
        "import torch, transformers, trl, datasets, accelerate; "
        "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', "
        "transformers.__version__, 'trl', trl.__version__, 'datasets', datasets.__version__, "
        "'accelerate', accelerate.__version__); "
        "assert torch.cuda.is_available(), 'CUDA is not available'; "
        "print('gpu', torch.cuda.get_device_name(0), "
        "'sum', torch.ones(4, device='cuda').sum().item())"
    )
    code, seconds = run_stage("stack-check", [sys.executable, "-c", check], env)
    status.record("stack-check", "ok" if code == 0 else "failed", seconds)
    if code != 0:
        raise StageError("the pinned stack does not import or cannot reach the GPU")


def read_json(path: Path) -> Any:
    """Parse a JSON file, or None when it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_untuned_validation(env: dict[str, str], status: Status) -> None:
    """Score the untuned model on the 300 validation problems."""
    if (REPO / "runs/untuned/eval/validation_step0.json").is_file():
        status.record("untuned-validation", "skipped (already scored)", 0.0)
        return
    command = [sys.executable, "evaluate.py", "--checkpoint", BASE_MODEL]
    code, seconds = run_stage("untuned-validation", command, env)
    summary = read_json(REPO / "runs/untuned/eval/validation_step0.json") or {}
    status.record(
        "untuned-validation",
        "ok" if code == 0 else "failed",
        seconds,
        acc_flex=summary.get("acc_flex"),
        acc_strict=summary.get("acc_strict"),
        seconds_per_problem=summary.get("seconds_per_problem"),
    )
    if code != 0:
        raise StageError("untuned validation failed")


def run_sanity(env: dict[str, str], status: Status) -> bool:
    """Run the 30-step sanity config; True when it passes the spec's reward-gain criterion."""
    verdict_path = REPO / "runs" / SANITY_RUN / "sanity.json"
    earlier = read_json(verdict_path)
    if earlier is not None:
        status.record("sanity", f"{earlier['verdict']} (recorded earlier)", 0.0, **earlier)
        return earlier["verdict"] == "PASS"
    command = [sys.executable, "train_grpo.py", "--config", SANITY_CONFIG, "--seed", str(SEED)]
    code, seconds = run_stage("sanity", command, env)
    verdict = read_json(verdict_path)
    if code not in (0, EXIT_SANITY_FAIL) or verdict is None:
        status.record("sanity", "failed", seconds, exit_code=code)
        raise StageError(f"the sanity run crashed (exit code {code})")
    status.record("sanity", verdict["verdict"], seconds, **verdict)
    LOGGER.info(
        "SANITY %s: steps %s mean %.4f vs steps %s mean %.4f, gain %.4f (needs %.2f)",
        verdict["verdict"],
        verdict["late_steps"],
        verdict["late_mean"],
        verdict["early_steps"],
        verdict["early_mean"],
        verdict["gain"],
        verdict["min_gain"],
    )
    return verdict["verdict"] == "PASS"


def run_main(env: dict[str, str], status: Status) -> None:
    """Run or resume the 300-step GRPO seed 1 run; a failure is recorded, not fatal."""
    run_dir = REPO / "runs" / MAIN_RUN
    if (run_dir / "finished.json").is_file():
        status.record("grpo-g8-s1", "skipped (finished earlier)", 0.0)
        return
    command = [sys.executable, "train_grpo.py", "--config", MAIN_CONFIG, "--seed", str(SEED)]
    code, seconds = run_stage("grpo-g8-s1", command, env)
    best = read_json(run_dir / "best" / "score.json") or {}
    timing = read_json(run_dir / "timing.json") or {}
    status.record(
        "grpo-g8-s1",
        "ok" if code == 0 else f"failed (exit code {code})",
        seconds,
        best_step=best.get("step"),
        best_acc_flex=best.get("acc_flex"),
        train_hours=timing.get("train_hours"),
    )


def run_untuned_final(env: dict[str, str], status: Status) -> None:
    """Score the untuned model once on the test split; the GRPO test score waits for Phase 2."""
    summary_path = REPO / "runs/untuned/eval/test_step0.json"
    if summary_path.is_file():
        status.record("untuned-test", "skipped (already scored)", 0.0)
        return
    command = [sys.executable, "evaluate.py", "--checkpoint", BASE_MODEL, "--final"]
    code, seconds = run_stage("untuned-test", command, env)
    summary = read_json(summary_path) or {}
    primary = summary.get("subsets", {}).get("primary_1219", {})
    status.record(
        "untuned-test",
        "ok" if code == 0 else "failed",
        seconds,
        acc_flex_1219=primary.get("acc_flex"),
        acc_strict_1219=primary.get("acc_strict"),
        acc_flex_1319=summary.get("acc_flex"),
    )


def folder_gb(path: Path) -> float:
    """Total size of the files under a folder in GB."""
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())
    return total / 1e9


def record_hours(status: Status, gpus: list[str]) -> None:
    """Append this session's wall-clock GPU hours to results/t4_hours.json."""
    if not REPO.is_dir():
        return
    path = REPO / "results" / "t4_hours.json"
    hours = read_json(path) or {"sessions": []}
    session_hours = (time.monotonic() - status.started) / 3600
    hours["sessions"].append(
        {
            "started": status.data["started"],
            "ended": now(),
            "gpus": gpus,
            "hours": round(session_hours, 3),
            "stage_minutes": {stage["name"]: stage["minutes"] for stage in status.data["stages"]},
        }
    )
    hours["total_session_hours"] = round(sum(s["hours"] for s in hours["sessions"]), 3)
    timing = read_json(REPO / "runs" / MAIN_RUN / "timing.json")
    if timing is not None:
        hours["grpo_g8_s1_train_hours"] = timing["train_hours"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hours, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "this session used %.2f GPU hours; all sessions %.2f",
        session_hours,
        hours["total_session_hours"],
    )


def main() -> None:
    """Run every Phase 1 stage in order and leave a status record whatever happens."""
    setup_logging()
    status = Status()
    gpus: list[str] = []
    try:
        unpack(find_code())
        status.data["restored_from"] = restore_previous_outputs()
        gpus = gpu_inventory()
        status.data["gpus"] = gpus
        LOGGER.info("GPUs: %s; free disk %.1f GB", gpus, shutil.disk_usage(WORK).free / 1e9)
        if not gpus:
            raise StageError("no GPU visible; the kernel needs the T4 accelerator")
        env = child_env()
        install_pins(env, status)
        code, seconds = run_stage("pytest", [sys.executable, "-m", "pytest", "-q"], env)
        status.record("pytest", "ok" if code == 0 else "failed", seconds)
        if code != 0:
            raise StageError("tests failed")
        run_untuned_validation(env, status)
        if not run_sanity(env, status):
            raise StageError("sanity run FAIL: steps 21 to 30 did not beat steps 1 to 10 by 0.15")
        run_main(env, status)
        run_untuned_final(env, status)
        failed = [s["name"] for s in status.data["stages"] if s["outcome"].startswith("failed")]
        status.data["outcome"] = f"finished with failed stages {failed}" if failed else "finished"
    except StageError as exc:
        LOGGER.error("stopping: %s", exc)
        status.data["outcome"] = f"stopped: {exc}"
    except Exception as exc:
        # Any crash still has to leave the status record and the output behind.
        LOGGER.exception("runner crashed")
        status.data["outcome"] = f"crashed: {exc!r}"
    finally:
        status.data["ended"] = now()
        status.save()
        record_hours(status, gpus)
        if REPO.is_dir():
            size = folder_gb(WORK)
            log = LOGGER.warning if size > OUTPUT_WARN_GB else LOGGER.info
            log("output under %s is %.1f GB", WORK, size)
            summary = REPO / "results" / "summary.csv"
            if summary.is_file():
                LOGGER.info("results/summary.csv:\n%s", summary.read_text(encoding="utf-8"))
        LOGGER.info("outcome: %s", status.data["outcome"])
        LOGGER.info("status record: %s", status.path())


if __name__ == "__main__":
    main()
