"""Helpers shared by every entry point: seeding, configs, logging, versions, and result files."""

from __future__ import annotations

import csv
import difflib
import enum
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import sys
import types
import typing
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
import yaml

REPO_ROOT = Path(__file__).resolve().parent
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"
SUMMARY_COLUMNS = (
    "run_id",
    "method",
    "seed",
    "best_step",
    "acc_flex_1219",
    "acc_strict_1219",
    "acc_flex_1319",
    "format_rate",
    "mean_len",
    "trunc_rate",
    "maj8",
    "probe_acc",
    "t4_hours",
)
TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "datasets",
    "accelerate",
    "numpy",
    "pyyaml",
    "tensorboard",
)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

SEED_SUFFIX = re.compile(r"-s(\d+)$")

REWARD_NAMES = ("main", "format")
TOP_LEVEL_KEYS = ("model", "reward", "data", "trainer", "eval")
DATA_REQUIRED = ("split_file",)
DATA_OPTIONAL = ("subset",)
EVAL_REQUIRED = ("batch_size", "max_new_tokens")
EVAL_OPTIONAL = ("limit", "reward_gain")
REWARD_GAIN_KEYS = ("early_steps", "late_steps", "min_gain")

LOGGER = logging.getLogger("utils")


class ConfigError(ValueError):
    """A run config that breaks the schema; the message lists every problem found."""


def set_seed(seed: int) -> None:
    """Seed Python's random, NumPy, PyTorch (every device), and transformers from one integer."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    transformers.set_seed(seed)


def setup_logging(log_file: Path | None = None) -> None:
    """Send timestamped log lines to stdout and, when given, append them to `log_file`.

    transformers and datasets attach their own stderr handlers; those are dropped here so library
    warnings appear once, with the same timestamps, and also reach the run's log file.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    transformers.utils.logging.disable_default_handler()
    transformers.utils.logging.enable_propagation()
    library = logging.getLogger("datasets")
    for handler in list(library.handlers):
        library.removeHandler(handler)
    library.propagate = True
    logging.captureWarnings(True)


def pick_device() -> torch.device:
    """CUDA when present (Kaggle), then Apple MPS (the M4 Max laptop), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    """Human-readable accelerator name, such as "Tesla T4" or "Apple MPS"."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple MPS"
    return "CPU"


def peak_memory_gb() -> dict[str, float | None]:
    """Peak CUDA memory so far in GB (1e9 bytes), as held by tensors and as reserved from the GPU.

    The reserved figure is what the process actually occupied, so it is the one to compare with the
    card's capacity. Both are None when not on CUDA.
    """
    if not torch.cuda.is_available():
        return {"peak_allocated_gb": None, "peak_reserved_gb": None}
    return {
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }


def is_out_of_memory(exc: BaseException) -> bool:
    """True for CUDA out-of-memory errors and for the RuntimeError that MPS raises instead."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def library_versions() -> dict[str, str]:
    """Versions of Python, the tracked packages, CUDA, and the accelerator, for frozen configs."""
    versions = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    versions["torch_cuda"] = torch.version.cuda or "none"
    versions["device"] = device_name(pick_device())
    return versions


def git_commit() -> str:
    """Commit of the code in use, with "-dirty" when tracked files changed since that commit.

    A checkout reads it from git. The Kaggle tarball is made with `git archive`, which writes the
    commit into .git_archival.txt, so that file is the fallback when there is no .git folder.
    """
    if (REPO_ROOT / ".git").exists():
        try:
            head = _git("rev-parse", "HEAD")
            dirty = _git("status", "--porcelain", "--untracked-files=no")
            return f"{head}-dirty" if dirty else head
        except (OSError, subprocess.CalledProcessError) as exc:
            LOGGER.warning("git commit lookup failed: %s", exc)
    archival = REPO_ROOT / ".git_archival.txt"
    if archival.is_file():
        for line in archival.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            value = value.strip()
            if key.strip() == "node" and value and not value.startswith("$Format"):
                return value
    return "unknown"


def _git(*args: str) -> str:
    """Run one git command in the repo and return its stripped stdout."""
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def run_id_for(config_path: str | Path, seed: int) -> str:
    """Run id convention from the spec: config file name plus seed, e.g. grpo-g8-s1."""
    return f"{Path(config_path).stem}-s{seed}"


def counted_runs(runs_dir: Path, pattern: re.Pattern[str]) -> list[Path]:
    """Run folders fitting `pattern`, in name order, with one folder for each seed.

    A run that goes out of memory is started again from step 0 under its -ga2 config. When both
    folders exist the rerun is that seed's run, unless the original finished and the rerun did not.
    """
    if not runs_dir.is_dir():
        return []
    names = {path.name for path in runs_dir.iterdir() if path.is_dir()}

    def finished(name: str) -> bool:
        """Whether a run wrote its finished.json."""
        return (runs_dir / name / "finished.json").is_file()

    counted = []
    for name in sorted(names):
        rerun = SEED_SUFFIX.sub(r"-ga2-s\1", name)
        original = name.replace("-ga2-s", "-s")
        if not pattern.fullmatch(name):
            continue
        if rerun != name and rerun in names and not (finished(name) and not finished(rerun)):
            continue  # its rerun stands in for it
        if original != name and original in names and finished(original) and not finished(name):
            continue  # a stray rerun folder beside an original that finished
        counted.append(runs_dir / name)
    return counted


def write_json(path: Path, obj: Any) -> None:
    """Write JSON atomically, so a crash never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write one JSON object per line, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    """Append one JSON object as a line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read every non-empty line of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_yaml(path: Path) -> Any:
    """Parse a YAML file."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_yaml(path: Path, obj: Any) -> None:
    """Write YAML atomically, keeping key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def load_config(
    path: Path,
    *,
    trainer_fields: Mapping[str, Any],
    required_trainer: Iterable[str],
    reserved_trainer: Iterable[str],
) -> dict[str, Any]:
    """Load a run config and validate it, raising ConfigError with every problem it finds."""
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    return validate_config(
        load_yaml(path),
        source=str(path),
        trainer_fields=trainer_fields,
        required_trainer=required_trainer,
        reserved_trainer=reserved_trainer,
    )


def validate_config(
    raw: Any,
    *,
    source: str,
    trainer_fields: Mapping[str, Any],
    required_trainer: Iterable[str],
    reserved_trainer: Iterable[str],
) -> dict[str, Any]:
    """Check a parsed config against the schema (model, reward, data, trainer, eval).

    `trainer_fields` maps each trainer config field (GRPOConfig for GRPO) to its type annotation, so
    unknown trainer keys and wrongly typed values are caught here rather than deep inside the
    trainer. Keys in `reserved_trainer` are set by the training script and may not appear in YAML.
    """
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{source}: the top level must be a mapping with keys {list(TOP_LEVEL_KEYS)}"
        )
    errors: list[str] = []
    _check_keys(raw, TOP_LEVEL_KEYS, (), "", errors)

    model = raw.get("model")
    if "model" in raw and not (isinstance(model, str) and model):
        errors.append("model must be a non-empty model id or path")
    if "reward" in raw and raw.get("reward") not in REWARD_NAMES:
        errors.append(f"reward must be one of {list(REWARD_NAMES)}, got {raw.get('reward')!r}")

    data = raw.get("data")
    if "data" in raw:
        if isinstance(data, dict):
            _check_keys(data, DATA_REQUIRED, DATA_OPTIONAL, "data.", errors)
            if "split_file" in data and not isinstance(data["split_file"], str):
                errors.append("data.split_file must be a path string")
            _check_optional_positive_int(data, "subset", "data.", errors)
        else:
            errors.append("data must be a mapping")

    trainer = raw.get("trainer")
    if "trainer" in raw:
        if isinstance(trainer, dict):
            _check_trainer(trainer, trainer_fields, required_trainer, reserved_trainer, errors)
        else:
            errors.append("trainer must be a mapping of trainer config fields")

    evaluation = raw.get("eval")
    if "eval" in raw:
        if isinstance(evaluation, dict):
            _check_eval(evaluation, errors)
        else:
            errors.append("eval must be a mapping")

    if errors:
        details = "\n  - ".join(errors)
        raise ConfigError(f"{source} breaks the config schema:\n  - {details}")
    return raw


def _check_keys(
    section: Mapping[str, Any],
    required: Iterable[str],
    optional: Iterable[str],
    prefix: str,
    errors: list[str],
) -> None:
    """Record missing required keys and unknown keys, suggesting the closest valid name."""
    required = tuple(required)
    allowed = set(required) | set(optional)
    for key in required:
        if key not in section:
            errors.append(f"missing key {prefix}{key}")
    for key in section:
        if key not in allowed:
            errors.append(f"unknown key {prefix}{key}{_suggest(str(key), allowed)}")


def _suggest(key: str, candidates: Iterable[str]) -> str:
    """A ' (did you mean ...)' hint for a misspelled key, or an empty string."""
    close = difflib.get_close_matches(key, list(candidates), n=1)
    return f" (did you mean {close[0]}?)" if close else ""


def _check_optional_positive_int(
    section: Mapping[str, Any], key: str, prefix: str, errors: list[str]
) -> None:
    """Allow a missing or null value, otherwise require a positive integer."""
    value = section.get(key)
    if value is not None and not _is_positive_int(value):
        errors.append(f"{prefix}{key} must be a positive integer or null, got {value!r}")


def _is_positive_int(value: Any) -> bool:
    """True for ints above zero (bools excluded)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _check_trainer(
    trainer: Mapping[str, Any],
    trainer_fields: Mapping[str, Any],
    required_trainer: Iterable[str],
    reserved_trainer: Iterable[str],
    errors: list[str],
) -> None:
    """Validate the trainer section against the trainer config's own fields."""
    reserved = set(reserved_trainer)
    for key in trainer:
        if key in reserved:
            errors.append(f"trainer.{key} is set by the training script; remove it from the config")
        elif key not in trainer_fields:
            errors.append(f"unknown key trainer.{key}{_suggest(str(key), trainer_fields)}")
        elif not _matches_type(trainer_fields[key], trainer[key]):
            errors.append(
                f"trainer.{key} has the wrong type ({type(trainer[key]).__name__}); "
                f"expected {trainer_fields[key]}"
            )
    for key in required_trainer:
        if key not in trainer:
            errors.append(f"missing key trainer.{key}")
    for key in ("bf16", "fp16"):
        if key in trainer and trainer[key] is not False:
            errors.append(
                f"trainer.{key} must be false; the T4 cannot run bf16 and training is float32"
            )
    if trainer.get("save_strategy", "steps") != "no" and "save_steps" not in trainer:
        errors.append("missing key trainer.save_steps (required unless save_strategy is 'no')")


def _check_eval(evaluation: Mapping[str, Any], errors: list[str]) -> None:
    """Validate the eval section, including the optional sanity criterion."""
    _check_keys(evaluation, EVAL_REQUIRED, EVAL_OPTIONAL, "eval.", errors)
    for key in EVAL_REQUIRED:
        if key in evaluation and not _is_positive_int(evaluation[key]):
            errors.append(f"eval.{key} must be a positive integer, got {evaluation[key]!r}")
    _check_optional_positive_int(evaluation, "limit", "eval.", errors)
    gain = evaluation.get("reward_gain")
    if gain is None:
        return
    if not isinstance(gain, dict):
        errors.append("eval.reward_gain must be a mapping")
        return
    _check_keys(gain, REWARD_GAIN_KEYS, (), "eval.reward_gain.", errors)
    for key in ("early_steps", "late_steps"):
        window = gain.get(key)
        if key in gain and not _is_step_window(window):
            errors.append(
                f"eval.reward_gain.{key} must be [first, last] with 1 <= first <= last, "
                f"got {window!r}"
            )
    min_gain = gain.get("min_gain")
    if "min_gain" in gain and (isinstance(min_gain, bool) or not isinstance(min_gain, int | float)):
        errors.append(f"eval.reward_gain.min_gain must be a number, got {min_gain!r}")


def _is_step_window(window: Any) -> bool:
    """True for [first, last] lists of step numbers with 1 <= first <= last."""
    return (
        isinstance(window, list)
        and len(window) == 2
        and all(_is_positive_int(step) for step in window)
        and window[0] <= window[1]
    )


def _matches_type(annotation: Any, value: Any) -> bool:
    """Whether a YAML value fits a dataclass field annotation such as `float` or `int | None`.

    YAML reads `3e-6` as a string, so this check is what turns that easy mistake into a startup
    error. Annotations it cannot interpret are accepted and left to the config class itself.
    """
    if isinstance(annotation, str) or annotation is Any:
        return True
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        return any(_matches_type(arg, value) for arg in typing.get_args(annotation))
    if annotation is type(None):
        return value is None
    if origin is not None:
        annotation = origin
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is float:
        return isinstance(value, int | float) and not isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            return isinstance(value, str)
        return isinstance(value, annotation)
    return True


def reward_gain(
    metrics_path: Path, early_steps: list[int], late_steps: list[int]
) -> tuple[float, float, float]:
    """Mean logged reward over two inclusive step windows and the late-minus-early gain.

    When a resumed run logged a step twice, the later entry wins. A step missing from either window
    is an error, since the criterion would otherwise be judged on fewer steps than it names.
    """
    by_step = {int(row["step"]): row["reward_mean"] for row in read_jsonl(metrics_path)}
    means = []
    for first, last in (early_steps, late_steps):
        values = [by_step.get(step) for step in range(first, last + 1)]
        missing = [
            step
            for step, value in zip(range(first, last + 1), values, strict=True)
            if value is None
        ]
        if missing:
            raise ValueError(f"{metrics_path} has no reward for steps {missing}")
        means.append(sum(values) / len(values))
    return means[0], means[1], means[1] - means[0]


def run_summary_fields(run_dir: Path) -> dict[str, Any]:
    """Summary columns a training run knows by itself: method, seed, best step, and T4 hours."""
    fields: dict[str, Any] = {"run_id": run_dir.name}
    frozen = run_dir / "config.yaml"
    if frozen.is_file():
        info = load_yaml(frozen)
        fields["method"] = info.get("method")
        fields["seed"] = info.get("seed")
    score = run_dir / "best" / "score.json"
    if score.is_file():
        fields["best_step"] = read_json(score)["step"]
    timing = run_dir / "timing.json"
    if timing.is_file():
        fields["t4_hours"] = read_json(timing)["train_hours"]
    return fields


def upsert_summary_row(row: Mapping[str, Any], path: Path = SUMMARY_PATH) -> None:
    """Insert or update one row of results/summary.csv, keyed by run_id.

    Only the columns present in `row` change, so training and final evaluation can each fill in
    their own columns. Floats are rounded to four decimals.
    """
    unknown = set(row) - set(SUMMARY_COLUMNS)
    if unknown:
        raise ValueError(f"unknown summary columns: {sorted(unknown)}")
    if "run_id" not in row:
        raise ValueError("a summary row needs a run_id")
    rows: list[dict[str, str]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    formatted = {key: _format_cell(value) for key, value in row.items() if value is not None}
    for existing in rows:
        if existing.get("run_id") == formatted["run_id"]:
            existing.update(formatted)
            break
    else:
        rows.append({column: formatted.get(column, "") for column in SUMMARY_COLUMNS})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for existing in rows:
            writer.writerow({column: existing.get(column, "") for column in SUMMARY_COLUMNS})
    os.replace(tmp, path)


def _format_cell(value: Any) -> str:
    """CSV text for one summary value."""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{round(value, 4)}"
    return str(value)
