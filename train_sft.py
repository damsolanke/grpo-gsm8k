"""Supervised fine-tuning (SFT) baseline on GSM8K through TRL's SFTTrainer.

    python train_sft.py --config configs/sft.yaml --seed 1

The model reads the same chat prompt as in GRPO and is trained with cross-entropy on the assistant
completion only, the GSM8K rationale with calculator notes removed and its "####" line kept. The run
id is the config file name plus the seed (sft-s1), and runs/<run_id>/ has the same layout as a GRPO
run: the frozen config with versions and git commit, metrics.jsonl (one row per logged step),
train.log, TensorBoard events in tb/, checkpoints/, and best/ with score.json. Every save is
followed by greedy validation on the 300 held-out problems, and running the same command again
resumes from the newest checkpoint. A run that already finished is left as it is.

The baseline may not use more T4 time than one GRPO run. `--fit-hours` gives that time. The step
times of a short timing run (configs/sft-timing.yaml, read from `--timing-run`) then lower
max_steps below the config's 3 epochs when 3 epochs would not fit. The number chosen is frozen with
the run, so a resumed session keeps the same learning-rate schedule.

Exit codes are 1 for a config error, 2 for out of memory, and 3 when the run stops on a NaN.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from data import load_rows
from train_grpo import (
    EXIT_CONFIG,
    EXIT_HALTED,
    EXIT_OOM,
    BestCheckpoint,
    TrainingHalted,
    _finite,
    _fmt,
    finished_step,
    freeze_config,
    record_session,
    trim_metrics,
)
from utils import (
    REPO_ROOT,
    RUNS_DIR,
    ConfigError,
    append_jsonl,
    device_name,
    git_commit,
    is_out_of_memory,
    library_versions,
    load_config,
    load_yaml,
    peak_memory_gb,
    pick_device,
    read_json,
    read_jsonl,
    run_id_for,
    run_summary_fields,
    set_seed,
    setup_logging,
    upsert_summary_row,
    write_json,
)

LOGGER = logging.getLogger("train_sft")

METHOD = "sft"
# Every SFT value the spec names must be stated in the YAML, so none of them can silently fall back
# to a TRL default. save_steps is checked separately (it is not needed when save_strategy is "no").
REQUIRED_TRAINER_KEYS = (
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_length",
    "packing",
    "completion_only_loss",
    "learning_rate",
    "max_steps",
    "logging_steps",
    "bf16",
    "fp16",
    "report_to",
)
# Set by this script from --seed and the run id, never from YAML.
SCRIPT_OWNED_KEYS = (
    "seed",
    "output_dir",
    "save_total_limit",
    "model_init_kwargs",
    "eval_strategy",
)
SFT_FIELDS = {field.name: field.type for field in dataclasses.fields(SFTConfig) if field.init}
# The first steps of a session include one-off start-up work, so the timing run skips them.
TIMING_WARMUP_STEPS = 2
# Seconds one checkpoint save takes on the T4, on top of the validation that follows it.
CHECKPOINT_SECONDS = 60.0
DEFAULT_VALIDATION_SECONDS = 300.0
UNTUNED_VALIDATION = Path("untuned") / "eval" / "validation_step0.json"


class LossLogger(TrainerCallback):
    """Writes one row per logged step and stops the run on a NaN loss or gradient norm.

    A row holds step, loss, grad_norm, learning_rate, epoch, step_time, and the GPU memory peaks.
    step_time is the mean seconds per optimizer step since the last row. It is measured around the
    steps themselves, so the validation that follows a save is not counted in it.
    """

    def __init__(self, path: Path) -> None:
        """Append to `path`; no step is being timed yet."""
        self.path = path
        self.step_started: float | None = None
        self.step_seconds: list[float] = []

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Start timing one optimizer step (with accumulation, all of its batches)."""
        self.step_started = time.perf_counter()

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Stop timing the step that just updated the weights."""
        if self.step_started is not None:
            self.step_seconds.append(time.perf_counter() - self.step_started)
            self.step_started = None

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record the step, then raise TrainingHalted on a NaN loss or gradient norm."""
        if not logs or "loss" not in logs:
            return
        step = state.global_step
        timed = self.step_seconds
        self.step_seconds = []
        row = {
            "step": step,
            "loss": logs.get("loss"),
            "grad_norm": logs.get("grad_norm"),
            "learning_rate": logs.get("learning_rate"),
            "epoch": logs.get("epoch"),
            "step_time": sum(timed) / len(timed) if timed else None,
            **peak_memory_gb(),
        }
        append_jsonl(self.path, row)
        LOGGER.info(
            "step %d: loss %s, grad norm %s, lr %s, epoch %s, %s s per step, peak GPU memory %s GB "
            "allocated, %s GB reserved",
            step,
            _fmt(row["loss"], 4),
            _fmt(row["grad_norm"]),
            "n/a" if row["learning_rate"] is None else f"{row['learning_rate']:.2e}",
            _fmt(row["epoch"], 2),
            _fmt(row["step_time"], 2),
            _fmt(row["peak_allocated_gb"], 2),
            _fmt(row["peak_reserved_gb"], 2),
        )
        for key in ("loss", "grad_norm"):
            if key in logs and not _finite(logs[key]):
                raise TrainingHalted(f"{key} is {logs[key]} at step {step}")


def sft_examples(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prompt and completion columns only, the prompt-completion format SFTTrainer expects."""
    return [{"prompt": row["prompt"], "completion": row["completion"]} for row in rows]


def timing_step_seconds(timing_run: Path) -> float:
    """Mean seconds per optimizer step of a timing run, leaving out its first warm-up steps."""
    path = timing_run / "metrics.jsonl"
    if not path.is_file():
        raise ConfigError(f"{path} not found; run the timing config before using --fit-hours")
    times = [
        row["step_time"]
        for row in read_jsonl(path)
        if int(row["step"]) > TIMING_WARMUP_STEPS and row.get("step_time") is not None
    ]
    if not times:
        raise ConfigError(f"{path} has no step times after step {TIMING_WARMUP_STEPS}")
    return sum(times) / len(times)


def fit_max_steps(
    config_steps: int,
    fit_seconds: float,
    step_seconds: float,
    save_steps: int | None,
    save_seconds: float,
) -> int:
    """Largest step count, at most `config_steps`, whose training and saves fit into `fit_seconds`.

    A run of n steps saves ceil(n / save_steps) times, since the Trainer also saves at the last
    step, and each save costs `save_seconds` (the checkpoint plus the validation after it).
    """

    def seconds_for(steps: int) -> float:
        """Estimated seconds for a run of `steps` optimizer steps."""
        saves = math.ceil(steps / save_steps) if save_steps else 0
        return steps * step_seconds + saves * save_seconds

    low, high = 0, config_steps
    while low < high:
        middle = (low + high + 1) // 2
        if seconds_for(middle) <= fit_seconds:
            low = middle
        else:
            high = middle - 1
    return low


def decide_max_steps(
    config: Mapping[str, Any], args: argparse.Namespace, run_dir: Path
) -> tuple[int, str]:
    """max_steps for this run and the reason for it.

    A resumed run keeps the number frozen at its first start. Otherwise the config's value stands
    unless `--fit-hours` is given and the timing run shows that fewer steps fit.
    """
    frozen = run_dir / "config.yaml"
    if frozen.is_file():
        earlier = load_yaml(frozen).get("script_settings", {})
        if "max_steps" in earlier:
            return int(earlier["max_steps"]), str(earlier.get("max_steps_note", "frozen earlier"))
    trainer = config["trainer"]
    configured = int(trainer["max_steps"])
    if args.fit_hours is None:
        return configured, "the config's max_steps; no --fit-hours given"
    timing_run = args.timing_run or args.runs_dir / f"sft-timing-s{args.seed}"
    step_seconds = timing_step_seconds(timing_run)
    saving = trainer.get("save_strategy", "steps") != "no"
    validation_seconds = args.validation_seconds
    if validation_seconds is None:
        untuned = args.runs_dir / UNTUNED_VALIDATION
        validation_seconds = (
            float(read_json(untuned)["seconds"])
            if untuned.is_file()
            else DEFAULT_VALIDATION_SECONDS
        )
    fitted = fit_max_steps(
        configured,
        args.fit_hours * 3600,
        step_seconds,
        int(trainer["save_steps"]) if saving else None,
        validation_seconds + CHECKPOINT_SECONDS,
    )
    if fitted < 1:
        raise ConfigError(
            f"--fit-hours {args.fit_hours} does not fit a single step at {step_seconds:.2f} s per "
            "step plus one save"
        )
    basis = (
        f"{step_seconds:.2f} s per step from {timing_run.name} and "
        f"{validation_seconds + CHECKPOINT_SECONDS:.0f} s per save"
    )
    if fitted < configured:
        return fitted, f"lowered from {configured} to fit {args.fit_hours} T4 hours at {basis}"
    return configured, f"the config's max_steps, which fits {args.fit_hours} T4 hours at {basis}"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="SFT baseline through TRL's SFTTrainer.")
    parser.add_argument("--config", type=Path, required=True, help="configs/<name>.yaml")
    parser.add_argument("--seed", type=int, required=True, help="training seed; also names the run")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument(
        "--fit-hours", type=float, help="T4 hours of one GRPO run; caps max_steps to fit into it"
    )
    parser.add_argument(
        "--timing-run", type=Path, help="timing run folder (default runs/sft-timing-s<seed>)"
    )
    parser.add_argument(
        "--validation-seconds",
        type=float,
        help="seconds one validation pass takes (default: the untuned validation's time)",
    )
    args = parser.parse_args(argv)
    if args.fit_hours is not None and args.fit_hours <= 0:
        parser.error("--fit-hours must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the config, build the trainer, train (or resume), and record the outcome."""
    args = parse_args(argv)
    run_id = run_id_for(args.config, args.seed)
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "train.log")
    set_seed(args.seed)
    LOGGER.info("run %s from %s with seed %d", run_id, args.config, args.seed)

    try:
        config = load_config(
            args.config,
            trainer_fields=SFT_FIELDS,
            required_trainer=REQUIRED_TRAINER_KEYS,
            reserved_trainer=SCRIPT_OWNED_KEYS,
        )
        if config["reward"] != "main":
            raise ConfigError(f"{args.config}: SFT has no reward; keep reward: main")
        if config["eval"].get("reward_gain") is not None:
            raise ConfigError(f"{args.config}: eval.reward_gain applies to GRPO sanity runs only")
        max_steps, max_steps_note = decide_max_steps(config, args, run_dir)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return EXIT_CONFIG
    LOGGER.info("max_steps %d: %s", max_steps, max_steps_note)

    checkpoints_dir = run_dir / "checkpoints"
    script_settings = {
        "seed": args.seed,
        "output_dir": str(checkpoints_dir),
        "save_total_limit": 1,
        "model_init_kwargs": {"dtype": torch.float32},
        "eval_strategy": "no",
        "max_steps": max_steps,
    }
    record = {
        "run_id": run_id,
        "method": METHOD,
        "seed": args.seed,
        "config_file": str(args.config),
        "git_commit": git_commit(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": library_versions(),
        "script_settings": {
            **script_settings,
            "model_init_kwargs": {"dtype": "float32"},
            "max_steps_note": max_steps_note,
        },
        "config": config,
    }
    try:
        freeze_config(run_dir / "config.yaml", record)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return EXIT_CONFIG
    LOGGER.info("versions %s, commit %s", record["versions"], record["git_commit"])
    done = finished_step(run_dir)
    if done is not None:
        LOGGER.info("run %s already finished at step %d; nothing to train", run_id, done)
        return 0

    trainer_settings = {**config["trainer"], **script_settings}
    if "tensorboard" in trainer_settings.get("report_to", []):
        # transformers reads the TensorBoard folder from this variable when the callback is created.
        os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tb")
    try:
        sft_args = SFTConfig(**trainer_settings)
    except ValueError as exc:
        LOGGER.error("SFTConfig rejected the trainer settings: %s", exc)
        return EXIT_CONFIG
    write_json(run_dir / "trainer_args.json", json.loads(sft_args.to_json_string()))

    split_file = REPO_ROOT / config["data"]["split_file"]
    train_rows = load_rows(
        "train", splits_path=split_file, subset=config["data"].get("subset"), with_completion=True
    )
    LOGGER.info(
        "training on %d prompt and completion pairs (%s to %s)",
        len(train_rows),
        train_rows[0]["id"],
        train_rows[-1]["id"],
    )

    resume_from = get_last_checkpoint(str(checkpoints_dir)) if checkpoints_dir.is_dir() else None
    first_step = int(Path(resume_from).name.split("-")[-1]) if resume_from else 0
    metrics_path = run_dir / "metrics.jsonl"
    if resume_from:
        LOGGER.info("resuming from %s", resume_from)
    # Step logs past the starting point came from a session that ended early; those steps rerun.
    trim_metrics(metrics_path, first_step)

    # The trainer pads on the right itself. Greedy validation needs left padding, so it gets its
    # own tokenizer, which is also the one saved into best/.
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    callbacks: list[TrainerCallback] = [LossLogger(metrics_path)]
    if sft_args.save_strategy != "no":
        eval_cfg = config["eval"]
        eval_tokenizer = AutoTokenizer.from_pretrained(config["model"])
        eval_tokenizer.padding_side = "left"
        val_rows = load_rows("validation", splits_path=split_file, subset=eval_cfg.get("limit"))
        unvalidated = (
            first_step
            if resume_from
            and not (run_dir / "eval" / f"validation_step{first_step}.json").is_file()
            else None
        )
        callbacks.append(
            BestCheckpoint(
                run_dir,
                eval_tokenizer,
                val_rows,
                batch_size=eval_cfg["batch_size"],
                max_new_tokens=eval_cfg["max_new_tokens"],
                tensorboard="tensorboard" in sft_args.report_to,
                pending_step=unvalidated,
            )
        )
        LOGGER.info("validating on %d held-out problems at every save", len(val_rows))

    trainer = SFTTrainer(
        model=config["model"],
        args=sft_args,
        train_dataset=Dataset.from_list(sft_examples(train_rows)),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    weights_dtype = next(trainer.model.parameters()).dtype
    if weights_dtype != torch.float32:
        raise RuntimeError(
            f"weights loaded as {weights_dtype}; this project trains in float32 only"
        )
    device = device_name(pick_device())
    batch_settings = (
        f"per_device_train_batch_size={sft_args.per_device_train_batch_size} "
        f"gradient_accumulation_steps={sft_args.gradient_accumulation_steps} "
        f"max_length={sft_args.max_length} packing={sft_args.packing} "
        f"gradient_checkpointing={sft_args.gradient_checkpointing}"
    )
    LOGGER.info(
        "trainer ready on %s: %s, completion_only_loss=%s, lr=%s, max_steps=%d, bf16=%s, fp16=%s, "
        "weights %s, %d training sequences after preparation",
        device,
        batch_settings,
        trainer.completion_only_loss,
        sft_args.learning_rate,
        sft_args.max_steps,
        sft_args.bf16,
        sft_args.fp16,
        weights_dtype,
        len(trainer.train_dataset),
    )

    status, code = "error", EXIT_CONFIG
    start = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=resume_from)
        status, code = "finished", 0
    except TrainingHalted as exc:
        LOGGER.error("run stopped: %s", exc)
        status, code = "halted", EXIT_HALTED
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not is_out_of_memory(exc):
            raise
        LOGGER.error("out of memory on %s with %s; not retrying: %s", device, batch_settings, exc)
        status, code = "out_of_memory", EXIT_OOM
    finally:
        timing = record_session(
            run_dir,
            time.perf_counter() - start,
            device,
            first_step,
            trainer.state.global_step,
            status,
        )
        peaks = peak_memory_gb()
        LOGGER.info(
            "session %s at step %d; %.3f training hours so far; peak GPU memory %s GB allocated, "
            "%s GB reserved",
            status,
            trainer.state.global_step,
            timing["train_hours"],
            _fmt(peaks["peak_allocated_gb"], 2),
            _fmt(peaks["peak_reserved_gb"], 2),
        )
    if code != 0:
        return code

    write_json(
        run_dir / "finished.json",
        {
            "step": trainer.state.global_step,
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    if config["data"].get("subset") is None:
        # Runs on a subset of the training set are checks, not results, so only full runs get a row.
        upsert_summary_row(run_summary_fields(run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
