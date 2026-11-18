"""GRPO training on GSM8K through TRL's GRPOTrainer.

    python train_grpo.py --config configs/grpo-g8.yaml --seed 1

The run id is the config file name plus the seed (grpo-g8-s1), and everything lands in
runs/<run_id>/: the frozen config with versions and git commit, metrics.jsonl (one StepLog per
step), train.log, TensorBoard events in tb/, checkpoints/, and best/ with score.json. Running the
same command again resumes from the newest checkpoint and keeps the best score already recorded. A
run that already finished is left as it is.

Two watches look for reward hacking and save real completions to monitor/ when they see it. One
fires when the mean completion length of a step falls under 20 tokens. The other fires when training
reward rose since the last validation while validation accuracy fell. monitor/events.jsonl lists
every event.

A config whose eval section has reward_gain is a sanity run. After training it compares the mean
reward of two step windows and exits 0 on PASS or 4 on FAIL. Other exit codes are 1 for a config
error, 2 for out of memory, and 3 when the run stops on a NaN or on collapsed completions.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from data import load_rows
from evaluate import evaluate_rows, summarize
from rewards import completion_text, reward_setup
from utils import (
    REPO_ROOT,
    RUNS_DIR,
    ConfigError,
    append_jsonl,
    device_name,
    dump_yaml,
    git_commit,
    is_out_of_memory,
    library_versions,
    load_config,
    load_yaml,
    peak_memory_gb,
    pick_device,
    read_json,
    read_jsonl,
    reward_gain,
    run_id_for,
    run_summary_fields,
    set_seed,
    setup_logging,
    upsert_summary_row,
    write_json,
    write_jsonl,
)

LOGGER = logging.getLogger("train_grpo")

METHOD = "grpo"
# Every value in the spec's GRPOConfig table must be stated in the YAML, so none of them can
# silently fall back to a TRL default. save_steps is checked separately (it is not needed when
# save_strategy is "no").
REQUIRED_TRAINER_KEYS = (
    "num_generations",
    "per_device_train_batch_size",
    "max_completion_length",
    "mask_truncated_completions",
    "learning_rate",
    "max_steps",
    "logging_steps",
    "beta",
    "bf16",
    "fp16",
    "report_to",
)
# Set by this script from --seed, the run id, and the reward name, never from YAML.
SCRIPT_OWNED_KEYS = (
    "seed",
    "output_dir",
    "save_total_limit",
    "model_init_kwargs",
    "reward_weights",
    "eval_strategy",
)
GRPO_FIELDS = {field.name: field.type for field in dataclasses.fields(GRPOConfig) if field.init}
SHORT_COMPLETION_TOKENS = 20
SHORT_COMPLETION_STEPS = 20
# While completions stay short, their samples are saved at the first short step and then every
# tenth one, so a collapse is documented without a file per step.
SHORT_SAVE_EVERY = 10
# Validation answers saved per event when training reward rises and validation accuracy falls.
DIVERGING_EXAMPLES = 20
_VALIDATION_SUMMARY = re.compile(r"validation_step(\d+)\.json")
EXIT_CONFIG, EXIT_OOM, EXIT_HALTED, EXIT_SANITY_FAIL = 1, 2, 3, 4


class TrainingHalted(RuntimeError):
    """Raised from a callback when a run has to stop: a NaN, or completions that stay collapsed."""


class StepLogger(TrainerCallback):
    """Writes one StepLog line per logged step and stops the run on the spec's failure signals.

    TRL's log keys map onto the StepLog schema as reward -> reward_mean, reward_std -> reward_std,
    kl -> kl (absent, so null, when beta is 0), completions/mean_length -> completion_len_mean, and
    completions/clipped_ratio -> trunc_rate. step_time and the GPU memory peaks are kept as well,
    for re-timing the T4 and for the Kaggle runner's memory check.
    """

    def __init__(self, path: Path) -> None:
        """Append to `path`; the short-completion streak starts at zero."""
        self.path = path
        self.short_streak = 0

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record the step, then raise TrainingHalted on a NaN or a long short-completion run."""
        if not logs or "reward" not in logs:
            return
        step = state.global_step
        row = {
            "step": step,
            "reward_mean": logs.get("reward"),
            "reward_std": logs.get("reward_std"),
            "kl": logs.get("kl"),
            "completion_len_mean": logs.get("completions/mean_length"),
            "trunc_rate": logs.get("completions/clipped_ratio"),
            "step_time": logs.get("step_time"),
            **peak_memory_gb(),
        }
        append_jsonl(self.path, row)
        LOGGER.info(
            "step %d: reward %s (std %s), length %s, truncated %s, loss %s, grad norm %s, %s s, "
            "peak GPU memory %s GB allocated, %s GB reserved",
            step,
            _fmt(row["reward_mean"]),
            _fmt(row["reward_std"]),
            _fmt(row["completion_len_mean"], 1),
            _fmt(row["trunc_rate"]),
            _fmt(logs.get("loss"), 4),
            _fmt(logs.get("grad_norm")),
            _fmt(row["step_time"], 1),
            _fmt(row["peak_allocated_gb"], 2),
            _fmt(row["peak_reserved_gb"], 2),
        )
        # The Trainer hides a NaN loss in its logs by default (logging_nan_inf_filter), but a NaN
        # loss also makes the gradient norm NaN, so checking grad_norm catches it.
        for key in ("loss", "grad_norm", "reward"):
            if key in logs and not _finite(logs[key]):
                raise TrainingHalted(f"{key} is {logs[key]} at step {step}")
        length = row["completion_len_mean"]
        short = length is not None and length < SHORT_COMPLETION_TOKENS
        self.short_streak = self.short_streak + 1 if short else 0
        if self.short_streak >= SHORT_COMPLETION_STEPS:
            raise TrainingHalted(
                f"mean completion length stayed under {SHORT_COMPLETION_TOKENS} tokens for "
                f"{SHORT_COMPLETION_STEPS} straight steps (step {step})"
            )


class BestCheckpoint(TrainerCallback):
    """After each save, validates the model and keeps the best weights in best/ with score.json.

    Validation runs in eval() mode under torch.no_grad() and hands the model back in train() mode.
    Weights, model config, tokenizer, and the run's frozen config are copied to best/ only when
    flexible accuracy beats the best so far, so on a tie the earlier step stays.
    """

    def __init__(
        self,
        run_dir: Path,
        tokenizer: PreTrainedTokenizerBase,
        rows: Sequence[Mapping[str, Any]],
        *,
        batch_size: int,
        max_new_tokens: int,
        tensorboard: bool,
        pending_step: int | None = None,
    ) -> None:
        """Load an earlier best/score.json if the run is resuming."""
        self.run_dir = run_dir
        self.best_dir = run_dir / "best"
        self.tokenizer = tokenizer
        self.rows = rows
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.tensorboard = tensorboard
        self.pending_step = pending_step
        self.writer: SummaryWriter | None = None
        score_path = self.best_dir / "score.json"
        self.best: dict[str, Any] | None = read_json(score_path) if score_path.is_file() else None
        if self.best is not None:
            LOGGER.info(
                "resuming with best flexible accuracy %.4f from step %d",
                self.best["acc_flex"],
                self.best["step"],
            )

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: PreTrainedModel | None = None,
        **kwargs: Any,
    ) -> None:
        """Validate a resumed checkpoint whose validation was cut off by the last session."""
        if self.pending_step is not None and model is not None:
            LOGGER.info(
                "checkpoint %d was saved but never validated; validating it now", self.pending_step
            )
            self._validate(model, self.pending_step, args)
            self.pending_step = None

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: PreTrainedModel | None = None,
        **kwargs: Any,
    ) -> None:
        """Validate the weights just saved and update best/ if they are the best so far."""
        if model is None:
            raise RuntimeError("the Trainer passed no model to on_save")
        self._validate(model, state.global_step, args)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Flush validation scalars to TensorBoard."""
        if self.writer is not None:
            self.writer.close()

    def _validate(self, model: PreTrainedModel, step: int, args: TrainingArguments) -> None:
        """Score validation, write the step's records, and copy the model to best/ if it wins."""
        records, seconds = evaluate_rows(
            model,
            self.tokenizer,
            self.rows,
            batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens,
            gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs,
        )
        summary = {"step": step, "seconds": round(seconds, 1), **summarize(records)}
        eval_dir = self.run_dir / "eval"
        write_jsonl(eval_dir / f"validation_step{step}.jsonl", records)
        write_json(eval_dir / f"validation_step{step}.json", summary)
        improved = self.best is None or summary["acc_flex"] > self.best["acc_flex"]
        if improved:
            self._save_best(model, summary)
        LOGGER.info(
            "validation at step %d: flexible %.4f, strict %.4f, format %.4f, mean tokens %.1f, "
            "truncated %.4f, %.0f s; best %.4f at step %d",
            step,
            summary["acc_flex"],
            summary["acc_strict"],
            summary["format_rate"],
            summary["mean_len"],
            summary["trunc_rate"],
            seconds,
            self.best["acc_flex"],
            self.best["step"],
        )
        if self.tensorboard:
            if self.writer is None:
                self.writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
            for key in ("acc_flex", "acc_strict", "format_rate", "mean_len", "trunc_rate"):
                self.writer.add_scalar(f"validation/{key}", summary[key], step)
            self.writer.flush()

    def _save_best(self, model: PreTrainedModel, summary: Mapping[str, Any]) -> None:
        """Write the model to best.tmp/, then swap it into best/ so best/ is never half written."""
        tmp = self.run_dir / "best.tmp"
        old = self.run_dir / "best.old"
        for leftover in (tmp, old):
            if leftover.exists():
                shutil.rmtree(leftover)
        # The Trainer turns the KV cache off for training; a saved model should generate with it on.
        use_cache = model.config.use_cache
        model.config.use_cache = True
        try:
            model.save_pretrained(tmp)
        finally:
            model.config.use_cache = use_cache
        self.tokenizer.save_pretrained(tmp)
        shutil.copy2(self.run_dir / "config.yaml", tmp / "run_config.yaml")
        score = dict(summary)
        write_json(tmp / "score.json", score)
        if self.best_dir.exists():
            self.best_dir.rename(old)
        tmp.rename(self.best_dir)
        if old.exists():
            shutil.rmtree(old)
        self.best = score


def record_event(monitor_dir: Path, event: Mapping[str, Any]) -> None:
    """Add one event to monitor/events.jsonl, replacing an earlier one for the same step and signal.

    A resumed session reruns the steps after its checkpoint, and those must not be listed twice.
    """
    path = monitor_dir / "events.jsonl"
    kept = [
        row
        for row in (read_jsonl(path) if path.is_file() else [])
        if (row["step"], row["signal"]) != (event["step"], event["signal"])
    ]
    write_jsonl(path, [*kept, dict(event)])


class ShortCompletionWatch(TrainerCallback):
    """Saves a step's sampled completions when their mean length falls under 20 tokens.

    The completions are the ones the step trained on, read from the buffer GRPOTrainer keeps of its
    latest generation batch, with each reward function's value beside them. This callback goes
    before StepLogger in the callback list, so the step that halts a collapsed run is saved too.
    """

    def __init__(self, run_dir: Path) -> None:
        """Write to runs/<run_id>/monitor/; the trainer is attached once it exists."""
        self.monitor_dir = run_dir / "monitor"
        self.trainer: Any = None
        self.streak = 0

    def attach(self, trainer: Any) -> None:
        """Give the watch the trainer whose generation buffer it reads."""
        self.trainer = trainer

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Count consecutive short steps and save the first one and every tenth after it."""
        if not logs or "reward" not in logs:
            return
        length = logs.get("completions/mean_length")
        short = length is not None and length < SHORT_COMPLETION_TOKENS
        self.streak = self.streak + 1 if short else 0
        if short and (self.streak == 1 or self.streak % SHORT_SAVE_EVERY == 0):
            self._save(state.global_step, logs)

    def _save(self, step: int, logs: Mapping[str, Any]) -> None:
        """Write the buffered completions of this step and list the event."""
        buffer = getattr(self.trainer, "_logs", None)
        if not buffer or not buffer.get("completion"):
            LOGGER.warning("step %d: completions are short but the trainer holds no samples", step)
            return
        prompts, completions = list(buffer["prompt"]), list(buffer["completion"])
        rewards = {name: list(values) for name, values in buffer.get("rewards", {}).items()}
        advantages = list(buffer.get("advantages", []))
        rows = [
            {
                "step": step,
                "question": completion_text(prompts[i]) if i < len(prompts) else None,
                "completion": completion_text(completions[i]),
                "rewards": {name: values[i] for name, values in rewards.items() if i < len(values)},
                "advantage": advantages[i] if i < len(advantages) else None,
            }
            for i in range(len(completions))
        ]
        path = self.monitor_dir / f"short_step{step}.jsonl"
        write_jsonl(path, rows)
        record_event(
            self.monitor_dir,
            {
                "step": step,
                "signal": "short",
                "mean_length": logs.get("completions/mean_length"),
                "reward_mean": logs.get("reward"),
                "streak": self.streak,
                "samples": len(rows),
                "file": path.name,
            },
        )
        LOGGER.warning(
            "reward-hacking watch: mean completion length %.1f tokens at step %d (short for %d "
            "step(s)); saved %d completions to %s",
            logs.get("completions/mean_length"),
            step,
            self.streak,
            len(rows),
            path,
        )


class DivergenceWatch(TrainerCallback):
    """Saves validation answers when training reward rose while validation accuracy fell.

    It runs after BestCheckpoint at every save and compares two validations in a row. The reward
    windows are the steps between them and the same number of steps before. When the later window
    has the higher mean reward and the later validation the lower flexible accuracy, the problems
    answered right before and wrong now are saved with both completions.
    """

    def __init__(self, run_dir: Path) -> None:
        """Read the run's own step log and validation files; write to monitor/."""
        self.run_dir = run_dir
        self.monitor_dir = run_dir / "monitor"

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Compare this validation with the one before it."""
        self.check(state.global_step)

    def check(self, step: int) -> dict[str, Any] | None:
        """The event for `step` when both signals point apart, else None."""
        eval_dir = self.run_dir / "eval"
        steps = sorted(
            int(match.group(1))
            for path in eval_dir.glob("validation_step*.json")
            if (match := _VALIDATION_SUMMARY.fullmatch(path.name))
        )
        earlier = [s for s in steps if s < step]
        metrics_path = self.run_dir / "metrics.jsonl"
        if step not in steps or not earlier or not metrics_path.is_file():
            return None
        before_step = earlier[-1]
        now = read_json(eval_dir / f"validation_step{step}.json")
        before = read_json(eval_dir / f"validation_step{before_step}.json")
        reward = {int(row["step"]): row["reward_mean"] for row in read_jsonl(metrics_path)}
        span = step - before_step
        window_now = [
            reward[s] for s in range(before_step + 1, step + 1) if reward.get(s) is not None
        ]
        window_before = [
            reward[s]
            for s in range(max(1, before_step - span + 1), before_step + 1)
            if reward.get(s) is not None
        ]
        if not window_now or not window_before:
            return None
        reward_now = sum(window_now) / len(window_now)
        reward_before = sum(window_before) / len(window_before)
        if not (reward_now > reward_before and now["acc_flex"] < before["acc_flex"]):
            return None
        old = {r["id"]: r for r in read_jsonl(eval_dir / f"validation_step{before_step}.jsonl")}
        new = read_jsonl(eval_dir / f"validation_step{step}.jsonl")
        lost = [r for r in new if not r["correct_flexible"] and old[r["id"]]["correct_flexible"]]
        gained = sum(r["correct_flexible"] and not old[r["id"]]["correct_flexible"] for r in new)
        rows = [
            {
                "id": record["id"],
                "gold": record["gold"],
                "before": {
                    "step": before_step,
                    "pred_flexible": old[record["id"]]["pred_flexible"],
                    "completion": old[record["id"]]["completion"],
                },
                "now": {
                    "step": step,
                    "pred_flexible": record["pred_flexible"],
                    "n_tokens": record["n_tokens"],
                    "truncated": record["truncated"],
                    "completion": record["completion"],
                },
            }
            for record in lost[:DIVERGING_EXAMPLES]
        ]
        path = self.monitor_dir / f"diverging_step{step}.jsonl"
        write_jsonl(path, rows)
        event = {
            "step": step,
            "signal": "diverging",
            "compared_with_step": before_step,
            "reward_before": round(reward_before, 4),
            "reward_now": round(reward_now, 4),
            "acc_before": before["acc_flex"],
            "acc_now": now["acc_flex"],
            "lost": len(lost),
            "gained": int(gained),
            "samples": len(rows),
            "file": path.name,
        }
        record_event(self.monitor_dir, event)
        LOGGER.warning(
            "reward-hacking watch: training reward rose from %.3f to %.3f between steps %d and %d "
            "while validation accuracy fell from %.4f to %.4f (%d problems lost, %d gained); "
            "saved %d of the lost answers to %s",
            reward_before,
            reward_now,
            before_step,
            step,
            before["acc_flex"],
            now["acc_flex"],
            len(lost),
            gained,
            len(rows),
            path,
        )
        return event


def _finite(value: Any) -> bool:
    """False for None, NaN, and infinities; True for any other number."""
    return isinstance(value, int | float) and math.isfinite(value)


def _fmt(value: Any, digits: int = 3) -> str:
    """Compact number for log lines; "n/a" when a metric is missing."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def freeze_config(path: Path, record: Mapping[str, Any]) -> None:
    """Write the run's frozen config once. A resumed run must match it, or it stops."""
    if not path.is_file():
        dump_yaml(path, dict(record))
        return
    previous = load_yaml(path)
    if previous.get("config") != record["config"] or previous.get("seed") != record["seed"]:
        raise ConfigError(
            f"{path} was frozen with a different config or seed; any change to reward, prompt, "
            "or length needs a new config file"
        )
    for key in ("versions", "git_commit"):
        if previous.get(key) != record[key]:
            LOGGER.warning(
                "%s differ from the frozen config: %s now, %s then",
                key,
                record[key],
                previous.get(key),
            )


def trim_metrics(path: Path, last_step: int) -> None:
    """Drop StepLogs past the step training starts from (0 for a fresh start)."""
    if not path.is_file():
        return
    rows = read_jsonl(path)
    kept = [row for row in rows if int(row["step"]) <= last_step]
    if len(kept) != len(rows):
        write_jsonl(path, kept)
        LOGGER.info("dropped %d step logs past step %d", len(rows) - len(kept), last_step)


def record_session(
    run_dir: Path, seconds: float, device: str, first_step: int, last_step: int, status: str
) -> dict[str, Any]:
    """Add this session's training time to timing.json; train_hours sums all sessions."""
    path = run_dir / "timing.json"
    timing = read_json(path) if path.is_file() else {"sessions": []}
    timing["sessions"].append(
        {
            "ended": datetime.now(UTC).isoformat(timespec="seconds"),
            "device": device,
            "first_step": first_step,
            "last_step": last_step,
            "seconds": round(seconds, 1),
            "status": status,
        }
    )
    total = sum(session["seconds"] for session in timing["sessions"])
    timing["train_seconds"] = round(total, 1)
    timing["train_hours"] = round(total / 3600, 4)
    write_json(path, timing)
    return timing


def finished_step(run_dir: Path) -> int | None:
    """Step at which a run finished, or None while it is unfinished.

    The Trainer takes one more optimizer step when it resumes from a checkpoint that is already at
    max_steps, so both training scripts leave a finished run as it is.
    """
    path = run_dir / "finished.json"
    return int(read_json(path)["step"]) if path.is_file() else None


def sanity_verdict(run_dir: Path, criterion: Mapping[str, Any]) -> bool:
    """Judge the sanity run (late-window minus early-window mean reward), write sanity.json."""
    early, late, gain = reward_gain(
        run_dir / "metrics.jsonl", criterion["early_steps"], criterion["late_steps"]
    )
    passed = gain >= criterion["min_gain"]
    verdict = "PASS" if passed else "FAIL"
    write_json(
        run_dir / "sanity.json",
        {
            "verdict": verdict,
            "early_steps": criterion["early_steps"],
            "late_steps": criterion["late_steps"],
            "early_mean": round(early, 4),
            "late_mean": round(late, 4),
            "gain": round(gain, 4),
            "min_gain": criterion["min_gain"],
        },
    )
    log = LOGGER.info if passed else LOGGER.error
    log(
        "SANITY %s: mean reward %.4f over steps %d-%d vs %.4f over steps %d-%d, "
        "gain %.4f (needs %.2f)",
        verdict,
        late,
        *criterion["late_steps"],
        early,
        *criterion["early_steps"],
        gain,
        criterion["min_gain"],
    )
    return passed


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="GRPO training through TRL's GRPOTrainer.")
    parser.add_argument("--config", type=Path, required=True, help="configs/<name>.yaml")
    parser.add_argument("--seed", type=int, required=True, help="training seed; also names the run")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return parser.parse_args(argv)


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
            trainer_fields=GRPO_FIELDS,
            required_trainer=REQUIRED_TRAINER_KEYS,
            reserved_trainer=SCRIPT_OWNED_KEYS,
        )
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return EXIT_CONFIG

    reward_funcs, reward_weights = reward_setup(config["reward"])
    checkpoints_dir = run_dir / "checkpoints"
    script_settings = {
        "seed": args.seed,
        "output_dir": str(checkpoints_dir),
        "save_total_limit": 1,
        "model_init_kwargs": {"dtype": torch.float32},
        "reward_weights": reward_weights,
        "eval_strategy": "no",
    }
    record = {
        "run_id": run_id,
        "method": METHOD,
        "seed": args.seed,
        "config_file": str(args.config),
        "git_commit": git_commit(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": library_versions(),
        "script_settings": {**script_settings, "model_init_kwargs": {"dtype": "float32"}},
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
        criterion = config["eval"].get("reward_gain")
        if criterion is not None and not sanity_verdict(run_dir, criterion):
            return EXIT_SANITY_FAIL
        return 0

    trainer_settings = {**config["trainer"], **script_settings}
    if "tensorboard" in trainer_settings.get("report_to", []):
        # transformers reads the TensorBoard folder from this variable when the callback is created.
        os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tb")
    try:
        grpo_args = GRPOConfig(**trainer_settings)
    except ValueError as exc:
        LOGGER.error("GRPOConfig rejected the trainer settings: %s", exc)
        return EXIT_CONFIG
    write_json(run_dir / "trainer_args.json", json.loads(grpo_args.to_json_string()))

    split_file = REPO_ROOT / config["data"]["split_file"]
    train_rows = load_rows("train", splits_path=split_file, subset=config["data"].get("subset"))
    LOGGER.info(
        "training on %d prompts (%s to %s)",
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

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    tokenizer.padding_side = "left"
    short_watch = ShortCompletionWatch(run_dir)
    callbacks: list[TrainerCallback] = [short_watch, StepLogger(metrics_path)]
    if grpo_args.save_strategy != "no":
        eval_cfg = config["eval"]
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
                tokenizer,
                val_rows,
                batch_size=eval_cfg["batch_size"],
                max_new_tokens=eval_cfg["max_new_tokens"],
                tensorboard="tensorboard" in grpo_args.report_to,
                pending_step=unvalidated,
            )
        )
        # After BestCheckpoint, so the validation it compares has just been written.
        callbacks.append(DivergenceWatch(run_dir))
        LOGGER.info("validating on %d held-out problems at every save", len(val_rows))

    trainer = GRPOTrainer(
        model=config["model"],
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=Dataset.from_list(train_rows),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    short_watch.attach(trainer)
    weights_dtype = next(trainer.model.parameters()).dtype
    if weights_dtype != torch.float32:
        raise RuntimeError(
            f"weights loaded as {weights_dtype}; this project trains in float32 only"
        )
    device = device_name(pick_device())
    batch_settings = (
        f"per_device_train_batch_size={grpo_args.per_device_train_batch_size} "
        f"num_generations={grpo_args.num_generations} "
        f"generation_batch_size={grpo_args.generation_batch_size} "
        f"gradient_accumulation_steps={grpo_args.gradient_accumulation_steps} "
        f"max_completion_length={grpo_args.max_completion_length} "
        f"gradient_checkpointing={grpo_args.gradient_checkpointing}"
    )
    LOGGER.info(
        "trainer ready on %s: %s, loss_type=%s, scale_rewards=%s, beta=%s, lr=%s, bf16=%s, "
        "fp16=%s, weights %s",
        device,
        batch_settings,
        grpo_args.loss_type,
        grpo_args.scale_rewards,
        grpo_args.beta,
        grpo_args.learning_rate,
        grpo_args.bf16,
        grpo_args.fp16,
        weights_dtype,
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
    criterion = config["eval"].get("reward_gain")
    if criterion is not None and not sanity_verdict(run_dir, criterion):
        return EXIT_SANITY_FAIL
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
