"""SFT baseline: config schema and spec values, the step cap, the loss log, and the data format."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer, TrainerControl, TrainerState
from trl import SFTConfig

from data import N_SOURCE_TRAIN, N_VALIDATION, build_prompt, strip_calculator_notes
from train_grpo import TrainingHalted
from train_sft import (
    CHECKPOINT_SECONDS,
    REQUIRED_TRAINER_KEYS,
    SCRIPT_OWNED_KEYS,
    SFT_FIELDS,
    TIMING_WARMUP_STEPS,
    LossLogger,
    decide_max_steps,
    fit_max_steps,
    sft_examples,
    timing_step_seconds,
)
from utils import REPO_ROOT, ConfigError, dump_yaml, load_config, load_yaml, validate_config

CONFIGS = REPO_ROOT / "configs"
SFT_CONFIGS = ("sft.yaml", "sft-ga2.yaml", "sft-timing.yaml")
N_TRAIN = N_SOURCE_TRAIN - N_VALIDATION
LOSS_ROW_FIELDS = {
    "step",
    "loss",
    "grad_norm",
    "learning_rate",
    "epoch",
    "step_time",
    "peak_allocated_gb",
    "peak_reserved_gb",
}


def sft() -> dict[str, Any]:
    """A fresh copy of the SFT baseline config."""
    return copy.deepcopy(load_yaml(CONFIGS / "sft.yaml"))


def check(raw: Any) -> dict[str, Any]:
    """Validate a parsed config with the SFT schema."""
    return validate_config(
        raw,
        source="test",
        trainer_fields=SFT_FIELDS,
        required_trainer=REQUIRED_TRAINER_KEYS,
        reserved_trainer=SCRIPT_OWNED_KEYS,
    )


@pytest.mark.parametrize("name", SFT_CONFIGS)
def test_committed_sft_configs_validate(name: str, tmp_path: Path) -> None:
    """Every SFT config passes the schema, builds an SFTConfig, and keeps bf16 and fp16 off."""
    config = load_config(
        CONFIGS / name,
        trainer_fields=SFT_FIELDS,
        required_trainer=REQUIRED_TRAINER_KEYS,
        reserved_trainer=SCRIPT_OWNED_KEYS,
    )
    trainer = config["trainer"]
    assert trainer["bf16"] is False and trainer["fp16"] is False
    assert config["reward"] == "main"
    args = SFTConfig(**trainer, output_dir=str(tmp_path), seed=1)
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 16
    assert args.max_length == 512 and args.packing is False
    assert args.completion_only_loss is True


def test_sft_config_matches_the_spec() -> None:
    """Effective batch 16, max length 512, no packing, lr 1e-5, 3 epochs, a save every 200 steps."""
    trainer = sft()["trainer"]
    assert trainer == {
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "max_length": 512,
        "packing": False,
        "completion_only_loss": True,
        "learning_rate": 1e-5,
        "max_steps": 1347,
        "save_steps": 200,
        "logging_steps": 10,
        "bf16": False,
        "fp16": False,
        "report_to": "tensorboard",
    }
    assert trainer["max_steps"] == 3 * math.ceil(N_TRAIN / 16)


def test_accumulation_config_changes_only_the_batch_split() -> None:
    """sft-ga2 equals sft except batch 8 with 2 accumulation steps."""
    original = sft()
    variant = load_yaml(CONFIGS / "sft-ga2.yaml")
    assert original["trainer"].pop("per_device_train_batch_size") == 16
    assert original["trainer"].pop("gradient_accumulation_steps") == 1
    assert variant["trainer"].pop("per_device_train_batch_size") == 8
    assert variant["trainer"].pop("gradient_accumulation_steps") == 2
    assert variant == original


def test_timing_config_differs_only_where_it_should() -> None:
    """The timing run keeps the SFT settings except its length, saving, logging, and data subset."""
    timing = load_yaml(CONFIGS / "sft-timing.yaml")
    main = sft()
    assert timing["data"]["subset"] == 320
    assert timing["trainer"]["max_steps"] == 20 > TIMING_WARMUP_STEPS
    assert timing["trainer"]["save_strategy"] == "no" and timing["trainer"]["logging_steps"] == 1
    changed = ("max_steps", "save_strategy", "save_steps", "logging_steps")
    shared = {k: v for k, v in timing["trainer"].items() if k not in changed}
    expected = {k: v for k, v in main["trainer"].items() if k not in changed}
    assert shared == expected
    assert timing["eval"] == main["eval"] and timing["model"] == main["model"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["trainer"].pop("completion_only_loss"), "missing key trainer.completion_only"),
        (lambda c: c["trainer"].pop("max_length"), "missing key trainer.max_length"),
        (lambda c: c["trainer"].update(bf16=True), "trainer.bf16 must be false"),
        (lambda c: c["trainer"].update(num_generations=8), "unknown key trainer.num_generations"),
        (lambda c: c["trainer"].update(seed=3), "trainer.seed is set by the training script"),
        (lambda c: c["trainer"].update(packing="no"), "trainer.packing has the wrong type"),
        (lambda c: c["trainer"].pop("save_steps"), "missing key trainer.save_steps"),
    ],
)
def test_sft_schema_errors_name_the_problem(mutate: Any, message: str) -> None:
    """Startup stops with a message that names the missing, unknown, or wrong SFT key."""
    config = sft()
    mutate(config)
    with pytest.raises(ConfigError, match=message):
        check(config)


def test_fit_max_steps_keeps_the_config_when_it_fits() -> None:
    """3 epochs at 2 s per step with 7 saves of 300 s take 4,794 s, well inside 3.39 hours."""
    assert fit_max_steps(1347, 3.39 * 3600, 2.0, 200, 300.0) == 1347
    assert fit_max_steps(1347, 1347 * 2.0 + 7 * 300.0, 2.0, 200, 300.0) == 1347


def test_fit_max_steps_lowers_to_the_largest_count_that_fits() -> None:
    """One second short of the full run drops the last step, and tight budgets drop whole saves."""
    full = 1347 * 2.0 + 7 * 300.0
    assert fit_max_steps(1347, full - 1.0, 2.0, 200, 300.0) == 1346
    # 1,000 s: 200 steps and one save cost 700 s, and step 201 would need a second save (1,002 s).
    assert fit_max_steps(1347, 1000.0, 2.0, 200, 300.0) == 200
    # Without saves only the steps count.
    assert fit_max_steps(20, 30.0, 2.0, None, 300.0) == 15
    assert fit_max_steps(1347, 100.0, 2.0, 200, 300.0) == 0


def write_timing(run_dir: Path, times: list[float | None]) -> None:
    """A timing run's metrics.jsonl with one step time per step, starting at step 1."""
    run_dir.mkdir(parents=True)
    lines = [json.dumps({"step": i + 1, "step_time": t}) for i, t in enumerate(times)]
    (run_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_timing_step_seconds_skips_the_warm_up(tmp_path: Path) -> None:
    """The first two steps carry start-up cost and stay out of the mean."""
    run_dir = tmp_path / "sft-timing-s1"
    write_timing(run_dir, [9.0, 5.0, 2.0, 2.2, None, 1.8])
    assert timing_step_seconds(run_dir) == pytest.approx(2.0)
    with pytest.raises(ConfigError, match="not found"):
        timing_step_seconds(tmp_path / "missing")
    short = tmp_path / "short"
    write_timing(short, [9.0, 5.0])
    with pytest.raises(ConfigError, match="no step times"):
        timing_step_seconds(short)


def fit_args(tmp_path: Path, **overrides: Any) -> argparse.Namespace:
    """Command-line options as train_sft.py parses them."""
    options = {
        "seed": 1,
        "runs_dir": tmp_path,
        "fit_hours": None,
        "timing_run": None,
        "validation_seconds": None,
    }
    options.update(overrides)
    return argparse.Namespace(**options)


def test_decide_max_steps_without_a_budget(tmp_path: Path) -> None:
    """With no --fit-hours the config's 3 epochs stand."""
    steps, note = decide_max_steps(sft(), fit_args(tmp_path), tmp_path / "sft-s1")
    assert steps == 1347 and "no --fit-hours" in note


def test_decide_max_steps_uses_the_timing_run(tmp_path: Path) -> None:
    """The cap comes from the timing run's step time and the untuned validation's seconds."""
    write_timing(tmp_path / "sft-timing-s1", [9.0, 5.0] + [2.0] * 18)
    untuned = tmp_path / "untuned" / "eval"
    untuned.mkdir(parents=True)
    (untuned / "validation_step0.json").write_text(json.dumps({"seconds": 240.0}))
    roomy = fit_args(tmp_path, fit_hours=3.39)
    steps, note = decide_max_steps(sft(), roomy, tmp_path / "sft-s1")
    assert steps == 1347 and "fits 3.39 T4 hours" in note and "2.00 s per step" in note
    # 1,000 s: 200 steps (400 s) and one save (240 + 60 s) fit, a second save does not.
    tight = fit_args(tmp_path, fit_hours=1000 / 3600)
    steps, note = decide_max_steps(sft(), tight, tmp_path / "sft-s1")
    assert steps == 200 and "lowered from 1347" in note
    assert CHECKPOINT_SECONDS == 60.0
    with pytest.raises(ConfigError, match="does not fit a single step"):
        decide_max_steps(sft(), fit_args(tmp_path, fit_hours=0.01), tmp_path / "sft-s1")


def test_decide_max_steps_keeps_a_frozen_run(tmp_path: Path) -> None:
    """A resumed run reuses the step count frozen at its first start, whatever the options say."""
    run_dir = tmp_path / "sft-s1"
    dump_yaml(
        run_dir / "config.yaml",
        {"script_settings": {"max_steps": 900, "max_steps_note": "lowered from 1347 earlier"}},
    )
    steps, note = decide_max_steps(sft(), fit_args(tmp_path, fit_hours=3.39), run_dir)
    assert steps == 900 and note == "lowered from 1347 earlier"


def log_step(logger: LossLogger, step: int, logs: dict[str, Any]) -> None:
    """Call on_log the way the Trainer does after an optimizer step."""
    state = TrainerState()
    state.global_step = step
    logger.on_log(None, state, TrainerControl(), logs=logs)  # type: ignore[arg-type]


def test_loss_log_rows(tmp_path: Path) -> None:
    """Each logged step becomes one row; the closing train_runtime log adds none."""
    path = tmp_path / "metrics.jsonl"
    logger = LossLogger(path)
    state, control = TrainerState(), TrainerControl()
    for _ in range(3):
        logger.on_step_begin(None, state, control)  # type: ignore[arg-type]
        logger.on_step_end(None, state, control)  # type: ignore[arg-type]
    logs = {"loss": 0.83, "grad_norm": 4.1, "learning_rate": 9.9e-6, "epoch": 0.02}
    log_step(logger, 10, logs)
    log_step(logger, 10, {"train_runtime": 12.0, "train_loss": 0.8})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert set(rows[0]) == LOSS_ROW_FIELDS
    assert rows[0]["step"] == 10 and rows[0]["loss"] == 0.83
    assert rows[0]["step_time"] is not None and rows[0]["step_time"] >= 0.0
    assert logger.step_seconds == []


@pytest.mark.parametrize("key", ["loss", "grad_norm"])
def test_nan_stops_the_sft_run(tmp_path: Path, key: str) -> None:
    """A NaN loss or gradient norm raises TrainingHalted after the row is written."""
    path = tmp_path / "metrics.jsonl"
    logs = {"loss": 0.8, "grad_norm": 4.0, "learning_rate": 1e-5, "epoch": 0.1, key: math.nan}
    with pytest.raises(TrainingHalted, match=key):
        log_step(LossLogger(path), 7, logs)
    assert path.is_file()


def test_sft_examples_keep_prompt_and_completion_only() -> None:
    """SFTTrainer gets the prompt-completion format without the id and target columns."""
    row = {
        "id": "train-00000",
        "prompt": build_prompt("What is 2 + 3?"),
        "target": "5",
        "completion": [{"role": "assistant", "content": "2 + 3 = 5\n#### 5"}],
    }
    assert sft_examples([row]) == [{"prompt": row["prompt"], "completion": row["completion"]}]


def test_prompt_is_a_prefix_of_prompt_plus_completion() -> None:
    """The loss mask starts exactly at the answer: the rendered prompt is a prefix of the pair.

    SFTTrainer masks every token before the point where the tokenized prompt (with the generation
    prompt) and the tokenized prompt plus completion diverge. With Qwen's chat template that point
    is the end of the prompt, so the trained tokens are the rationale and the end-of-turn marker.
    """
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    prompt = build_prompt("Natalia sold 48 clips in April and half as many in May. How many?")
    answer = strip_calculator_notes("In May she sold 48/2 = <<48/2=24>>24 clips.\n#### 72")
    completion = [{"role": "assistant", "content": answer}]
    prompt_ids = tokenizer.apply_chat_template(
        prompt, add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    pair_ids = tokenizer.apply_chat_template(prompt + completion, tokenize=True, return_dict=True)[
        "input_ids"
    ]
    assert pair_ids[: len(prompt_ids)] == prompt_ids
    trained = tokenizer.decode(pair_ids[len(prompt_ids) :])
    assert trained == "In May she sold 48/2 = 24 clips.\n#### 72<|im_end|>\n"
