"""Config schema checks, the run id convention, the sanity criterion, and summary.csv updates."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any

import pytest
from trl import GRPOConfig
from trl.trainer.utils import RepeatSampler

from train_grpo import GRPO_FIELDS, REQUIRED_TRAINER_KEYS, SCRIPT_OWNED_KEYS
from utils import (
    REPO_ROOT,
    SUMMARY_COLUMNS,
    ConfigError,
    load_config,
    load_yaml,
    reward_gain,
    run_id_for,
    upsert_summary_row,
    validate_config,
)

CONFIGS = REPO_ROOT / "configs"
ALL_CONFIGS = (
    "grpo-g8.yaml",
    "grpo-sanity.yaml",
    "grpo-g8-ga2.yaml",
    "grpo-sanity-ga2.yaml",
    "grpo-g4.yaml",
    "grpo-g4-ga2.yaml",
    "grpo-g8-kl.yaml",
    "grpo-g8-kl-ga2.yaml",
    "grpo-g8-format.yaml",
    "grpo-g8-format-ga2.yaml",
)
ACCUMULATED = [
    ("grpo-g8.yaml", "grpo-g8-ga2.yaml"),
    ("grpo-sanity.yaml", "grpo-sanity-ga2.yaml"),
    ("grpo-g4.yaml", "grpo-g4-ga2.yaml"),
    ("grpo-g8-kl.yaml", "grpo-g8-kl-ga2.yaml"),
    ("grpo-g8-format.yaml", "grpo-g8-format-ga2.yaml"),
]
# Each ablation changes one setting of grpo-g8.yaml, listed as
# (file, section, key, main value, ablation value).
ABLATIONS = [
    ("grpo-g4.yaml", "trainer", "num_generations", 8, 4),
    ("grpo-g8-kl.yaml", "trainer", "beta", 0.0, 0.04),
    ("grpo-g8-format.yaml", None, "reward", "main", "format"),
]


def check(raw: Any) -> dict[str, Any]:
    """Validate a parsed config with the GRPO schema."""
    return validate_config(
        raw,
        source="test",
        trainer_fields=GRPO_FIELDS,
        required_trainer=REQUIRED_TRAINER_KEYS,
        reserved_trainer=SCRIPT_OWNED_KEYS,
    )


def g8() -> dict[str, Any]:
    """A fresh copy of the main GRPO config."""
    return copy.deepcopy(load_yaml(CONFIGS / "grpo-g8.yaml"))


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_committed_configs_validate(name: str) -> None:
    """Every GRPO config passes the schema with bf16 and fp16 explicitly off."""
    config = load_config(
        CONFIGS / name,
        trainer_fields=GRPO_FIELDS,
        required_trainer=REQUIRED_TRAINER_KEYS,
        reserved_trainer=SCRIPT_OWNED_KEYS,
    )
    assert config["trainer"]["bf16"] is False and config["trainer"]["fp16"] is False


def test_main_config_matches_spec_table() -> None:
    """The grpo-g8 trainer values are the spec's GRPOConfig table."""
    trainer = g8()["trainer"]
    assert trainer == {
        "num_generations": 8,
        "per_device_train_batch_size": 32,
        "max_completion_length": 384,
        "mask_truncated_completions": True,
        "learning_rate": 3e-6,
        "max_steps": 300,
        "save_steps": 50,
        "logging_steps": 1,
        "beta": 0.0,
        "bf16": False,
        "fp16": False,
        "report_to": "tensorboard",
    }


def test_sanity_config_differs_only_where_it_should() -> None:
    """The sanity run keeps the main trainer settings except its length, saving, and data subset."""
    sanity = load_yaml(CONFIGS / "grpo-sanity.yaml")
    main = g8()
    assert sanity["data"]["subset"] == 16
    assert sanity["trainer"]["max_steps"] == 30
    assert sanity["eval"]["reward_gain"] == {
        "early_steps": [1, 10],
        "late_steps": [21, 30],
        "min_gain": 0.15,
    }
    shared = {k: v for k, v in sanity["trainer"].items() if k not in ("max_steps", "save_strategy")}
    expected = {k: v for k, v in main["trainer"].items() if k not in ("max_steps", "save_steps")}
    assert shared == expected


@pytest.mark.parametrize(("base", "accumulated"), ACCUMULATED)
def test_accumulation_configs_change_only_the_batch_split(base: str, accumulated: str) -> None:
    """The ga2 configs equal their originals except batch 16 with 2 accumulation steps."""
    original = load_yaml(CONFIGS / base)
    variant = load_yaml(CONFIGS / accumulated)
    assert original["trainer"].pop("per_device_train_batch_size") == 32
    assert variant["trainer"].pop("per_device_train_batch_size") == 16
    assert variant["trainer"].pop("gradient_accumulation_steps") == 2
    assert "gradient_accumulation_steps" not in original["trainer"]
    assert variant == original


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_every_config_trains_on_32_completions_per_step(name: str, tmp_path: Path) -> None:
    """TRL turns each config into one generation of 32 completions per optimizer step.

    That is 4 prompts x 8 completions, or 8 prompts x 4 completions in the group-size ablation.
    """
    trainer = load_yaml(CONFIGS / name)["trainer"]
    args = GRPOConfig(**trainer, output_dir=str(tmp_path), seed=1)
    per_step = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
    assert per_step == 32
    assert args.generation_batch_size == 32
    assert args.steps_per_generation == args.gradient_accumulation_steps
    prompts = 8 if name.startswith("grpo-g4") else 4
    assert args.num_generations == 32 // prompts
    assert args.generation_batch_size // args.num_generations == prompts


@pytest.mark.parametrize(("name", "section", "key", "main_value", "ablation_value"), ABLATIONS)
def test_each_ablation_changes_one_setting(
    name: str, section: str | None, key: str, main_value: Any, ablation_value: Any
) -> None:
    """The three ablation configs equal grpo-g8.yaml except for the one setting they study."""
    main = g8()
    ablation = load_yaml(CONFIGS / name)
    main_part = main[section] if section else main
    ablation_part = ablation[section] if section else ablation
    assert main_part.pop(key) == main_value
    assert ablation_part.pop(key) == ablation_value
    assert ablation == main


def prompts_per_step(
    n_prompts: int, steps: int, per_device: int, accumulation: int
) -> list[list[int]]:
    """Prompt indices behind each optimizer step, consumed the way GRPOTrainer consumes its sampler.

    The dataloader batch is one generation batch (per_device x steps_per_generation rows), the
    sampler repeats each chunk of prompts once per accumulation step, and GRPOTrainer generates on
    the first batch of every optimizer step and reuses that generation for the rest.
    """
    sampler = RepeatSampler(
        range(n_prompts),
        mini_repeat_count=8,
        batch_size=4,
        repeat_count=accumulation,
        shuffle=True,
        seed=1,
    )
    loader_batch = per_device * accumulation
    result: list[list[int]] = []
    while len(result) < steps:
        order = list(sampler)  # one epoch
        batches = [order[i : i + loader_batch] for i in range(0, len(order), loader_batch)]
        for first in range(0, len(batches), accumulation):
            window = batches[first : first + accumulation]
            assert all(batch == window[0] for batch in window), "skipped batches must be repeats"
            result.append(sorted(set(window[0])))
    return result[:steps]


@pytest.mark.parametrize(("n_prompts", "steps"), [(7173, 300), (16, 30)])
def test_accumulation_keeps_the_same_prompts_per_step(n_prompts: int, steps: int) -> None:
    """Same seed, same 4 prompts at every optimizer step, with or without accumulation."""
    standard = prompts_per_step(n_prompts, steps, per_device=32, accumulation=1)
    accumulated = prompts_per_step(n_prompts, steps, per_device=16, accumulation=2)
    assert all(len(prompts) == 4 for prompts in standard)
    assert standard == accumulated


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.update(optimizer="adam"), "unknown key optimizer"),
        (lambda c: c.pop("eval"), "missing key eval"),
        (lambda c: c["trainer"].update(learning_rat=3e-6), "did you mean learning_rate"),
        (lambda c: c["trainer"].pop("bf16"), "missing key trainer.bf16"),
        (lambda c: c["trainer"].update(fp16=True), "trainer.fp16 must be false"),
        (
            lambda c: c["trainer"].update(learning_rate="3e-6"),
            "trainer.learning_rate has the wrong",
        ),
        (lambda c: c["trainer"].update(seed=3), "trainer.seed is set by the training script"),
        (lambda c: c["trainer"].pop("save_steps"), "missing key trainer.save_steps"),
        (lambda c: c.update(reward="length"), "reward must be one of"),
        (lambda c: c["data"].update(subset=0), "data.subset must be a positive integer"),
        (lambda c: c["eval"].update(batch_size=None), "eval.batch_size must be a positive integer"),
        (
            lambda c: c["eval"].update(reward_gain={"early_steps": [10, 1]}),
            "eval.reward_gain.early_steps must be",
        ),
    ],
)
def test_schema_errors_name_the_problem(mutate: Any, message: str) -> None:
    """Startup stops with a message that names the missing, unknown, or wrong key."""
    config = g8()
    mutate(config)
    with pytest.raises(ConfigError, match=message):
        check(config)


def test_run_id_convention() -> None:
    """Run id is the config file name plus the seed."""
    assert run_id_for("configs/grpo-g8.yaml", 1) == "grpo-g8-s1"
    assert run_id_for(Path("configs/grpo-sanity.yaml"), 3) == "grpo-sanity-s3"


def write_metrics(path: Path, rewards: list[float]) -> None:
    """A metrics.jsonl with one reward per step, starting at step 1."""
    lines = [json.dumps({"step": i + 1, "reward_mean": r}) for i, r in enumerate(rewards)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reward_gain_windows(tmp_path: Path) -> None:
    """Gain is the mean over steps 21-30 minus the mean over steps 1-10."""
    path = tmp_path / "metrics.jsonl"
    write_metrics(path, [0.3] * 10 + [0.4] * 10 + [0.5] * 10)
    early, late, gain = reward_gain(path, [1, 10], [21, 30])
    assert early == pytest.approx(0.3) and late == pytest.approx(0.5)
    assert gain == pytest.approx(0.2)


def test_reward_gain_needs_every_step(tmp_path: Path) -> None:
    """A missing step is an error rather than a smaller window."""
    path = tmp_path / "metrics.jsonl"
    write_metrics(path, [0.3] * 25)
    with pytest.raises(ValueError, match="no reward for steps"):
        reward_gain(path, [1, 10], [21, 30])


def test_summary_upsert(tmp_path: Path) -> None:
    """Rows are keyed by run_id; later writes fill their own columns without erasing others."""
    path = tmp_path / "summary.csv"
    upsert_summary_row(
        {"run_id": "grpo-g8-s1", "method": "grpo", "seed": 1, "best_step": 250}, path
    )
    upsert_summary_row({"run_id": "untuned", "method": "untuned", "acc_flex_1219": 0.3141592}, path)
    upsert_summary_row({"run_id": "grpo-g8-s1", "acc_flex_1219": 0.41, "t4_hours": 3.5}, path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == SUMMARY_COLUMNS
    assert [row["run_id"] for row in rows] == ["grpo-g8-s1", "untuned"]
    assert rows[0]["best_step"] == "250" and rows[0]["acc_flex_1219"] == "0.41"
    assert rows[0]["t4_hours"] == "3.5" and rows[0]["maj8"] == ""
    assert rows[1]["acc_flex_1219"] == "0.3142"
    with pytest.raises(ValueError):
        upsert_summary_row({"run_id": "x", "accuracy": 1.0}, path)
