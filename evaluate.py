"""Greedy GSM8K scoring of the untuned model or a run's best/ checkpoint.

    python evaluate.py                                   # untuned model, 300 validation problems
    python evaluate.py --checkpoint runs/grpo-g8-s1/best # a trained run, validation
    python evaluate.py --final                           # test split, once per checkpoint

Decoding is greedy (do_sample=False, repetition_penalty=1.0, 384 new tokens). Records go to
runs/<run_id>/eval/<split>_step<N>.jsonl with a summary .json beside them. `--final` is the only
code path in the project that opens the test split, and it also fills that run's row of
results/summary.csv.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from data import PILOT_TEST_COUNT, load_rows, parse_id
from rewards import extract_answer, is_correct
from utils import (
    RUNS_DIR,
    SUMMARY_PATH,
    device_name,
    is_out_of_memory,
    library_versions,
    peak_memory_gb,
    pick_device,
    read_json,
    run_summary_fields,
    set_seed,
    setup_logging,
    upsert_summary_row,
    write_json,
    write_jsonl,
)

LOGGER = logging.getLogger("evaluate")

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
UNTUNED_RUN_ID = "untuned"
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_NEW_TOKENS = 384


@dataclass(frozen=True)
class CheckpointInfo:
    """Where a checkpoint's scores belong: run id, training step, and run folder if any."""

    run_id: str
    step: int
    source_run_dir: Path | None


def load_model(
    checkpoint: str, device: torch.device
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load weights in float32 and a left-padding tokenizer, as greedy batched generation needs."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    model.to(device)
    model.eval()
    return model, tokenizer


def eos_token_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Every id that ends a completion, the model's eos ids plus the tokenizer's, as in TRL."""
    declared = model.generation_config.eos_token_id
    if declared is None:
        ids: list[int] = []
    elif isinstance(declared, int):
        ids = [declared]
    else:
        ids = list(declared)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.insert(0, tokenizer.eos_token_id)
    return ids


def greedy_config(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, max_new_tokens: int
) -> GenerationConfig:
    """Greedy decoding settings from the spec.

    repetition_penalty is set to 1.0 explicitly because the Qwen checkpoint's own generation config
    uses 1.1, which generate() would otherwise merge in. use_cache is explicit because the Trainer
    saves models with use_cache off.
    """
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        eos_token_id=eos_token_ids(model, tokenizer),
        pad_token_id=tokenizer.pad_token_id,
    )


@contextlib.contextmanager
def scoring_mode(
    model: PreTrainedModel, gradient_checkpointing_kwargs: Mapping[str, Any] | None = None
) -> Iterator[None]:
    """Put a model in eval() under torch.no_grad() and restore its previous state afterwards.

    During training the model has gradient checkpointing on, which generation does not need, so it
    is turned off here and back on at exit with the trainer's own kwargs, the same way TRL handles
    its rollouts.
    """
    was_training = model.training
    checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
    if checkpointing:
        model.gradient_checkpointing_disable()
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=dict(gradient_checkpointing_kwargs or {}) or None
            )


def count_generated(
    new_tokens: torch.Tensor, eos_ids: Sequence[int]
) -> tuple[list[int], list[bool]]:
    """Generated length per row up to and including the first eos, and whether the row was cut off.

    A row with no eos inside the budget hit max_new_tokens, so it counts as truncated at full
    length. This is the same accounting TRL uses for completions/mean_length and
    completions/clipped_ratio.
    """
    is_eos = torch.isin(new_tokens, torch.tensor(list(eos_ids)))  # [batch, gen_len]
    has_eos = is_eos.any(dim=1)  # [batch]
    first_eos = is_eos.int().argmax(dim=1)  # [batch]
    full = new_tokens.shape[1]
    lengths = [int(first_eos[i]) + 1 if bool(has_eos[i]) else full for i in range(len(has_eos))]
    truncated = [not bool(flag) for flag in has_eos]
    return lengths, truncated


def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[list[dict[str, str]]],
    config: GenerationConfig,
) -> list[tuple[str, int, bool]]:
    """Greedy completions for a batch of chat prompts as (text, generated tokens, truncated)."""
    device = next(model.parameters()).device
    encoded = tokenizer.apply_chat_template(
        list(prompts),
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = encoded["input_ids"].to(device)  # [batch, prompt_len]
    attention_mask = encoded["attention_mask"].to(device)  # [batch, prompt_len]
    output = model.generate(
        input_ids=input_ids, attention_mask=attention_mask, generation_config=config
    )  # [batch, prompt_len + gen_len]
    new_tokens = output[:, input_ids.shape[1] :].cpu()  # [batch, gen_len]
    lengths, truncated = count_generated(new_tokens, config.eos_token_id)
    texts = [
        tokenizer.decode(new_tokens[i, : lengths[i]], skip_special_tokens=True)
        for i in range(new_tokens.shape[0])
    ]
    return list(zip(texts, lengths, truncated, strict=True))


def score_record(
    row: Mapping[str, Any], text: str, n_tokens: int, truncated: bool
) -> dict[str, Any]:
    """EvalRecord from the spec; an unparseable answer stays as None and counts as wrong."""
    pred_strict = extract_answer(text, "strict")
    pred_flexible = extract_answer(text, "flexible")
    return {
        "id": row["id"],
        "gold": float(row["target"]),
        "pred_strict": pred_strict,
        "pred_flexible": pred_flexible,
        "correct_strict": is_correct(pred_strict, row["target"]),
        "correct_flexible": is_correct(pred_flexible, row["target"]),
        "n_tokens": n_tokens,
        "truncated": truncated,
        "completion": text,
    }


def evaluate_rows(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    gradient_checkpointing_kwargs: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Score rows in input order with greedy decoding. Returns the records and the seconds taken."""
    config = greedy_config(model, tokenizer, max_new_tokens)
    records: list[dict[str, Any]] = []
    start = time.perf_counter()
    with scoring_mode(model, gradient_checkpointing_kwargs):
        for first in range(0, len(rows), batch_size):
            batch = rows[first : first + batch_size]
            outputs = generate_batch(model, tokenizer, [row["prompt"] for row in batch], config)
            for row, (text, n_tokens, truncated) in zip(batch, outputs, strict=True):
                records.append(score_record(row, text, n_tokens, truncated))
            correct = sum(record["correct_flexible"] for record in records)
            LOGGER.info(
                "scored %d/%d in %.0f s, flexible accuracy so far %.3f",
                len(records),
                len(rows),
                time.perf_counter() - start,
                correct / len(records),
            )
    return records, time.perf_counter() - start


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accuracy, format compliance, unparsed tallies, length, and truncation over records."""
    n = len(records)
    if n == 0:
        raise ValueError("cannot summarize zero records")

    def share(key: str) -> float:
        """Fraction of records whose `key` is truthy."""
        return sum(bool(record[key]) for record in records) / n

    return {
        "n": n,
        "acc_flex": share("correct_flexible"),
        "acc_strict": share("correct_strict"),
        "format_rate": sum(record["pred_strict"] is not None for record in records) / n,
        "unparsed_flexible": sum(record["pred_flexible"] is None for record in records),
        "unparsed_strict": sum(record["pred_strict"] is None for record in records),
        "mean_len": sum(record["n_tokens"] for record in records) / n,
        "trunc_rate": share("truncated"),
    }


def subset_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Test metrics on the 1,219 unseen problems, on all 1,319, and on the pilots' first 100."""
    primary = [r for r in records if parse_id(r["id"])[1] >= PILOT_TEST_COUNT]
    pilot = [r for r in records if parse_id(r["id"])[1] < PILOT_TEST_COUNT]
    return {
        "primary_1219": summarize(primary),
        "all_1319": summarize(records),
        "pilot_first_100": summarize(pilot),
    }


def resolve_checkpoint(checkpoint: str, run_id: str | None) -> CheckpointInfo:
    """Work out which run and step a checkpoint's scores belong to.

    A best/ folder carries score.json with its step, and its parent folder is the run. A hub model
    id is the untuned model at step 0. Any other folder needs --run-id and is scored as step 0.
    """
    path = Path(checkpoint)
    if path.is_dir():
        score = path / "score.json"
        if score.is_file():
            return CheckpointInfo(
                run_id or path.parent.name, int(read_json(score)["step"]), path.parent
            )
        if run_id is None:
            raise ValueError(f"{path} has no score.json; pass --run-id to say where its scores go")
        return CheckpointInfo(run_id, 0, None)
    return CheckpointInfo(run_id or UNTUNED_RUN_ID, 0, None)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Greedy GSM8K evaluation.")
    parser.add_argument("--checkpoint", default=BASE_MODEL, help="a best/ folder or a model id")
    parser.add_argument("--final", action="store_true", help="score the test split (once)")
    parser.add_argument("--limit", type=int, help="validation only: score the first N problems")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for set_seed (decoding is greedy)"
    )
    parser.add_argument("--run-id", help="override the run id the scores are filed under")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH, help="summary.csv to update")
    args = parser.parse_args(argv)
    if args.final and args.limit is not None:
        parser.error("--limit cannot be combined with --final; the test split is scored in full")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Score one checkpoint on validation (or test with --final) and write records and summary."""
    args = parse_args(argv)
    info = resolve_checkpoint(args.checkpoint, args.run_id)
    run_dir = args.runs_dir / info.run_id
    setup_logging(run_dir / "eval.log")
    set_seed(args.seed)
    split = "test" if args.final else "validation"
    stem = f"{split}_step{info.step}" + (f"_n{args.limit}" if args.limit else "")
    records_path = run_dir / "eval" / f"{stem}.jsonl"
    if args.final and records_path.exists():
        LOGGER.error("%s exists; the test split is scored once per checkpoint", records_path)
        return 1

    device = pick_device()
    LOGGER.info(
        "evaluating %s as run %s step %d on %s (%s), versions %s",
        args.checkpoint,
        info.run_id,
        info.step,
        split,
        device_name(device),
        library_versions(),
    )
    rows = load_rows("test", allow_test=True) if args.final else load_rows("validation")
    if args.limit is not None:
        rows = rows[: args.limit]
    model, tokenizer = load_model(args.checkpoint, device)
    try:
        records, seconds = evaluate_rows(
            model,
            tokenizer,
            rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not is_out_of_memory(exc):
            raise
        LOGGER.error(
            "out of memory with batch_size=%d max_new_tokens=%d on %s; not retrying: %s",
            args.batch_size,
            args.max_new_tokens,
            device_name(device),
            exc,
        )
        return 2

    summary: dict[str, Any] = {
        "run_id": info.run_id,
        "checkpoint": args.checkpoint,
        "split": split,
        "step": info.step,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "device": device_name(device),
        "seconds": round(seconds, 1),
        "seconds_per_problem": round(seconds / len(records), 3),
        "peak_memory_gb": peak_memory_gb(),
        **summarize(records),
    }
    if args.final:
        summary["subsets"] = subset_metrics(records)
    write_jsonl(records_path, records)
    write_json(records_path.with_suffix(".json"), summary)
    LOGGER.info(
        "%s: flexible %.4f, strict %.4f, format %.4f, unparsed %d, mean tokens %.1f, "
        "truncated %.4f, %.3f s per problem",
        stem,
        summary["acc_flex"],
        summary["acc_strict"],
        summary["format_rate"],
        summary["unparsed_flexible"],
        summary["mean_len"],
        summary["trunc_rate"],
        summary["seconds_per_problem"],
    )
    if args.final:
        write_summary_row(info, summary["subsets"], args.summary)
    return 0


def write_summary_row(
    info: CheckpointInfo, subsets: Mapping[str, Mapping[str, Any]], path: Path
) -> None:
    """Fill a run's summary.csv row from its test scores; rates and length use the 1,219 set."""
    primary, full = subsets["primary_1219"], subsets["all_1319"]
    row: dict[str, Any] = {
        "run_id": info.run_id,
        "acc_flex_1219": primary["acc_flex"],
        "acc_strict_1219": primary["acc_strict"],
        "acc_flex_1319": full["acc_flex"],
        "format_rate": primary["format_rate"],
        "mean_len": primary["mean_len"],
        "trunc_rate": primary["trunc_rate"],
    }
    if info.source_run_dir is not None:
        row = {**run_summary_fields(info.source_run_dir), **row, "run_id": info.run_id}
    elif info.run_id == UNTUNED_RUN_ID:
        row.update(method="untuned", t4_hours=0.0)
    upsert_summary_row(row, path)
    LOGGER.info("updated %s for %s", path, info.run_id)


if __name__ == "__main__":
    raise SystemExit(main())
