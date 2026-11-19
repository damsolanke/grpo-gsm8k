"""GSM8K scoring of the untuned model or a run's best/ checkpoint.

    python evaluate.py                                   # untuned model, 300 validation problems
    python evaluate.py --checkpoint runs/grpo-g8-s1/best # a trained run, validation
    python evaluate.py --final                           # test split, once per checkpoint
    python evaluate.py --probe                           # the 500 probe problems
    python evaluate.py --final --maj8                    # test split, majority vote of 8 samples
    python evaluate.py --report                          # seed means and method gaps

Decoding is greedy (do_sample=False, repetition_penalty=1.0, 384 new tokens) unless `--maj8` is
given. maj@8 draws 8 samples per problem at temperature 1.0 with top_p=1.0, top_k=0, and
repetition_penalty=1.0, and takes the most common parsed answer, the earliest one on a tie. Records
go to runs/<run_id>/eval/<split>_step<N>.jsonl (with _maj8 before the suffix for a vote) and a
summary .json beside them. `--final` is the only code path in the project that opens the test
split, and it also fills that run's row of results/summary.csv. `--probe` fills probe_acc.

`--report` loads no model. It reads each run's saved greedy test records, reports every method's
accuracy on the 1,219 unseen problems as a seed mean and standard deviation, and puts a 95 percent
paired bootstrap interval over problems (10,000 resamples of seed-averaged correctness) on each gap
between methods. The result goes to results/report.json. It then fills results/summary.csv again
from every run's saved summaries, so the table lists every scored run even when the file was carried
over from an older output.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import re
import statistics
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from data import N_TEST, PILOT_TEST_COUNT, load_probe_rows, load_rows, parse_id
from rewards import extract_answer, is_correct
from utils import (
    RESULTS_DIR,
    RUNS_DIR,
    SUMMARY_PATH,
    counted_runs,
    device_name,
    is_out_of_memory,
    library_versions,
    peak_memory_gb,
    pick_device,
    read_json,
    read_jsonl,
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
MAJ_SAMPLES = 8
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
REPORT_PATH = RESULTS_DIR / "report.json"
# Runs that count toward each method's seeds. An out-of-memory fallback run (-ga2) trains on the
# same prompts and completions per step, so it stands in for its batch-32 original.
METHOD_RUNS = {
    "untuned": re.compile(r"untuned"),
    "sft": re.compile(r"sft(-ga2)?-s\d+"),
    "grpo": re.compile(r"grpo-g8(-ga2)?-s\d+"),
}
GAPS = (("grpo", "untuned"), ("sft", "untuned"), ("grpo", "sft"))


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


def sampling_config(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int,
    samples: int = MAJ_SAMPLES,
) -> GenerationConfig:
    """maj@8 sampling settings from the spec: temperature 1.0 with no top-p or top-k cut."""
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        num_return_sequences=samples,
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
    """Completions for a batch of chat prompts as (text, generated tokens, truncated).

    One entry per prompt under greedy decoding. A sampling config with num_return_sequences set
    gives that many entries per prompt, kept together in prompt order.
    """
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


def majority_answer(answers: Sequence[float | None]) -> float | None:
    """Most common parsed answer among the samples, the earliest one on a tie.

    Unparsed samples do not vote, and None comes back when no sample parsed. Answers are grouped
    after rounding to six decimals, the tolerance `is_correct` uses.
    """
    counts: dict[float, int] = {}
    first_seen: dict[float, int] = {}
    for index, answer in enumerate(answers):
        if answer is None:
            continue
        key = round(answer, 6)
        counts[key] = counts.get(key, 0) + 1
        first_seen.setdefault(key, index)
    if not counts:
        return None
    return max(counts, key=lambda key: (counts[key], -first_seen[key]))


def vote_record(row: Mapping[str, Any], samples: Sequence[tuple[str, int, bool]]) -> dict[str, Any]:
    """One problem's maj@8 record: every sample's parsed answer and the answer they vote for."""
    votes = [extract_answer(text, "flexible") for text, _, _ in samples]
    pred = majority_answer(votes)
    return {
        "id": row["id"],
        "gold": float(row["target"]),
        "pred_maj": pred,
        "correct_maj": is_correct(pred, row["target"]),
        "votes": votes,
        "n_parsed": sum(vote is not None for vote in votes),
        "n_agree": sum(vote is not None and round(vote, 6) == pred for vote in votes),
        "n_correct": sum(is_correct(vote, row["target"]) for vote in votes),
        "n_tokens": [n_tokens for _, n_tokens, _ in samples],
        "truncated": [truncated for _, _, truncated in samples],
        "completions": [text for text, _, _ in samples],
    }


def evaluate_rows_maj(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    samples: int = MAJ_SAMPLES,
) -> tuple[list[dict[str, Any]], float]:
    """Score rows by majority vote over `samples` sampled completions each.

    `batch_size` counts completions, as in greedy scoring, so each batch holds batch_size // samples
    prompts and takes about the same GPU memory.
    """
    config = sampling_config(model, tokenizer, max_new_tokens, samples)
    prompts_per_batch = max(1, batch_size // samples)
    records: list[dict[str, Any]] = []
    start = time.perf_counter()
    with scoring_mode(model):
        for first in range(0, len(rows), prompts_per_batch):
            batch = rows[first : first + prompts_per_batch]
            outputs = generate_batch(model, tokenizer, [row["prompt"] for row in batch], config)
            for index, row in enumerate(batch):
                records.append(vote_record(row, outputs[index * samples : (index + 1) * samples]))
            correct = sum(record["correct_maj"] for record in records)
            LOGGER.info(
                "voted on %d/%d in %.0f s, maj@%d accuracy so far %.3f",
                len(records),
                len(rows),
                time.perf_counter() - start,
                samples,
                correct / len(records),
            )
    return records, time.perf_counter() - start


def summarize_votes(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """maj@8 accuracy over records, with the single-sample figures it is compared against."""
    n = len(records)
    if n == 0:
        raise ValueError("cannot summarize zero records")
    samples = sum(len(record["votes"]) for record in records)
    return {
        "n": n,
        "samples": samples // n,
        "acc_maj": sum(bool(record["correct_maj"]) for record in records) / n,
        "acc_sample_mean": sum(record["n_correct"] for record in records) / samples,
        "agreement": sum(record["n_agree"] for record in records) / samples,
        "unparsed_maj": sum(record["pred_maj"] is None for record in records),
        "unparsed_samples": samples - sum(record["n_parsed"] for record in records),
        "mean_len": sum(sum(record["n_tokens"]) for record in records) / samples,
        "trunc_rate": sum(sum(record["truncated"]) for record in records) / samples,
    }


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


def subset_metrics(
    records: Sequence[Mapping[str, Any]], *, votes: bool = False
) -> dict[str, dict[str, Any]]:
    """Test metrics on the 1,219 unseen problems, on all 1,319, and on the pilots' first 100."""
    summary = summarize_votes if votes else summarize
    primary = [r for r in records if parse_id(r["id"])[1] >= PILOT_TEST_COUNT]
    pilot = [r for r in records if parse_id(r["id"])[1] < PILOT_TEST_COUNT]
    return {
        "primary_1219": summary(primary),
        "all_1319": summary(records),
        "pilot_first_100": summary(pilot),
    }


def records_stem(split: str, step: int, limit: int | None, maj8: bool) -> str:
    """File stem for one scoring pass, such as test_step150_maj8 or validation_step0_n16."""
    return f"{split}_step{step}" + (f"_n{limit}" if limit else "") + ("_maj8" if maj8 else "")


def paired_bootstrap(
    first: Sequence[float],
    second: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, Any]:
    """Mean per-problem gap `first - second` with a percentile bootstrap interval over problems.

    Both inputs hold one value per problem, in the same problem order. Each resample draws the
    problems with replacement and keeps the pairing, so a problem's two scores always move together.
    NumPy's legacy RandomState stream keeps the interval the same on every machine.
    """
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("paired_bootstrap needs two equal-length, non-empty lists of scores")
    diff = a - b  # [n_problems]
    rng = np.random.RandomState(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 1000):
        count = min(1000, resamples - start)
        picks = rng.randint(0, diff.size, size=(count, diff.size))  # [count, n_problems]
        means[start : start + count] = diff[picks].mean(axis=1)
    tail = (1.0 - level) / 2
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return {
        "gap": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "level": level,
        "resamples": resamples,
        "n": int(diff.size),
    }


def primary_correctness(run_dir: Path) -> dict[str, bool]:
    """Greedy flexible correctness per problem on the 1,219 unseen test problems, for one run.

    A run has exactly one greedy test file, since the test split is scored once per checkpoint.
    """
    files = [
        path
        for path in sorted((run_dir / "eval").glob("test_step*.jsonl"))
        if not path.stem.endswith("_maj8")
    ]
    if len(files) != 1:
        raise ValueError(f"{run_dir.name}: expected one greedy test file, found {len(files)}")
    records = read_jsonl(files[0])
    primary = {
        record["id"]: bool(record["correct_flexible"])
        for record in records
        if parse_id(record["id"])[1] >= PILOT_TEST_COUNT
    }
    expected = N_TEST - PILOT_TEST_COUNT
    if len(primary) != expected:
        raise ValueError(f"{files[0]}: {len(primary)} primary problems, expected {expected}")
    return primary


def method_report(runs_dir: Path = RUNS_DIR) -> dict[str, Any]:
    """Seed mean and spread per method, and a paired bootstrap interval for each method gap.

    Only runs with a greedy test score count. A gap is computed when both of its methods have at
    least one such run, on correctness averaged over each method's seeds.
    """
    methods: dict[str, dict[str, Any]] = {}
    averaged: dict[str, np.ndarray] = {}
    ids: list[str] | None = None
    for method, pattern in METHOD_RUNS.items():
        scored = [
            path
            for path in counted_runs(runs_dir, pattern)
            if any((path / "eval").glob("test_step*.jsonl"))
        ]
        if not scored:
            continue
        per_run = [primary_correctness(path) for path in scored]
        if ids is None:
            ids = sorted(per_run[0])
        if any(sorted(run) != ids for run in per_run):
            raise ValueError(f"{method}: runs were scored on different problems")
        matrix = np.array(
            [[run[i] for i in ids] for run in per_run], dtype=float
        )  # [seeds, problems]
        accuracies = [float(value) for value in matrix.mean(axis=1)]
        averaged[method] = matrix.mean(axis=0)  # [problems]
        methods[method] = {
            "runs": [path.name for path in scored],
            "acc_flex_1219": accuracies,
            "mean": statistics.fmean(accuracies),
            "std": statistics.stdev(accuracies) if len(accuracies) > 1 else None,
        }
    gaps = {
        f"{first}-{second}": {
            **paired_bootstrap(averaged[first], averaged[second]),
            "seeds": [len(methods[first]["runs"]), len(methods[second]["runs"])],
        }
        for first, second in GAPS
        if first in averaged and second in averaged
    }
    return {"n_problems": len(ids or []), "methods": methods, "gaps": gaps}


def write_report(runs_dir: Path, path: Path) -> dict[str, Any]:
    """Compute the method report, save it, and log one line per method and per gap."""
    report = method_report(runs_dir)
    write_json(path, report)
    for method, entry in report["methods"].items():
        spread = "n/a" if entry["std"] is None else f"{entry['std']:.4f}"
        LOGGER.info(
            "%s: mean %.4f, seed std %s over %d run(s) %s",
            method,
            entry["mean"],
            spread,
            len(entry["runs"]),
            entry["runs"],
        )
    for name, gap in report["gaps"].items():
        LOGGER.info(
            "gap %s: %+.4f, 95%% interval %+.4f to %+.4f (%d resamples over %d problems)",
            name,
            gap["gap"],
            gap["low"],
            gap["high"],
            gap["resamples"],
            gap["n"],
        )
    if not report["methods"]:
        LOGGER.warning("no run under %s has a greedy test score yet", runs_dir)
    return report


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
    parser.add_argument("--probe", action="store_true", help="score the 500 probe problems")
    parser.add_argument(
        "--maj8", action="store_true", help="majority vote of 8 samples instead of greedy decoding"
    )
    parser.add_argument(
        "--report", action="store_true", help="no scoring: seed means and method gaps from runs/"
    )
    parser.add_argument("--limit", type=int, help="not with --final: score the first N problems")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for set_seed (decoding is greedy)"
    )
    parser.add_argument("--run-id", help="override the run id the scores are filed under")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH, help="summary.csv to update")
    args = parser.parse_args(argv)
    if args.final and args.probe:
        parser.error("--final and --probe score different sets; pass one of them")
    if args.report and (args.final or args.probe or args.maj8 or args.limit is not None):
        parser.error("--report reads saved scores and takes no scoring options")
    if args.final and args.limit is not None:
        parser.error("--limit cannot be combined with --final; the test split is scored in full")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Score one checkpoint on validation (or test with --final) and write records and summary."""
    args = parse_args(argv)
    if args.report:
        setup_logging()
        try:
            write_report(args.runs_dir, args.summary.with_name(REPORT_PATH.name))
        finally:
            # The table is rebuilt even when the report cannot be computed.
            filled = refresh_summary(args.runs_dir, args.summary)
            LOGGER.info("%s filled from saved scores for %s", args.summary, filled)
        return 0
    info = resolve_checkpoint(args.checkpoint, args.run_id)
    run_dir = args.runs_dir / info.run_id
    setup_logging(run_dir / "eval.log")
    set_seed(args.seed)
    split = "test" if args.final else "probe" if args.probe else "validation"
    stem = records_stem(split, info.step, args.limit, args.maj8)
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
    if args.final:
        rows = load_rows("test", allow_test=True)
    elif args.probe:
        rows = load_probe_rows()
    else:
        rows = load_rows("validation")
    if args.limit is not None:
        rows = rows[: args.limit]
    model, tokenizer = load_model(args.checkpoint, device)
    score = evaluate_rows_maj if args.maj8 else evaluate_rows
    try:
        records, seconds = score(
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
        **peak_memory_gb(),
        **(summarize_votes(records) if args.maj8 else summarize(records)),
    }
    if args.final:
        summary["subsets"] = subset_metrics(records, votes=args.maj8)
    write_jsonl(records_path, records)
    write_json(records_path.with_suffix(".json"), summary)
    if args.maj8:
        LOGGER.info(
            "%s: maj@%d %.4f, single-sample mean %.4f, agreement %.4f, unparsed votes %d, mean "
            "tokens %.1f, truncated %.4f, %.3f s per problem",
            stem,
            summary["samples"],
            summary["acc_maj"],
            summary["acc_sample_mean"],
            summary["agreement"],
            summary["unparsed_maj"],
            summary["mean_len"],
            summary["trunc_rate"],
            summary["seconds_per_problem"],
        )
    else:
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
    if args.final and args.maj8:
        write_summary_cells(
            info, {"maj8": summary["subsets"]["primary_1219"]["acc_maj"]}, args.summary
        )
    elif args.final:
        write_summary_row(info, summary["subsets"], args.summary)
    elif args.probe and args.limit is None and not args.maj8:
        write_summary_cells(info, {"probe_acc": summary["acc_flex"]}, args.summary)
    return 0


def greedy_cells(subsets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summary columns of a greedy test pass; rates and length use the 1,219 set."""
    primary, full = subsets["primary_1219"], subsets["all_1319"]
    return {
        "acc_flex_1219": primary["acc_flex"],
        "acc_strict_1219": primary["acc_strict"],
        "acc_flex_1319": full["acc_flex"],
        "format_rate": primary["format_rate"],
        "mean_len": primary["mean_len"],
        "trunc_rate": primary["trunc_rate"],
    }


def write_summary_row(
    info: CheckpointInfo, subsets: Mapping[str, Mapping[str, Any]], path: Path
) -> None:
    """Fill a run's summary.csv row from its test scores."""
    write_summary_cells(info, greedy_cells(subsets), path)


def refresh_summary(runs_dir: Path, path: Path) -> list[str]:
    """Fill summary.csv again from every run's saved test, maj@8, and probe summaries.

    Scoring fills a run's row as it goes, so a summary.csv carried over from an older output can
    lack rows that runs/ still holds. A run gets a row when it has its one greedy test summary; the
    probe and maj@8 cells come from the summaries at the same step. Returns the run ids filled.
    """
    filled: list[str] = []
    if not runs_dir.is_dir():
        return filled
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        eval_dir = run_dir / "eval"
        tests = sorted(
            p
            for p in eval_dir.glob("test_step*.json")
            if re.fullmatch(r"test_step\d+\.json", p.name)
        )
        if len(tests) != 1:
            continue
        try:
            test = read_json(tests[0])
            step = int(test["step"])
            cells = greedy_cells(test["subsets"])
            vote, probe = (
                eval_dir / f"test_step{step}_maj8.json",
                eval_dir / f"probe_step{step}.json",
            )
            if vote.is_file():
                cells["maj8"] = read_json(vote)["subsets"]["primary_1219"]["acc_maj"]
            if probe.is_file():
                cells["probe_acc"] = read_json(probe)["acc_flex"]
            source = None if run_dir.name == UNTUNED_RUN_ID else run_dir
            if source is not None:
                cells["best_step"] = step
            # The run's own files (config.yaml, timing.json) are read here too.
            write_summary_cells(CheckpointInfo(run_dir.name, step, source), cells, path)
        except (KeyError, TypeError, ValueError) as exc:
            LOGGER.warning(
                "%s: a saved file is unreadable (%r); its row is left as it was",
                run_dir.name,
                exc,
            )
            continue
        filled.append(run_dir.name)
    return filled


def write_summary_cells(info: CheckpointInfo, cells: Mapping[str, Any], path: Path) -> None:
    """Put `cells` into a run's summary.csv row, with the columns the run itself knows."""
    row: dict[str, Any] = {"run_id": info.run_id, **cells}
    if info.source_run_dir is not None:
        row = {**run_summary_fields(info.source_run_dir), **row, "run_id": info.run_id}
    elif info.run_id == UNTUNED_RUN_ID:
        row.update(method="untuned", t4_hours=0.0)
    upsert_summary_row(row, path)
    LOGGER.info("updated %s for %s with %s", path, info.run_id, sorted(cells))


if __name__ == "__main__":
    raise SystemExit(main())
