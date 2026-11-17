"""GSM8K loading, the fixed seed-0 splits, and the chat prompts every script shares.

`python data.py` writes data/splits.json once (it refuses to replace a different file), and `python
data.py --check` confirms the committed file still matches a fresh build. Training and validation
read ids from that file. The test split opens only through `load_rows("test", allow_test=True)`,
which only `evaluate.py --final` calls.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, load_dataset

from utils import REPO_ROOT, read_json, set_seed, setup_logging, write_json

LOGGER = logging.getLogger("data")

DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
# Pinned so the integer positions behind every id always point at the same problems.
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
N_SOURCE_TRAIN = 7473
N_TEST = 1319
N_VALIDATION = 300
SPLIT_SEED = 0
# The October pilots scored test problems 0 to 99, so primary results use the other 1,219.
PILOT_TEST_COUNT = 100
SPLITS_PATH = REPO_ROOT / "data" / "splits.json"
SYSTEM_PROMPT = "Reason step by step, then give the final answer on the last line as: #### <number>"

_CALCULATOR_NOTE = re.compile(r"<<[^<>]*>>")
_ID_PATTERN = re.compile(r"(train|test)-(\d{5})")


def make_id(split: str, index: int) -> str:
    """Stable row id such as "train-00042" from a source split and its position in that split."""
    return f"{split}-{index:05d}"


def parse_id(row_id: str) -> tuple[str, int]:
    """Split a row id back into its source split and position."""
    match = _ID_PATTERN.fullmatch(row_id)
    if match is None:
        raise ValueError(f"malformed row id {row_id!r}")
    return match.group(1), int(match.group(2))


def build_splits(
    n_source: int = N_SOURCE_TRAIN, n_validation: int = N_VALIDATION, seed: int = SPLIT_SEED
) -> dict[str, Any]:
    """Hold out `n_validation` training problems with a fixed seed, whatever --seed says.

    NumPy's legacy RandomState stream is frozen across releases (the newer Generator stream is not),
    so a rebuild on any machine gives the same ids. Both id lists are sorted.
    """
    order = np.random.RandomState(seed).permutation(n_source)
    validation = sorted(int(i) for i in order[:n_validation])
    train = sorted(int(i) for i in order[n_validation:])
    return {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "seed": seed,
        "n_source_train": n_source,
        "validation": [make_id("train", i) for i in validation],
        "train": [make_id("train", i) for i in train],
    }


def load_splits(path: Path = SPLITS_PATH) -> dict[str, Any]:
    """Read splits.json and check its sizes, overlap, and coverage before anything trains on it."""
    splits = read_json(path)
    train, validation = splits["train"], splits["validation"]
    expected = N_SOURCE_TRAIN - N_VALIDATION
    if len(validation) != N_VALIDATION or len(train) != expected:
        raise ValueError(
            f"{path}: expected {N_VALIDATION} validation and {expected} train ids, "
            f"found {len(validation)} and {len(train)}"
        )
    if set(train) & set(validation):
        raise ValueError(f"{path}: train and validation ids overlap")
    positions = {parse_id(row_id)[1] for row_id in train + validation}
    if positions != set(range(N_SOURCE_TRAIN)):
        raise ValueError(f"{path}: ids do not cover the {N_SOURCE_TRAIN} training problems exactly")
    return splits


def write_splits(path: Path = SPLITS_PATH) -> bool:
    """Write splits.json if missing; True when written, False when an identical file exists.

    An existing file that differs is never replaced, because every result is tied to the committed
    split.
    """
    splits = build_splits()
    if path.exists():
        if read_json(path) == splits:
            return False
        raise FileExistsError(
            f"{path} exists and differs from a fresh build; it is never regenerated"
        )
    write_json(path, splits)
    return True


def extract_target(answer: str) -> str:
    """Gold answer as a plain number string, the text after "####" without commas or "$"."""
    return answer.split("####")[-1].strip().replace(",", "").replace("$", "")


def strip_calculator_notes(answer: str) -> str:
    """Remove GSM8K calculator notes such as <<48/2=24>> and keep the rest, "####" line included."""
    return _CALCULATOR_NOTE.sub("", answer)


def build_prompt(question: str) -> list[dict[str, str]]:
    """Chat prompt of the fixed system message and the unchanged question."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def to_row(
    row_id: str, example: Mapping[str, str], *, with_completion: bool = False
) -> dict[str, Any]:
    """PreparedRow from the spec: id, prompt, target, and for SFT the assistant completion."""
    row: dict[str, Any] = {
        "id": row_id,
        "prompt": build_prompt(example["question"]),
        "target": extract_target(example["answer"]),
    }
    if with_completion:
        row["completion"] = [
            {"role": "assistant", "content": strip_calculator_notes(example["answer"])}
        ]
    return row


def load_source(split: str, *, allow_test: bool = False) -> Dataset:
    """One GSM8K source split at the pinned revision, with its size checked.

    Raises PermissionError for "test" unless `allow_test` is set, before anything is downloaded or
    read.
    """
    if split == "test" and not allow_test:
        raise PermissionError("the GSM8K test split is reserved for evaluate.py --final")
    if split not in ("train", "test"):
        raise ValueError(f"unknown GSM8K split {split!r}")
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=split, revision=DATASET_REVISION)
    expected = N_SOURCE_TRAIN if split == "train" else N_TEST
    if len(dataset) != expected:
        raise ValueError(f"GSM8K {split} has {len(dataset)} rows, expected {expected}")
    return dataset


def load_rows(
    split: str,
    *,
    splits_path: Path = SPLITS_PATH,
    subset: int | None = None,
    allow_test: bool = False,
    with_completion: bool = False,
) -> list[dict[str, Any]]:
    """PreparedRows for "train" or "validation" (ids from splits.json) or "test" (all 1,319).

    `subset` keeps the first N ids in file order, as the sanity run does with the first 16 training
    ids.
    """
    if split in ("train", "validation"):
        ids = load_splits(splits_path)[split]
        source_split = "train"
    elif split == "test":
        ids = [make_id("test", i) for i in range(N_TEST)]
        source_split = "test"
    else:
        raise ValueError(f"unknown split {split!r}; use train, validation, or test")
    if subset is not None:
        ids = ids[:subset]
    source = load_source(source_split, allow_test=allow_test)
    positions = [parse_id(row_id)[1] for row_id in ids]
    examples = source.select(positions)
    return [
        to_row(row_id, example, with_completion=with_completion)
        for row_id, example in zip(ids, examples, strict=True)
    ]


def primary_test_ids() -> list[str]:
    """The 1,219 test ids the pilots never scored (test-00100 to test-01318)."""
    return [make_id("test", i) for i in range(PILOT_TEST_COUNT, N_TEST)]


def main(argv: list[str] | None = None) -> int:
    """Write data/splits.json once, or check the committed file with --check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the file with a fresh build")
    parser.add_argument("--path", type=Path, default=SPLITS_PATH, help="splits file location")
    args = parser.parse_args(argv)
    setup_logging()
    set_seed(SPLIT_SEED)
    if args.check:
        matches = args.path.is_file() and read_json(args.path) == build_splits()
        LOGGER.info("%s %s a fresh build", args.path, "matches" if matches else "does NOT match")
        if matches:
            load_splits(args.path)
        return 0 if matches else 1
    written = write_splits(args.path)
    splits = load_splits(args.path)
    LOGGER.info(
        "%s %s: %d train ids, %d validation ids",
        args.path,
        "written" if written else "already present",
        len(splits["train"]),
        len(splits["validation"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
