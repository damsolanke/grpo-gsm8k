"""GSM8K loading, the fixed seed-0 splits, the probe set, and the chat prompts every script shares.

`python data.py` writes data/splits.json once and refuses to replace a different file.
`python data.py --check` confirms the committed file still matches a fresh build. Training and
validation read ids from that file. The test split opens only through
`load_rows("test", allow_test=True)`, which only `evaluate.py --final` calls.

`python data.py --probe` does the same for data/probe.jsonl, 500 templated arithmetic word problems
of two to four operations with computed answers. They are used only for evaluation.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, load_dataset

from utils import (
    REPO_ROOT,
    read_json,
    read_jsonl,
    set_seed,
    setup_logging,
    write_json,
    write_jsonl,
)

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
PROBE_PATH = REPO_ROOT / "data" / "probe.jsonl"
N_PROBE = 500
PROBE_SEED = 0
SYSTEM_PROMPT = "Reason step by step, then give the final answer on the last line as: #### <number>"

_CALCULATOR_NOTE = re.compile(r"<<[^<>]*>>")
_ID_PATTERN = re.compile(r"(train|test)-(\d{5})")

_NAMES = ("Ada", "Ben", "Chidi", "Dana", "Elena", "Farid", "Grace", "Hugo", "Ines", "Jonah")
_ITEMS = ("notebooks", "candles", "mugs", "posters", "plants", "scarves")
_THINGS = ("marbles", "stickers", "stamps", "shells", "trading cards", "beads")
_PURCHASES = ("bicycle helmet", "desk lamp", "pair of boots", "board game", "backpack")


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


def _pick(rng: np.random.RandomState, options: tuple[str, ...]) -> str:
    """One entry of a tuple, drawn from the seeded stream."""
    return options[int(rng.randint(len(options)))]


def _between(rng: np.random.RandomState, low: int, high: int) -> int:
    """An integer from low to high, both included."""
    return int(rng.randint(low, high + 1))


def _probe_change(rng: np.random.RandomState) -> tuple[str, int]:
    """Two operations: bill - count * price."""
    name, item = _pick(rng, _NAMES), _pick(rng, _ITEMS)
    count, price = _between(rng, 2, 9), _between(rng, 2, 12)
    bills = [bill for bill in (20, 50, 100, 200) if bill > count * price]
    bill = bills[int(rng.randint(len(bills)))]
    question = (
        f"{name} buys {count} {item} at ${price} each and pays with a ${bill} bill. "
        f"How many dollars of change does {name} get back?"
    )
    return question, bill - count * price


def _probe_trip(rng: np.random.RandomState) -> tuple[str, int]:
    """Two operations: speed * hours + extra."""
    speed, hours, extra = _between(rng, 20, 65), _between(rng, 2, 6), _between(rng, 5, 40)
    question = (
        f"A bus drives at {speed} miles per hour for {hours} hours and then goes {extra} more "
        "miles on side roads. How many miles does it travel in all?"
    )
    return question, speed * hours + extra


def _probe_collection(rng: np.random.RandomState) -> tuple[str, int]:
    """Two operations: start - given + found."""
    name, things = _pick(rng, _NAMES), _pick(rng, _THINGS)
    start, given, found = _between(rng, 40, 120), _between(rng, 5, 35), _between(rng, 3, 30)
    question = (
        f"{name} has {start} {things}. {name} gives {given} of them to a friend and later finds "
        f"{found} more. How many {things} does {name} have now?"
    )
    return question, start - given + found


def _probe_bakery(rng: np.random.RandomState) -> tuple[str, int]:
    """Three operations: (trays * per_tray - sold) / box."""
    trays, per_tray, box = _between(rng, 3, 9), _between(rng, 8, 24), _between(rng, 4, 8)
    baked = trays * per_tray
    boxes = _between(rng, 2, (baked - 5) // box)
    sold = baked - boxes * box
    question = (
        f"A bakery bakes {trays} trays of {per_tray} muffins each. It sells {sold} muffins in the "
        f"morning and packs the rest into boxes of {box}. How many boxes does it fill?"
    )
    return question, boxes


def _probe_eggs(rng: np.random.RandomState) -> tuple[str, int]:
    """Three operations: (hens * eggs - kept) * price."""
    name = _pick(rng, _NAMES)
    hens, eggs, price = _between(rng, 4, 12), _between(rng, 3, 7), _between(rng, 2, 5)
    kept = _between(rng, 2, 10)
    question = (
        f"{name} keeps {hens} hens, and each hen lays {eggs} eggs a week. {name} keeps {kept} "
        f"eggs for the family and sells the rest for ${price} each. How many dollars does {name} "
        "make from eggs each week?"
    )
    return question, (hens * eggs - kept) * price


def _probe_savings(rng: np.random.RandomState) -> tuple[str, int]:
    """Three operations: (weekly * weeks - spent) / jars."""
    name, purchase = _pick(rng, _NAMES), _pick(rng, _PURCHASES)
    weekly, weeks, jars = _between(rng, 10, 40), _between(rng, 4, 12), _between(rng, 2, 5)
    saved = weekly * weeks
    each = _between(rng, 5, (saved - 10) // jars)
    spent = saved - each * jars
    question = (
        f"{name} saves ${weekly} a week for {weeks} weeks, spends ${spent} on a {purchase}, and "
        f"splits what is left equally among {jars} savings jars. How many dollars go into each "
        "jar?"
    )
    return question, each


def _probe_school(rng: np.random.RandomState) -> tuple[str, int]:
    """Four operations: (classes * students - absent) / team * pencils."""
    classes, students = _between(rng, 3, 8), _between(rng, 18, 30)
    team, pencils = _between(rng, 3, 6), _between(rng, 2, 5)
    enrolled = classes * students
    absent = enrolled % team + team * _between(rng, 0, 2)
    if absent == 0:
        absent = team
    question = (
        f"A school has {classes} classes of {students} students each. On a trip day {absent} "
        f"students are absent, and the rest form teams of {team}. Each team gets {pencils} "
        "pencils. How many pencils are handed out?"
    )
    return question, (enrolled - absent) // team * pencils


def _probe_wages(rng: np.random.RandomState) -> tuple[str, int]:
    """Four operations: (rate * hours * days - fees) / people."""
    name = _pick(rng, _NAMES)
    rate, hours, days = _between(rng, 12, 30), _between(rng, 4, 8), _between(rng, 3, 6)
    people = _between(rng, 2, 4)
    earned = rate * hours * days
    fees = _between(rng, 20, 90)
    fees += (earned - fees) % people
    question = (
        f"{name} earns ${rate} an hour and works {hours} hours a day for {days} days. After paying "
        f"${fees} in fees, {name} splits the rest equally among {people} family members. How many "
        "dollars does each one get?"
    )
    return question, (earned - fees) // people


ProbeTemplate = Callable[[np.random.RandomState], tuple[str, int]]
# (name, operations in the solution, generator); the probe set cycles through them in this order.
PROBE_TEMPLATES: tuple[tuple[str, int, ProbeTemplate], ...] = (
    ("change", 2, _probe_change),
    ("trip", 2, _probe_trip),
    ("collection", 2, _probe_collection),
    ("bakery", 3, _probe_bakery),
    ("eggs", 3, _probe_eggs),
    ("savings", 3, _probe_savings),
    ("school", 4, _probe_school),
    ("wages", 4, _probe_wages),
)


def build_probe(n: int = N_PROBE, seed: int = PROBE_SEED) -> list[dict[str, Any]]:
    """`n` distinct templated word problems with computed integer answers, from a fixed seed.

    Like the splits, this uses NumPy's legacy RandomState stream, which is frozen across releases,
    so a rebuild on any machine gives the same problems. A draw that repeats an earlier question or
    gives an answer below 1 is drawn again.
    """
    rng = np.random.RandomState(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(rows) < n:
        name, n_ops, template = PROBE_TEMPLATES[len(rows) % len(PROBE_TEMPLATES)]
        question, answer = template(rng)
        if question in seen or answer < 1:
            continue
        seen.add(question)
        rows.append(
            {
                "id": f"probe-{len(rows):05d}",
                "template": name,
                "n_ops": n_ops,
                "question": question,
                "target": str(answer),
            }
        )
    return rows


def write_probe(path: Path = PROBE_PATH) -> bool:
    """Write probe.jsonl if missing; True when written, False when an identical file exists.

    An existing file that differs is never replaced, for the same reason as the splits.
    """
    rows = build_probe()
    if path.exists():
        if read_jsonl(path) == rows:
            return False
        raise FileExistsError(
            f"{path} exists and differs from a fresh build; it is never regenerated"
        )
    write_jsonl(path, rows)
    return True


def load_probe_rows(path: Path = PROBE_PATH, subset: int | None = None) -> list[dict[str, Any]]:
    """The probe set as PreparedRows (id, prompt, target), with its size and ids checked."""
    source = read_jsonl(path)
    if len(source) != N_PROBE or [row["id"] for row in source] != [
        f"probe-{i:05d}" for i in range(N_PROBE)
    ]:
        raise ValueError(f"{path}: expected {N_PROBE} rows with ids probe-00000 onward")
    if subset is not None:
        source = source[:subset]
    return [
        {"id": row["id"], "prompt": build_prompt(row["question"]), "target": row["target"]}
        for row in source
    ]


def main(argv: list[str] | None = None) -> int:
    """Write data/splits.json (or data/probe.jsonl with --probe) once, or check it with --check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the file with a fresh build")
    parser.add_argument(
        "--probe", action="store_true", help="work on the probe set, not the splits"
    )
    parser.add_argument("--path", type=Path, help="file location (default: the committed file)")
    args = parser.parse_args(argv)
    setup_logging()
    set_seed(SPLIT_SEED)
    if args.probe:
        return _probe_main(args.path or PROBE_PATH, check=args.check)
    args.path = args.path or SPLITS_PATH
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


def _probe_main(path: Path, *, check: bool) -> int:
    """Write the probe file once, or compare it with a fresh build."""
    if check:
        matches = path.is_file() and read_jsonl(path) == build_probe()
        LOGGER.info("%s %s a fresh build", path, "matches" if matches else "does NOT match")
        return 0 if matches else 1
    written = write_probe(path)
    rows = load_probe_rows(path)
    LOGGER.info("%s %s: %d problems", path, "written" if written else "already present", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
