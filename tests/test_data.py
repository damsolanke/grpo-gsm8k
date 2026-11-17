"""Split determinism and sizes, the committed splits file, row ids, and prompt shape."""

from __future__ import annotations

import numpy as np
import pytest

from data import (
    N_SOURCE_TRAIN,
    N_TEST,
    N_VALIDATION,
    SPLITS_PATH,
    SYSTEM_PROMPT,
    build_prompt,
    build_splits,
    extract_target,
    load_source,
    load_splits,
    make_id,
    parse_id,
    primary_test_ids,
    strip_calculator_notes,
    to_row,
)
from utils import read_json

SAMPLE = {
    "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?",
    "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72",
}


def test_split_sizes_and_coverage() -> None:
    """300 validation and 7,173 train ids, disjoint, covering all 7,473 training problems."""
    splits = build_splits()
    train, validation = splits["train"], splits["validation"]
    assert len(validation) == N_VALIDATION == 300
    assert len(train) == N_SOURCE_TRAIN - N_VALIDATION == 7173
    assert not set(train) & set(validation)
    positions = sorted(parse_id(row_id)[1] for row_id in train + validation)
    assert positions == list(range(N_SOURCE_TRAIN))
    assert train == sorted(train) and validation == sorted(validation)


def test_split_is_deterministic_and_ignores_global_seed() -> None:
    """The split depends only on its own seed 0, not on whatever seeded NumPy before it."""
    first = build_splits()
    np.random.seed(12345)
    np.random.rand(10)
    assert build_splits() == first
    assert build_splits(seed=1)["validation"] != first["validation"]


def test_committed_splits_match_a_fresh_build() -> None:
    """data/splits.json is the seed-0 split and passes the loader's checks."""
    assert read_json(SPLITS_PATH) == build_splits()
    splits = load_splits(SPLITS_PATH)
    assert splits["seed"] == 0


def test_first_sixteen_training_ids() -> None:
    """The sanity run's subset is the first 16 ids of the sorted training list."""
    first16 = load_splits(SPLITS_PATH)["train"][:16]
    assert len(first16) == 16 and first16[0] == "train-00000"


def test_ids_round_trip() -> None:
    """Ids are zero-padded to five digits and parse back to split and position."""
    assert make_id("train", 42) == "train-00042"
    assert parse_id("test-01318") == ("test", 1318)
    with pytest.raises(ValueError):
        parse_id("train-42")


def test_primary_test_ids_skip_the_pilot_problems() -> None:
    """Primary results use test-00100 to test-01318, the 1,219 problems the pilots never scored."""
    ids = primary_test_ids()
    assert len(ids) == 1219 == N_TEST - 100
    assert ids[0] == "test-00100" and ids[-1] == "test-01318"


def test_prompt_shape() -> None:
    """A prompt is the fixed system message followed by the unchanged question."""
    prompt = build_prompt(SAMPLE["question"])
    assert prompt == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": SAMPLE["question"]},
    ]
    assert SYSTEM_PROMPT == (
        "Reason step by step, then give the final answer on the last line as: #### <number>"
    )


def test_prepared_row_and_sft_completion() -> None:
    """PreparedRow has id, prompt, and target; the SFT completion drops only calculator notes."""
    row = to_row("train-00000", SAMPLE)
    assert set(row) == {"id", "prompt", "target"}
    assert row["target"] == "72"
    sft = to_row("train-00000", SAMPLE, with_completion=True)["completion"]
    assert sft[0]["role"] == "assistant"
    assert "<<" not in sft[0]["content"]
    assert sft[0]["content"].endswith("#### 72")
    assert "48/2 = 24 clips" in sft[0]["content"]


def test_target_normalization() -> None:
    """Gold answers lose thousands commas and dollar signs; negatives keep their sign."""
    assert extract_target("... #### 1,080") == "1080"
    assert extract_target("... #### -7") == "-7"
    assert strip_calculator_notes("5*3 = <<5*3=15>>15") == "5*3 = 15"


def test_test_split_needs_explicit_permission() -> None:
    """Only evaluate.py --final may open the test split; the guard fires before any loading."""
    with pytest.raises(PermissionError):
        load_source("test")


def test_chat_template_renders_prompt() -> None:
    """The Qwen chat template keeps the system message and ends with the assistant header."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError as exc:
        pytest.skip(f"tokenizer unavailable offline: {exc}")
    text = tokenizer.apply_chat_template(
        build_prompt(SAMPLE["question"]), add_generation_prompt=True, tokenize=False
    )
    assert text.startswith(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n")
    assert f"<|im_start|>user\n{SAMPLE['question']}<|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n")
