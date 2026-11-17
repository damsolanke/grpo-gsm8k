"""Extraction and reward cases from the spec.

Commas, dollar signs, decimals, negatives, and missing or repeated "####" lines, plus the
strict-mode trailing period and last-line rules.
"""

from __future__ import annotations

import pytest

from rewards import (
    completion_text,
    correctness_reward,
    extract_answer,
    format_reward,
    is_correct,
    reward_setup,
)


def assistant(text: str) -> list[dict[str, str]]:
    """A completion as TRL passes it for chat prompts: one assistant message."""
    return [{"role": "assistant", "content": text}]


@pytest.mark.parametrize(
    ("text", "flexible", "strict"),
    [
        ("Total cost.\n#### 1,080", 1080.0, 1080.0),
        ("#### 1,450,000", 1450000.0, 1450000.0),
        ("She pays $18 in all.\n#### $18", 18.0, 18.0),
        ("#### $1,234.50", 1234.5, 1234.5),
        ("Each costs 2.5 dollars.\n#### 3.75", 3.75, 3.75),
        ("#### .5", 0.5, 0.5),
        ("The temperature drops.\n#### -7", -7.0, -7.0),
        ("He owes -$12 now.\n#### -$12", -12.0, -12.0),
        ("####72", 72.0, 72.0),
    ],
)
def test_number_formats(text: str, flexible: float, strict: float) -> None:
    """Commas, dollar signs, decimals, and negatives parse the same way in both modes."""
    assert extract_answer(text, "flexible") == flexible
    assert extract_answer(text, "strict") == strict


def test_subtraction_is_not_a_negative_number() -> None:
    """A minus between two numbers is subtraction, so the last number stays positive."""
    assert extract_answer("10-7=3", "flexible") == 3.0
    assert extract_answer("She had 5-3 left, so 2 apples.", "flexible") == 2.0


def test_missing_marker_falls_back_to_last_number() -> None:
    """Without "####", flexible takes the last number and strict fails."""
    text = "First 48/2 = 24, then 48 + 24 = 72.\nSo the answer is 72."
    assert extract_answer(text, "flexible") == 72.0
    assert extract_answer(text, "strict") is None


def test_marker_without_number_falls_back_to_last_number() -> None:
    """A "####" with nothing numeric after it makes flexible use the last number in the text."""
    text = "The total is 12.\n####"
    assert extract_answer(text, "flexible") == 12.0
    assert extract_answer(text, "strict") is None


def test_repeated_marker_uses_the_last_one() -> None:
    """With several "####" lines, both modes read the last one."""
    text = "#### 5\nWait, I forgot the second box.\n#### 7"
    assert extract_answer(text, "flexible") == 7.0
    assert extract_answer(text, "strict") == 7.0


def test_flexible_takes_first_number_after_last_marker() -> None:
    """Flexible reads the first number after the last "####", even with more text after it."""
    assert extract_answer("#### 72 dollars and 5 cents", "flexible") == 72.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#### 72.", 72.0),
        ("#### 72 .", 72.0),
        ("#### 72..", None),
        ("#### 72!", None),
        ("#### 72 apples", None),
        ("#### 1,080,", None),
        ("The answer is #### 72", None),
        ("**#### 72**", None),
    ],
)
def test_strict_allows_only_an_optional_period(text: str, expected: float | None) -> None:
    """Strict mode accepts nothing after the number except one optional period."""
    assert extract_answer(text, "strict") == expected


def test_strict_last_line_rule() -> None:
    """Strict mode needs the answer on the last non-empty line; trailing blank lines are fine."""
    assert extract_answer("#### 72\nHope this helps!", "strict") is None
    assert extract_answer("#### 72\nHope this helps!", "flexible") == 72.0
    assert extract_answer("Work.\n#### 72\n\n   \n", "strict") == 72.0


@pytest.mark.parametrize("text", ["", "   \n", "no digits here", "####"])
def test_unparseable_returns_none(text: str) -> None:
    """Text with no number returns None in both modes."""
    assert extract_answer(text, "flexible") is None
    assert extract_answer(text, "strict") is None


def test_unknown_mode_is_rejected() -> None:
    """Only the two documented modes exist."""
    with pytest.raises(ValueError):
        extract_answer("#### 1", "loose")  # type: ignore[arg-type]


def test_is_correct_tolerance() -> None:
    """Answers match within 1e-6; None is wrong."""
    assert is_correct(72.0, "72")
    assert is_correct(72.0000004, "72")
    assert not is_correct(72.01, "72")
    assert not is_correct(None, "72")
    assert is_correct(-3.0, "-3")


def test_completion_text_shapes() -> None:
    """Plain strings, assistant message lists, empty lists, and missing content are all handled."""
    assert completion_text("#### 4") == "#### 4"
    assert completion_text(assistant("#### 4")) == "#### 4"
    assert completion_text([]) == ""
    assert completion_text([{"role": "assistant", "content": None}]) == ""


def test_correctness_reward_matches_targets() -> None:
    """The main reward is 1.0 only for a correct flexible answer."""
    completions = [assistant("#### 72"), assistant("I think 70.\n#### 70"), assistant("no idea")]
    rewards = correctness_reward(completions, target=["72", "72", "72"], prompts=None)
    assert rewards == [1.0, 0.0, 0.0]


def test_format_reward_tracks_strict_extraction() -> None:
    """The format signal is 1.0 exactly when strict extraction succeeds, right or wrong."""
    completions = [assistant("#### 70"), assistant("#### 72 apples"), assistant("72")]
    assert format_reward(completions, target=["72"] * 3) == [1.0, 0.0, 0.0]


def test_reward_setup_weights() -> None:
    """main is 1.0 * correct; format adds 0.1 * strict_ok as a second weighted function."""
    funcs, weights = reward_setup("main")
    assert [f.__name__ for f in funcs] == ["correctness_reward"] and weights == [1.0]
    funcs, weights = reward_setup("format")
    assert [f.__name__ for f in funcs] == ["correctness_reward", "format_reward"]
    assert weights == [1.0, 0.1]
    with pytest.raises(ValueError):
        reward_setup("length")
