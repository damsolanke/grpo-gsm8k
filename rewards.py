"""Answer extraction shared by the GRPO rewards and evaluation, plus the reward functions TRL calls.

One `extract_answer(text, mode)` serves both, so training and scoring can never disagree about what
a completion answered.

- flexible: the first number after the last "####", or else the last number in the text.
- strict: the last non-empty line must be "####" and one number, with nothing after it but an
  optional period. Format compliance means strict extraction succeeds.

Both strip "$" and thousands commas and return a float, or None when nothing parses.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

Mode = Literal["flexible", "strict"]
RewardFunc = Callable[..., list[float]]

MARKER = "####"
TOLERANCE = 1e-6
# A minus sign counts only when no word character or closing bracket sits right before it, so "10-7"
# reads as 10 and 7 rather than 10 and -7. Commas may sit between digits but never end a number.
_NUMBER = r"(?:(?<![\w)\]])-)?\$?(?:\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+)"
_NUMBER_RE = re.compile(_NUMBER)
_STRICT_LINE_RE = re.compile(rf"{MARKER}\s*({_NUMBER})\s*\.?")


def _to_float(token: str) -> float | None:
    """Float value of a matched number with "$" and commas removed, or None if it does not parse."""
    try:
        value = float(token.replace("$", "").replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def extract_answer(text: str, mode: Mode = "flexible") -> float | None:
    """Parse the final answer of a completion under the flexible or strict rule."""
    if mode == "strict":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None
        match = _STRICT_LINE_RE.fullmatch(lines[-1])
        return _to_float(match.group(1)) if match else None
    if mode != "flexible":
        raise ValueError(f"mode must be 'flexible' or 'strict', got {mode!r}")
    _, marker, tail = text.rpartition(MARKER)
    if marker:
        after = _NUMBER_RE.search(tail)
        if after is not None:
            return _to_float(after.group())
    numbers = _NUMBER_RE.findall(text)
    return _to_float(numbers[-1]) if numbers else None


def is_correct(pred: float | None, target: str | float) -> bool:
    """True when a parsed answer matches the target within 1e-6; an unparsed answer is wrong."""
    if pred is None:
        return False
    return math.isclose(pred, float(target), rel_tol=0.0, abs_tol=TOLERANCE)


def completion_text(completion: str | Sequence[Mapping[str, Any]]) -> str:
    """Text of one TRL completion, either a plain string or a list holding the assistant message."""
    if isinstance(completion, str):
        return completion
    if not completion:
        return ""
    content = completion[-1].get("content")
    return content if isinstance(content, str) else ""


def correctness_reward(
    completions: Sequence[Any], target: Sequence[str], **kwargs: Any
) -> list[float]:
    """Main reward: 1.0 when the flexible answer matches `target` within 1e-6, else 0.0.

    TRL passes the dataset's `target` column by name, along with prompts and other columns in
    `kwargs`.
    """
    return [
        float(is_correct(extract_answer(completion_text(completion), "flexible"), gold))
        for completion, gold in zip(completions, target, strict=True)
    ]


def format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Format signal, 1.0 when strict extraction succeeds, else 0.0 (weight 0.1 in the ablation)."""
    return [
        float(extract_answer(completion_text(completion), "strict") is not None)
        for completion in completions
    ]


REWARDS: dict[str, tuple[tuple[RewardFunc, ...], tuple[float, ...]]] = {
    "main": ((correctness_reward,), (1.0,)),
    "format": ((correctness_reward, format_reward), (1.0, 0.1)),
}


def reward_setup(name: str) -> tuple[list[RewardFunc], list[float]]:
    """Reward functions and TRL reward_weights for a config's `reward` value.

    "main" is 1.0 * correct. "format" is 1.0 * correct + 0.1 * strict_ok, kept as two functions so
    TRL logs each part separately while still summing them, weighted, before computing advantages.
    """
    if name not in REWARDS:
        raise ValueError(f"unknown reward {name!r}; choose from {sorted(REWARDS)}")
    funcs, weights = REWARDS[name]
    return list(funcs), list(weights)
