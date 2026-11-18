"""The Gradio page's logic: picker labels, gold lookup, verdict lines, and the order of answers."""

from __future__ import annotations

from pathlib import Path

import pytest

from data import SYSTEM_PROMPT, build_prompt
from demo import (
    NO_QUESTION,
    WAITING,
    Responder,
    build_page,
    example_label,
    gold_for,
    parse_args,
    trained_label,
    verdict,
)
from utils import write_json

ROWS = [
    {
        "id": "train-00007",
        "prompt": build_prompt("Ada has 3 pens and buys 4 more.\nHow many?"),
        "target": "7",
    },
    {"id": "train-00042", "prompt": build_prompt("A tank holds 2.5 liters. " * 8), "target": "2.5"},
]


def reply(text: str, n_tokens: int = 12, truncated: bool = False):
    """A generation function that always gives the same completion and records its prompts."""
    prompts: list[list[dict[str, str]]] = []

    def generate(prompt: list[dict[str, str]]) -> tuple[str, int, bool]:
        prompts.append(prompt)
        return text, n_tokens, truncated

    generate.prompts = prompts  # type: ignore[attr-defined]
    return generate


def test_picker_labels_carry_the_id_and_a_one_line_question() -> None:
    """Line breaks are flattened and long questions are cut to a fixed width."""
    assert example_label(ROWS[0]) == "train-00007  Ada has 3 pens and buys 4 more. How many?"
    long = example_label(ROWS[1])
    assert long.startswith("train-00042  A tank holds 2.5 liters.") and long.endswith("...")
    assert len(long) == len("train-00042  ") + 90


def test_gold_is_known_only_for_a_validation_problem_word_for_word() -> None:
    """Surrounding space is ignored; any other change to the text means no gold answer."""
    assert gold_for("  Ada has 3 pens and buys 4 more.\nHow many?\n", ROWS) == "7"
    assert gold_for("Ada has 3 pens and buys 5 more.\nHow many?", ROWS) is None
    assert gold_for("", ROWS) is None


def test_verdict_marks_an_answer_only_when_the_gold_is_known() -> None:
    """Right and wrong need a gold answer; without one the line gives the parsed number alone."""
    assert (
        verdict("3 + 4 = 7\n#### 7", 9, False, "7")
        == "Final answer 7. **Right** (gold answer 7). 9 tokens."
    )
    assert (
        verdict("so \\boxed{8}", 5, False, "7")
        == "Final answer 8. **Wrong** (gold answer 7). 5 tokens."
    )
    assert verdict("#### 2.5", 4, False, None) == "Final answer 2.5. 4 tokens."
    assert verdict("I am not sure.", 6, False, None) == "No final number found. 6 tokens."
    assert verdict("I am not sure.", 6, True, "7") == (
        "No final number found. **Wrong** (gold answer 7). 6 tokens. "
        "The answer ran into the token limit."
    )


def test_answers_arrive_base_first_and_use_the_scoring_prompt() -> None:
    """Both models get the system prompt and the question, and the base answer shows first."""
    base, trained = reply("#### 6"), reply("3 + 4 = 7\n#### 7", 9)
    responder = Responder(base, trained, ROWS)
    question = responder.question_for("train-00007")
    assert question == "Ada has 3 pens and buys 4 more.\nHow many?"
    steps = list(responder.answer(question))
    assert steps[0] == (WAITING, "", WAITING, "")
    assert steps[1] == (
        "Final answer 6. **Wrong** (gold answer 7). 12 tokens.",
        "#### 6",
        WAITING,
        "",
    )
    assert steps[2] == (
        "Final answer 6. **Wrong** (gold answer 7). 12 tokens.",
        "#### 6",
        "Final answer 7. **Right** (gold answer 7). 9 tokens.",
        "3 + 4 = 7\n#### 7",
    )
    expected = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    assert base.prompts == [expected] and trained.prompts == [expected]


def test_a_typed_question_gets_no_mark_and_a_blank_one_no_generation() -> None:
    """A question outside the validation set is answered without right or wrong."""
    base, trained = reply("#### 10"), reply("#### 12")
    responder = Responder(base, trained, ROWS)
    last = list(responder.answer("What is 5 plus 7?"))[-1]
    assert last[0] == "Final answer 10. 12 tokens." and last[2] == "Final answer 12. 12 tokens."
    assert list(responder.answer("   ")) == [(NO_QUESTION, "", NO_QUESTION, "")]
    assert responder.question_for(None) == "" and responder.question_for("train-99999") == ""
    assert len(base.prompts) == 1


def test_trained_label_reads_the_run_and_step(tmp_path: Path) -> None:
    """A best/ folder is named by its run and step; anything else by what was passed."""
    best = tmp_path / "grpo-g8-s1" / "best"
    write_json(best / "score.json", {"step": 150, "acc_flex": 0.62})
    assert trained_label(str(best)) == "Trained (grpo-g8-s1, step 150)"
    assert trained_label("Qwen/Qwen2.5-0.5B-Instruct") == "Trained (Qwen/Qwen2.5-0.5B-Instruct)"
    assert parse_args(["--trained", str(best)]).max_new_tokens == 384


def test_the_page_builds_with_the_picker_and_both_columns() -> None:
    """With gradio installed, the page has the picker's choices and the two answer boxes."""
    pytest.importorskip("gradio")
    page = build_page(Responder(reply("#### 1"), reply("#### 2"), ROWS), "base", "Trained (x)")
    components = list(page.blocks.values())
    dropdowns = [c for c in components if type(c).__name__ == "Dropdown"]
    assert [value for _, value in dropdowns[0].choices] == ["train-00007", "train-00042"]
    boxes = [c for c in components if type(c).__name__ == "Textbox"]
    assert [box.label for box in boxes] == ["Question", "Full answer", "Full answer"]
