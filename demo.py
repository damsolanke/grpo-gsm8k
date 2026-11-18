"""Gradio page: the untuned model and a trained checkpoint answer one word problem side by side.

    python demo.py --trained runs/grpo-g8-s1/best

Pick one of the 300 validation problems or type a question. Both models decode greedily with the
settings used for scoring, and their full reasoning is shown. A parsed answer is marked right or
wrong only when the question is a validation problem word for word, because only then is the gold
answer known.

The page needs gradio, which is pinned in requirements-demo.txt and is not installed on Kaggle.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from data import build_prompt, load_rows
from evaluate import (
    BASE_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    generate_batch,
    greedy_config,
    load_model,
)
from rewards import extract_answer, is_correct
from utils import device_name, pick_device, read_json, setup_logging

LOGGER = logging.getLogger("demo")

LABEL_CHARS = 90
WAITING = "Working on it."
NO_QUESTION = "Type a question or pick a validation problem first."
# One completion for one chat prompt: (text, generated tokens, cut off at the token limit).
Generate = Callable[[list[dict[str, str]]], tuple[str, int, bool]]
# Gradio follows the system's dark mode unless the address asks for the light theme.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url.href);
  }
}
"""


def question_of(row: Mapping[str, Any]) -> str:
    """The word problem inside a prepared row's chat prompt."""
    return str(row["prompt"][-1]["content"])


def example_label(row: Mapping[str, Any]) -> str:
    """Picker label: the row id and the start of its question."""
    question = " ".join(question_of(row).split())
    if len(question) > LABEL_CHARS:
        question = question[: LABEL_CHARS - 3].rstrip() + "..."
    return f"{row['id']}  {question}"


def gold_for(question: str, rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Gold answer of the validation problem with exactly this text, or None for any other text."""
    wanted = question.strip()
    for row in rows:
        if question_of(row).strip() == wanted:
            return str(row["target"])
    return None


def format_number(value: float) -> str:
    """A number as a person writes it: 18 for 18.0, 2.5 for 2.5."""
    return f"{value:.0f}" if float(value).is_integer() else f"{value:g}"


def verdict(text: str, n_tokens: int, truncated: bool, gold: str | None) -> str:
    """One Markdown line for an answer: the parsed number, and right or wrong when gold is known."""
    parsed = extract_answer(text, "flexible")
    if parsed is None:
        line = "No final number found."
        if gold is not None:
            line += f" **Wrong** (gold answer {format_number(float(gold))})."
    else:
        line = f"Final answer {format_number(parsed)}."
        if gold is not None:
            mark = "Right" if is_correct(parsed, gold) else "Wrong"
            line += f" **{mark}** (gold answer {format_number(float(gold))})."
    line += f" {n_tokens} tokens."
    if truncated:
        line += " The answer ran into the token limit."
    return line


class Responder:
    """Answers one question with the untuned model and with the trained checkpoint."""

    def __init__(
        self, base: Generate, trained: Generate, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Keep the two generation functions and the validation rows that carry gold answers."""
        self.base = base
        self.trained = trained
        self.rows = rows

    def question_for(self, row_id: str | None) -> str:
        """Question text of a picked validation problem, or an empty box when nothing is picked."""
        for row in self.rows:
            if row["id"] == row_id:
                return question_of(row)
        return ""

    def answer(self, question: str) -> Iterator[tuple[str, str, str, str]]:
        """Yield (base verdict, base answer, trained verdict, trained answer) as each is ready.

        The untuned model's answer is shown as soon as it exists, while the trained one is still
        being generated.
        """
        if not question or not question.strip():
            yield NO_QUESTION, "", NO_QUESTION, ""
            return
        gold = gold_for(question, self.rows)
        prompt = build_prompt(question.strip())
        yield WAITING, "", WAITING, ""
        text, n_tokens, truncated = self.base(prompt)
        base_line = verdict(text, n_tokens, truncated, gold)
        yield base_line, text, WAITING, ""
        trained_text, n_tokens, truncated = self.trained(prompt)
        yield base_line, text, verdict(trained_text, n_tokens, truncated, gold), trained_text


def model_generator(checkpoint: str, max_new_tokens: int) -> Generate:
    """Load a checkpoint once and return its greedy generation function."""
    device = pick_device()
    model, tokenizer = load_model(checkpoint, device)
    config = greedy_config(model, tokenizer, max_new_tokens)
    LOGGER.info("loaded %s on %s", checkpoint, device_name(device))

    def generate(prompt: list[dict[str, str]]) -> tuple[str, int, bool]:
        """Greedy completion for one chat prompt."""
        return generate_batch(model, tokenizer, [prompt], config)[0]

    return generate


def trained_label(checkpoint: str) -> str:
    """Column heading for the trained side, with its run and step when score.json says them."""
    score = read_json(Path(checkpoint) / "score.json") if Path(checkpoint).is_dir() else None
    if not score:
        return f"Trained ({checkpoint})"
    run = Path(checkpoint).resolve().parent.name
    return f"Trained ({run}, step {score['step']})"


def build_page(responder: Responder, base_name: str, trained_name: str) -> Any:
    """The page: a problem picker, a question box, and the two answers side by side."""
    # gradio is imported here so that the rest of this module, and its tests, work without it
    import gradio as gr

    choices = [(example_label(row), row["id"]) for row in responder.rows]
    with gr.Blocks(title="GRPO on GSM8K", analytics_enabled=False) as page:
        gr.Markdown(
            "# One word problem, two models\n"
            "The same Qwen2.5-0.5B model before and after training, answering greedily. "
            "An answer is marked right or wrong only for the 300 validation problems, "
            "where the gold answer is known."
        )
        picker = gr.Dropdown(
            choices=choices, value=None, label="Validation problem", filterable=True
        )
        question = gr.Textbox(label="Question", lines=4, placeholder="Or type your own problem")
        ask = gr.Button("Answer", variant="primary")
        outputs = []
        with gr.Row():
            for name in (f"Untuned ({base_name})", trained_name):
                with gr.Column():
                    gr.Markdown(f"### {name}")
                    outputs.append(gr.Markdown())
                    outputs.append(
                        gr.Textbox(label="Full answer", lines=16, max_lines=40, interactive=False)
                    )
        picker.change(responder.question_for, picker, question)
        ask.click(responder.answer, question, outputs)
        question.submit(responder.answer, question, outputs)
    return page


def page_theme() -> Any:
    """A light theme on system fonts, so the page looks the same without a network."""
    import gradio as gr

    return gr.themes.Default(
        primary_hue="blue",
        neutral_hue="slate",
        font=["system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        font_mono=["ui-monospace", "Menlo", "monospace"],
    )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Side-by-side answers on a local Gradio page.")
    parser.add_argument("--trained", required=True, help="a best/ folder of a trained run")
    parser.add_argument("--base", default=BASE_MODEL, help="the untuned model id or folder")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Load both models and serve the page on this machine only."""
    args = parse_args(argv)
    setup_logging()
    rows = load_rows("validation")
    responder = Responder(
        model_generator(args.base, args.max_new_tokens),
        model_generator(args.trained, args.max_new_tokens),
        rows,
    )
    page = build_page(responder, args.base, trained_label(args.trained))
    page.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
        theme=page_theme(),
        js=FORCE_LIGHT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
