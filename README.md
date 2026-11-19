<p align="center">
  <img src="docs/assets/hero.gif" width="100%" alt="A ruled worksheet with a GSM8K problem about Abie's 20 bags of chips. Before training, the model's answer #### 20 is struck out in red as a guess with no working. After GRPO, the model writes 20 minus 4 equals 16 and 16 plus 6 equals 22, boxes 22, and gets a red check. A red circle on the right grades GRPO at 43.5 percent, beside SFT at 35.4, untuned at 35.9, and a vote of 8 at 52.9.">
</p>

<h1 align="center">Teaching a Small Open Model to Reason with Reinforcement Learning</h1>

<p align="center">
  <b>Can a half-billion-parameter model learn grade-school math by grading its own tries?</b><br>
  GRPO against supervised fine-tuning on GSM8K, with Qwen2.5-0.5B-Instruct on one free Kaggle T4.
</p>

<p align="center">
  <a href="#the-result">The result</a> &nbsp;&middot;&nbsp;
  <a href="#see-it">See it</a> &nbsp;&middot;&nbsp;
  <a href="#what-the-model-learned">What it learned</a> &nbsp;&middot;&nbsp;
  <a href="#how-grpo-learns">How GRPO learns</a> &nbsp;&middot;&nbsp;
  <a href="#run-it">Run it</a> &nbsp;&middot;&nbsp;
  <a href="#team">Team</a> &nbsp;&middot;&nbsp;
  <a href="docs/TECHNICAL.md">Technical notes</a>
</p>

## The result

| | Untuned | SFT, 3 seeds | GRPO, 3 seeds |
|---|:---:|:---:|:---:|
| **1,219 unseen test problems** | 35.9% | 35.4% | **43.5%** |
| Vote of 8 answers, seed 1 | 36.6% | 43.2% | **52.9%** |
| 500 new templated problems | 34.8% | 73.1% | **81.7%** |

GRPO is 7.6 points ahead of the untuned model (95% interval 5.0 to 10.3) and 8.2 ahead of SFT (6.2 to 10.1). SFT gave no measurable gain.

<p align="center">
  <img src="results/figures/test_accuracy.png" width="49%" alt="Test accuracy by method, untuned 35.9 percent, SFT 35.4, GRPO 43.5">
  <img src="results/figures/majority_vote.png" width="49%" alt="A vote of 8 samples adds 0.7 points for the untuned model, 7.1 for SFT and 10.6 for GRPO">
</p>

## See it

<p align="center">
  <img src="docs/assets/demo.png" width="56%" alt="The demo page answering the chips problem. The untuned model writes #### 20 and is wrong. The trained model works it out to 22 and is right.">
</p>

The same question, before and after training. `demo.py` runs both models side by side on a laptop with the scoring settings.

## What the model learned

<p align="center">
  <img src="docs/assets/habit.png" width="82%" alt="How test answers end. Untuned, 56 percent boxed (52 percent right), 22 percent #### lines (6 percent right), 22 percent neither. After GRPO seed 1, 94 percent boxed.">
</p>

The prompt asked for a last line of `#### <number>`. When the untuned model obeyed, it mostly guessed (a median of 6 tokens, 6% right), and when it boxed its answer it showed the working (a median of 276 tokens, 52% right). GRPO pays only for a right number, so the guessing died out within a few steps, and a small format bonus never brought it back.

## How GRPO learns

1. **Sample.** The model writes 8 answers to each question.
2. **Score.** Each answer gets 1 if its final number matches the key, else 0.
3. **Compare.** Each score is set against the group's average.
4. **Update.** Answers above the average become more likely, those below less likely.

<p align="center">
  <img src="docs/assets/grpo-step.png" width="58%" alt="One question, answer key 72. Eight sampled answers, each scored 1 or 0 and compared with the group mean of 0.50.">
</p>

There is no judge model and no value network to train, which helps it fit on one free GPU.

## Run it

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate && python -m pytest -q                       # 264 tests
python train_grpo.py --config configs/grpo-g8.yaml --seed 1            # GRPO, about 3.4 h on a T4
python train_sft.py --config configs/sft.yaml --seed 1 --fit-hours 3.39  # the SFT baseline
python evaluate.py --final --checkpoint runs/grpo-g8-s1/best           # one score on the test split
uv pip install -r requirements-demo.txt && python demo.py --trained runs/grpo-g8-s1/best
```

Setup details, every command, the Kaggle runners and the design choices are in [docs/TECHNICAL.md](docs/TECHNICAL.md). The saved scores and all seven figures are in [results/](results/).

## Team

An individual project, so every commit in the history is the author's own.

| Name | GitHub username |
|---|---|
| Adedamola Solanke | [damsolanke](https://github.com/damsolanke) |

<p align="center"><sub>COSC-4361 / MSAIS-5305 Deep Learning, Fall 2026 &middot; 37.3 T4 hours over Phase 1 and four Phase 2 sessions &middot; Python 3.13, torch 2.11.0, transformers 5.16.1, trl 1.16.0</sub></p>
