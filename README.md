# GRPO on GSM8K with Qwen2.5-0.5B-Instruct

This repository trains Qwen2.5-0.5B-Instruct on GSM8K math word problems with GRPO (Group Relative Policy Optimization) through TRL's `GRPOTrainer`, then scores it with one shared answer parser. Built as the course project for COSC-4361 / MSAIS-5305 Deep Learning in Fall 2026, it follows the project specification submitted for the course, which is the binding reference for every setting here. Training runs in float32 on a single Kaggle T4. Tests and small evaluations run on an Apple M4 Max through PyTorch MPS.

Phase 1 covers the fixed data splits and chat prompts, the answer parser and rewards with tests, greedy scoring of the untuned model, a 30-step sanity run, and the 300-step run that counts as GRPO seed 1. Phase 2 adds the SFT baseline (`train_sft.py`), GRPO seeds 2 and 3, three ablations, the probe set, maj@8 voting, the report that compares methods, the reward-hacking watches, the Kaggle runner for the remaining runs, the Gradio page (`demo.py`), and the figures (`figures.py`). Both phases are finished, and the final scores are below.

## Team

This is an individual project, so every commit in the history is the author's own.

| Name | GitHub username |
|---|---|
| Adedamola Solanke | damsolanke |

The Setup section below installs the pinned environment, Running lists the commands that train and score each method, and Demo page starts the side-by-side page.

## Results

Every run finished by November 19, 2026, after 37.3 T4 hours over Phase 1 and four Phase 2 sessions. Test accuracy is the share of the 1,219 unseen test problems answered with the right number, from greedy decoding with up to 384 new tokens, each trained run scored once at its best validation step. The files behind this section are in `results/`.

| Method | Runs | Test accuracy | maj@8, seed 1 | Probe accuracy |
|---|---|---|---|---|
| Untuned | 1 | 35.9% | 36.6% | 34.8% |
| SFT | 3 seeds | 35.4% (36.1, 33.1, 36.9) | 43.2% | 73.1% |
| GRPO | 3 seeds | 43.5% (42.3, 46.4, 41.8) | 52.9% | 81.7% |

GRPO is ahead of the untuned model by 7.6 points, with a 95 percent paired bootstrap interval of 5.0 to 10.3, and ahead of SFT by 8.2 points (6.2 to 10.1). SFT against the untuned model is -0.6 points (-3.4 to 2.2), so SFT on the GSM8K rationales gave no measurable gain at this budget. Voting over 8 samples at temperature 1.0 adds 10.6 points for GRPO seed 1, 7.1 for SFT seed 1, and 0.7 for the untuned model.

![Accuracy on the 1,219 unseen test problems](results/figures/test_accuracy.png)

Each ablation ran once with seed 1. Groups of 4 scored 45.8%, the KL term 46.2%, and the format bonus 45.5%. All three sit inside the range of the main setting's three seeds (41.8 to 46.4), so one run each cannot separate a change from seed variance. Their probe scores were 91.8%, 91.8%, and 85.8%.

![What each change to GRPO did](results/figures/ablations.png)

No GRPO run ends its answers with a `####` line, so strict accuracy is 0 for every GRPO run, while SFT keeps the format in about 99 percent of answers. The saved test records show why. The untuned model already preferred `\boxed{}`, in 56 percent of its test answers and with 52 percent of those right. Its `####` answers, 22 percent of the total, were mostly one-line guesses with a median of 6 tokens, and 6 percent of them were right. GRPO rewards the flexible parse only, so it kept the boxed style. In `grpo-g8-format.yaml` the 0.1 bonus was earned on 2 of the 32 completions at step 1 and on none in the 299 steps after it, so it never shaped the policy.

![What a vote of 8 samples adds](results/figures/majority_vote.png)

## Layout

| Path | Role |
|---|---|
| `data.py` | GSM8K loading, the seed-0 splits, the probe set, chat prompts, and the test-split guard |
| `rewards.py` | `extract_answer(text, mode)` and the reward functions TRL calls |
| `evaluate.py` | greedy scoring on validation, on the probe set, or once on test with `--final`, plus maj@8 voting |
| `train_grpo.py` | GRPO through `GRPOTrainer`, the step log, the `best/` callback, and the reward-hacking watches |
| `train_sft.py` | the SFT baseline through `SFTTrainer`, its loss log, and the step cap |
| `utils.py` | seeding, config schema checks, logging, versions, and result files |
| `demo.py` | the Gradio page that shows the untuned and a trained model answering one problem side by side |
| `figures.py` | the final figures, drawn with matplotlib from saved scores |
| `configs/` | `grpo-sanity.yaml`, `grpo-g8.yaml`, the three ablations, and `sft.yaml` with its timing run, plus `-ga2` copies that split each batch in two |
| `data/splits.json` | the committed split, built once and never regenerated |
| `data/probe.jsonl` | the 500 probe problems, also built once from seed 0 |
| `tests/` | pytest cases for extraction, rewards, splits, prompts, configs, scoring, the SFT step cap, and the figures |
| `kaggle/` | the Phase 1 runner for a T4 kernel, its dataset tooling, and the Phase 2 runner in `phase2/` |

## Setup

The stack is pinned to the versions that ran the October pilot, which are torch 2.11.0, transformers 5.16.1, and trl 1.16.0 on Python 3.13.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/black --check -l 100 . && .venv/bin/ruff check .
```

The commands in the rest of this file assume that environment is active (`source .venv/bin/activate`).

## Data

GSM8K comes from the Hugging Face Hub (`openai/gsm8k`, config `main`), pinned to revision `740312a`. With seed 0, `data.py` holds out 300 of the 7,473 training problems for validation and keeps 7,173 for training. Seed 0 is fixed in the code, whatever `--seed` a run uses. Row ids look like `train-00042`, and `python data.py --check` confirms that `data/splits.json` still matches a fresh build.

Each prompt is the Qwen chat template applied to one fixed system message and the unchanged question. The system message reads `Reason step by step, then give the final answer on the last line as: #### <number>`.

Only `evaluate.py --final` can open the test split. Any other call raises `PermissionError` before a file is read. October pilots already scored test problems 0 to 99, so headline numbers come from the other 1,219 (`test-00100` to `test-01318`).

## Answer extraction

`extract_answer(text, "flexible")` returns the first number after the last `####`, or else the last number in the text. `extract_answer(text, "strict")` succeeds only when the last non-empty line is `####` and one number, followed by nothing except an optional period. Both modes drop `$` signs and thousands commas and return a float or `None`. Format compliance means strict extraction succeeds. An answer that does not parse counts as wrong and is tallied in every summary, never dropped.

The main reward is 1.0 when the flexible answer matches the target within 1e-6. For the format ablation, a second weighted reward function adds 0.1 when strict extraction succeeds, so TRL logs both parts.

## Running

```bash
python evaluate.py                                    # untuned model on the 300 validation problems
python evaluate.py --limit 16                         # quick local check on 16 of them
python train_grpo.py --config configs/grpo-sanity.yaml --seed 1
python train_grpo.py --config configs/grpo-g8.yaml --seed 1
python evaluate.py --final                            # untuned model on the test split, once
python evaluate.py --checkpoint runs/grpo-g8-s1/best  # a trained run on validation
python train_sft.py --config configs/sft-timing.yaml --seed 1            # 20 timed SFT steps
python train_sft.py --config configs/sft.yaml --seed 1 --fit-hours 3.39  # the SFT baseline
python train_grpo.py --config configs/grpo-g4.yaml --seed 1              # one of the ablations
python evaluate.py --probe --checkpoint runs/grpo-g8-s1/best             # the 500 probe problems
python evaluate.py --final --maj8 --checkpoint runs/grpo-g8-s1/best      # majority vote of 8 samples
python evaluate.py --report                                              # seed means and method gaps
python figures.py                                                        # the figures, from saved scores
```

A run id is the config file name plus the seed, such as `grpo-g8-s1`. Any change to reward, prompt, or length needs a new config file. Rerunning a command with the same id resumes from the newest checkpoint, and a run whose saved config no longer matches the file refuses to start. A run that already finished is left as it is, because the Trainer takes one more step when it resumes from a checkpoint already at `max_steps`.

Startup checks every config against the schema and stops with a message naming each missing, unknown, or mistyped key. YAML reads `3e-6` as a string, so learning rates are written `3.0e-6`. Both `bf16` and `fp16` must be present and false, since TRL 1.16.0 turns bf16 on when it is unset and the T4 cannot run that path. `train_grpo.py` sets the seed, the output folder, `save_total_limit=1`, float32 weights through `model_init_kwargs`, the reward weights, and `eval_strategy="no"` itself and rejects them in YAML. Every other option stays at the TRL 1.16.0 default, including `loss_type="dapo"`, `scale_rewards="group"`, gradient checkpointing on, and sampling at temperature 1.0.

The training scripts exit with 0 for success, 1 for a config error, 2 for out of memory (logged with the batch settings, never retried), 3 when training stops on a NaN or on a mean completion length under 20 tokens for 20 straight steps, and 4 when the sanity run fails its criterion.

## Ablations

Each ablation changes one setting of `grpo-g8.yaml` and runs with one seed. `grpo-g4.yaml` uses groups of 4, so a step trains on 8 prompts with 4 completions each. `grpo-g8-kl.yaml` sets `beta` to 0.04, which adds a KL term against a frozen copy of the starting model. That copy should take about 2 GB more GPU memory, the size of the float32 weights, so its `-ga2` config is the likelier path on a T4. `grpo-g8-format.yaml` switches to the format reward.

## SFT baseline

`train_sft.py` trains the same model on the same 7,173 problems with cross-entropy on the assistant completion only. Each completion is the GSM8K rationale with calculator notes removed and the `####` line kept. `sft.yaml` uses an effective batch of 16, a maximum length of 512 tokens, no packing, and a learning rate of 1e-5 for 1,347 steps, which is 3 epochs. It saves and validates every 200 steps and once more at the last step, with the same `best/` rule as GRPO.

The baseline may not use more T4 time than one GRPO run. `--fit-hours` gives that time, and `sft-timing.yaml` measures seconds per step over 20 steps, leaving out the first 2 as warm-up. When 3 epochs with their saves would not fit, `max_steps` drops to the largest count that does. The number is frozen in the run's `config.yaml` with the reason, so a resumed session keeps the same learning-rate schedule.

Its `metrics.jsonl` rows hold `loss`, `grad_norm`, `learning_rate`, `epoch`, and `step_time`. A NaN loss or gradient norm stops the run with exit code 3. `train_sft.py` sets the seed, the output folder, `save_total_limit=1`, float32 weights, and `eval_strategy="no"` itself, and every option the config does not name stays at the TRL 1.16.0 default.

## Probe set and maj@8

`data/probe.jsonl` holds 500 templated arithmetic word problems with computed answers, used only for evaluation. Eight templates cover shopping change, a bus trip, a collection, a bakery, eggs, savings, a school trip, and wages. Their solutions take two to four operations, with 189, 187, and 124 problems at each count. `python data.py --probe` writes the file once from seed 0, and `--probe --check` confirms it still matches a fresh build. A test recomputes every answer from the numbers in its question. `evaluate.py --probe` scores the set greedily and fills `probe_acc` in `results/summary.csv`.

`--maj8` replaces greedy decoding with 8 samples per problem at temperature 1.0, with `top_p=1.0`, `top_k=0`, and `repetition_penalty=1.0`. The answer is the most common parsed one, and the earliest wins a tie. Samples that do not parse do not vote. `--batch-size` still counts completions, so a batch of 32 holds 4 prompts. Records keep all 8 completions with their parsed answers, and the summary reports maj@8 beside the mean single-sample accuracy and the share of samples that agree with the vote. With `--final` the vote runs once per checkpoint on the test split and fills the `maj8` column from the 1,219 unseen problems.

## Reward-hacking watches

A GRPO run saves real completions when it shows either of two warning signs, since an earlier pilot collapsed to 5-token answers. The first sign is a step whose sampled completions average under 20 tokens. That step's completions go to `monitor/short_step<N>.jsonl` with each reward function's value and the advantage beside them. They are read from the buffer `GRPOTrainer` keeps of its latest generation batch. While the lengths stay short, the first such step and every tenth after it are saved, and the run stops after 20 in a row.

The second sign is checked at every save. It compares the mean training reward over the steps since the last validation with the same number of steps before it. When the reward rose and flexible validation accuracy fell, up to 20 problems that were answered right before and wrong now go to `monitor/diverging_step<N>.jsonl` with both completions. `monitor/events.jsonl` lists every event with its numbers. On the Phase 1 run neither sign appeared.

## Comparing methods

`python evaluate.py --report` loads no model. It reads each run's saved greedy test records and writes `results/report.json`. Every method's accuracy on the 1,219 unseen problems is given as a seed mean and standard deviation. Runs named `grpo-g8-s<seed>` or `sft-s<seed>` count toward their method, a `-ga2` fallback stands in for its original, and ablation runs are left out. Each gap between two methods carries a 95 percent paired bootstrap interval. It comes from 10,000 resamples of the problems, with correctness averaged over seeds first and each problem's two scores kept together. It then fills `results/summary.csv` again from every run's saved test, probe, and maj@8 summaries, so the table lists every scored run even when the file came from an older output.

## Figures

`python figures.py` loads no model either. It reads the saved scores under `runs/` and writes PNG files to `results/figures/`, with `figures.json` beside them holding every number that was drawn. A figure whose runs are not scored yet is skipped with a log line, so the command works at any point of Phase 2. A figure whose files cannot be read, such as a run with two greedy test files, is reported while the others are still drawn, and the command then exits with 1. When at least one figure is drawn, the older copy of any figure that was not is removed, so the folder matches the runs. When none can be drawn, as in a fresh clone that has no `runs/` folder, nothing in `results/figures/` is touched.

| File | What it shows |
|---|---|
| `test_accuracy.png` | each method's accuracy on the 1,219 unseen test problems |
| `method_gaps.png` | each gap between two methods with its bootstrap interval and the gap for every pairing of single seeds |
| `validation_curves.png` | validation accuracy at every save, for GRPO and for SFT |
| `training_curves.png` | GRPO training reward and completion length, each as a mean over the last 20 steps |
| `ablations.png` | the three ablations beside the main setting, by accuracy, format compliance, and length |
| `probe_accuracy.png` | each method's accuracy on the 500 probe problems |
| `majority_vote.png` | greedy accuracy against maj@8 for every model that has both scores |

A method keeps one color in every figure, blue for GRPO, orange for SFT, and green for the untuned model. The three were checked as a set for red-green and blue-yellow color blindness. Where a method has several seeds, the mark is their mean and the line or band through it reaches one standard deviation to each side. A mean is drawn only at steps that every seed reached, so it never mixes seed counts. The bootstrap interval covers the draw of test problems and not the choice of seed, which is why the gap figure adds the single-seed pairings. Bars start at zero. Text stays black or gray, so color only ever marks a method.

## Demo page

`demo.py` serves a local Gradio page on the laptop. It needs gradio, which is pinned in `requirements-demo.txt` and kept out of `requirements.txt` so that Kaggle sessions never install it.

```bash
uv pip install --python .venv/bin/python -r requirements-demo.txt
.venv/bin/python demo.py --trained runs/grpo-g8-s1/best
```

The page offers a picker with the 300 validation problems and a box for any other question. Both models answer greedily with the scoring settings, the untuned one first, and the full text of each answer is shown. A parsed answer is marked right or wrong only when the question is a validation problem word for word, since no gold answer exists for anything else. Two 300-token answers take about 17 seconds on the M4 Max through MPS. The page loads no outside fonts or scripts and asks for the light theme even when the system is in dark mode.

## Outputs

Everything for one run sits in `runs/<run_id>/`.

- `config.yaml` is the frozen config with library versions and the git commit.
- `metrics.jsonl` holds one StepLog per step (`reward_mean`, `reward_std`, `kl`, `completion_len_mean`, `trunc_rate`, plus `step_time` and the peak GPU memory as `peak_allocated_gb` and `peak_reserved_gb`).
- `train.log` is the timestamped log, and `tb/` holds the TensorBoard events.
- `checkpoints/` keeps the latest checkpoint only, about 5.9 GB in float32 with optimizer state.
- `best/` holds the weights, model config, tokenizer, and `score.json` for the best validation step.
- `eval/<split>_step<N>.jsonl` has one record per problem, with a summary `.json` beside it.
- `timing.json` adds up training time across sessions, and the sanity run also writes `sanity.json`.
- `monitor/` appears only when a reward-hacking watch fires, with `events.jsonl` and one file of completions per event.

After every save the callback scores the 300 validation problems in `eval()` mode under `torch.no_grad()`, then hands the model back in `train()` mode. A new `best/` replaces the old one only when flexible accuracy beats the best so far, so on a tie the earlier step stays. `results/summary.csv` gets one row per method run. Training fills `best_step` and `t4_hours`, and `evaluate.py --final` fills the test columns. The figures and the numbers behind them go to `results/figures/`.

## Kaggle

`kaggle/run_phase1.py` runs Phase 1 as a private script kernel on one T4 with internet on. It reads the code from a private dataset, `adesolanke/grpo-gsm8k-code`, which holds a tarball of the committed tree.

```bash
kaggle/make_dataset.sh                                  # builds kaggle/dist from git archive HEAD
kaggle datasets create -p kaggle/dist                   # first upload
kaggle datasets version -p kaggle/dist -m "<commit>"   # later uploads
kaggle kernels push -p kaggle
```

First the runner unpacks the code into `/kaggle/working/grpo-gsm8k` and installs the pinned versions wherever the image differs. Then it runs pytest, scores the untuned model on validation, and runs the sanity config, stopping there unless mean reward over steps 21 to 30 beats steps 1 to 10 by at least 0.15. After that come the 300-step run with validation every 50 steps and a single test-split score for the untuned model. Scoring GRPO on test waits for Phase 2, so no checkpoint choice ever sees test data. Each stage runs on GPU 0 in its own process, and the kernel always finishes normally so its output is kept. `results/phase1_status.json` records each stage, and `results/t4_hours.json` records the GPU hours.

Each GRPO `-ga2` config computes the loss on 16 completions at a time over 2 accumulation steps, so every optimizer step still sees the same 32 completions, from 4 prompts in groups of 8 or from 8 prompts in groups of 4. `sft-ga2.yaml` does the same with 8 examples at a time. Kaggle runs switch to them when the batch-32 sanity run runs out of T4 memory, when it passes but reserves more than 13.5 GB, or when `grpo-g8` itself runs out of memory. In that last case the batch-32 logs move to `runs/failed/` and `grpo-g8-ga2-s1` starts again from step 0, provided the session's 11.5-hour budget still covers it. Whichever path ran, and why, ends up in the status file.

A session that runs out of time continues in a new version with the earlier output attached as an input. Finished stages are skipped, and the GRPO run resumes from its last checkpoint and reloads `best/score.json`.

`kaggle/phase2/run_phase2.py` runs the rest in sessions of up to 12 hours. Every session attaches the same code dataset, the Phase 1 kernel's output, and from the second session on the output of the session before. Kaggle does not start a kernel that lists its own output as an input (the first try sat in the queue for 25 minutes), so two private kernels with the same runner file take turns, `adesolanke/grpo-gsm8k-phase2` and `adesolanke/grpo-gsm8k-phase2b`, and each lists the other under `kernel_sources`. A kernel that lists another one gets that kernel's newest finished output. `EARLIER_SESSIONS` in the runner is set to the number of sessions already on record before each push. A session that finds fewer than that stops at once, because starting the plan over would train runs again and score the test split a second time. The stage helpers come from `run_phase1.py`, loaded from the attached code.

```bash
kaggle/make_dataset.sh && kaggle datasets version -p kaggle/dist -m "<commit>"
kaggle kernels push -p kaggle/phase2    # sessions 1, 3 and 5
kaggle kernels push -p kaggle/phase2b   # sessions 2 and 4, the same runner file
```

Its plan is a fixed list. It scores GRPO seed 1 on the test split and the probe set, scores the untuned model on the probe set, trains GRPO seeds 2 and 3, times and trains the three SFT seeds, trains the three ablations, and takes the maj@8 votes for the untuned model and both seed-1 runs. Every training run is followed by its test and probe scores, and each session ends with `evaluate.py --report`. A job is skipped when its result already exists, so each new session continues where the last one stopped.

A job starts only when its time estimate fits into what is left of `SESSION_HOURS`, which is 10.5 so that a slow run still ends before Kaggle's 12-hour stop. Lowering it caps how much of the weekly GPU quota one session takes. An SFT run is estimated from its timing run, and until that exists from its cap of one GRPO run's time. A stage still running 11.3 hours into the session is stopped, so the kernel closes by itself and keeps its output. A training run stopped that way resumes from its checkpoint in the next session.

Disk space is the tighter limit. The session disk had 20.9 GB free in Phase 1. A float32 checkpoint with optimizer state is 5.9 GB and `best/` is 2 GB, and the Trainer in transformers 5.16.1 writes a new checkpoint before it deletes the old one. By that arithmetic a training run holds 13.8 GB at its peak, a figure worked out from file sizes and not yet measured on Kaggle. A training job therefore starts only when 15.5 GB are free, which allows three training runs in a session when no other weights are kept. The first session took 8.6 T4 hours for two GRPO runs of about 3.7 hours each and their scoring, and the timing run puts an SFT run at about 2.5 hours, so the whole plan was put at about 37 T4 hours over five sessions. It took 33.2 T4 hours over four sessions, and 37.3 with Phase 1.

Earlier outputs are restored whatever else happens, so a session that stops early still passes them on. Logs, scores, and `results/` are copied, the Phase 1 output first, so the newer copies from the session before are the ones kept. Kaggle can mount the two outputs under paths that sort either way round, and in session 3 Phase 1's older `summary.csv` and `t4_hours.json` replaced the newer ones. Each session's report now rebuilds the first, and the runner puts any session missing from the second back from `results/phase2_status.json`. Weights are read in place from the attached input, with two exceptions. An unfinished run brings its checkpoint and `best/` along and resumes. A finished run that still has a score or its maj@8 vote to come has its `best/` copied into the new output, because the next session attaches only the output of the session before it. A finished run loses its checkpoints. A run that goes out of GPU memory moves its logs to `runs/failed/` and starts again from step 0 with its `-ga2` config, and any other failure is recorded and not retried in that session. `results/phase2_status.json` lists every session and job.

Uploading `best/` weights to a private Hugging Face repository is still open. Kaggle Secrets cannot be attached to a kernel pushed through the API, and no Hugging Face token is stored there, so the weights stay in the private kernel outputs for now.
