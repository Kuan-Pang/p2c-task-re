# rl_tinker: RL training on the Tinker API

GRPO-style RL of a benchmark solver (default Qwen3.8-27B, LoRA rank 32) on a rewardkit dataset (default
`outputs/datasets/m1_atlas_rr106_defs_rewardkit_b1`). The design and its numbers are in
[docs/tinker_rl_plan.md](../docs/tinker_rl_plan.md).

**Where things run.**
- **On Tinker's servers:** sampling the rollouts and the LoRA training steps.
- **Here:** everything else. That is rendering the prompt, taking the answer out of each reply, and grading
  it with the task's own `tests/test.sh`. The grading runs rewardkit and makes the Claude judge calls.

The trainer is tinker-cookbook's `rl.train`. This project adds the env, the dataset and the grader.

## Setup

```bash
cd rl_tinker && uv sync          # tinker 0.40.1, tinker-cookbook 0.7.1, harbor-rewardkit 0.2.4 (+ torch)
```

Install the repository's verifier environment with `uv sync --locked --extra harbor` at the repo root.
The Qwen3.8 tokenizer is downloaded from Hugging Face on first use.

## Run

Run the launcher from the repository root. Both `train` and `eval` read the current
`~/.api_keys` on the execution host. Set `API_KEYS` to use another credentials file.
In Slurm, invoke the launcher inside the batch script so rotations made while the job is queued take effect.

```bash
bash rl_tinker/scripts/launch.sh train dataset=/path/to/train test_dataset=/path/to/eval dry_run=True
```

The launcher selects `verifier_backend=harbor`. Harbor loads each task, stages the submitted
`answer.json` into a fresh verifier environment, and writes the native trial's verifier logs.
The model sends one text answer and has no shell tools. Use `verifier_backend=local` to reproduce a
run that used the original direct-script grader. The Python entry points keep that compatibility default.

Arguments are chz `key=value` pairs; see `CLIConfig` in `src/p2c_rl_tinker/train.py`. The defaults:

| Setting | Default |
|---|---|
| Rollouts per task | 8 |
| Tasks per step | 8 |
| Passes over rr106 | 2, shuffled, giving 27 steps |
| Optimizer | Adam (weight decay 0), lr 4.275e-5 (the cookbook's recommended LoRA lr × 0.1, its RL start) |
| Output cap | 32,000 tokens |
| Renderer | `qwen3_8_medium_reasoning` |
| Held-out set | m1_bench_defs_rewardkit_b1, 35 tasks × 4, evaluated at steps 0, 9, 18 and 27 |
| Judge | the datasets' own: `_b1` is batched (one call per section), 1 vote, about $0.015 a grade |
| Gradings at once | 6 (`grader_parallel`): each costs about 4 CPU-seconds, sized for a 4-CPU allocation |

To continue a run, start it again with `behavior_if_log_dir_exists=resume`. A state-only checkpoint is saved
every step and kept for a week, so a resume repeats at most the step that was in flight. A resume that changes
the batch layout (dataset, seed, epochs, group or batch size, model, renderer) is refused.

To stop a run, send it SIGTERM (`kill <pid>` or `scancel`). It is cancelled like Ctrl-C, and the graders'
test.sh processes are killed rather than left running and billing the judge.

## On Slurm, and the benchmark jobs

`sbatch rl_tinker/scripts/rl.sbatch [key=value ...]` trains on `il-cpu` (24 CPUs, 16 graders) and then submits
the final weights' benchmark job. Settings are environment variables at the top of the script (`TRAIN`, `TEST`,
`MODEL`, `RENDERER`, `SAMPLES`, `GRADERS`, `RUN_NAME`); extra `key=value` pairs go to training.

A benchmark job is one Harbor job for one set of weights, written to `jobs/` like every other benchmark run of
the repo and shown by `harbor view jobs`:

```bash
MODEL=Qwen/Qwen3.8-27B sbatch rl_tinker/scripts/harbor_eval.sbatch     # base weights (or zai-org/GLM-5.3-Flash)
RUN=<run> sbatch rl_tinker/scripts/harbor_eval.sbatch                   # a run's final weights (CHECKPOINT=<name>)
BASE_OF=<run> sbatch rl_tinker/scripts/harbor_eval.sbatch               # the base that run started from
```

The job starts `p2c-tinker-server` (`src/p2c_rl_tinker/server.py`) on its node: an OpenAI-compatible server
that samples the weights on Tinker with the run's renderer and parses replies with `env.answer_text`, so its
answers are the ones training graded. Harbor's single-shot agent calls it as the `tinker` provider. The model
is `tinker/<base id>` or `tinker/<base id>+<run>`, and takes `configs/models/bench_tinker.yaml`'s effort, cap and
price. The job name is `<dataset>-tinker-<model>-<effort>-base-k<K>` or `<dataset>-tinker-<run>-k<K>`
(`src/p2c_rl_tinker/harbor_eval.py`). A base job is run once per model, effort, dataset and K and every
trained run is compared with it; `rl.sbatch` submits the base job only when `jobs/` has none. A job whose folder
exists is resumed. Defaults: `DATASET=outputs/datasets/m1_bench_defs_rewardkit_b1_cut_full`, `K=16`, `N=96`
trials in flight, `GRADERS=16`. The server's log, roster and job config go to `outputs/rl/harbor/<job>/`.

## What a run writes

The run folder is `outputs/rl/<run_name>/` (gitignored). It holds:

- **From tinker-cookbook:** `metrics.jsonl` (per step: reward, tokens, `cost/step_usd`, time, and our metrics
  such as `core`, `rationale`, `gated`, `judge_usd`, `within_word_cap` and `grade_failed`),
  `checkpoints.jsonl`, and rollout logs.
- `p2c_config.json`, the arguments and the layout.
- `grades/<task>/<id>/`, one folder per graded rollout: answer.json, reward.json, reward-details.json and
  test.sh's output.
- `grades/judge_spend.json`, the judge's running cost. It is a lower bound: an attempt that rewardkit aborted
  (a 429 or 529 error), or that was killed or cancelled, leaves no usage record and is only counted under
  `unrecorded_attempts`.

**Reading metrics.jsonl.**
- **`env/all/*` covers only the groups that trained.** The cookbook drops constant-reward groups (all 0 or all
  1) before it computes these, so `env/all/reward/total` is not the batch mean.
- **For whole-batch numbers,** the W&B `train/*` and `eval/*` panels read the per-rollout summaries
  before flat groups are dropped. Both use the checkpoint that produced the answers as their horizontal axis.
- **Rates:** read `cut_off`, `grade_failed`, `gated`, `within_word_cap` and `tool_markup`. `stop/*` and
  `group_fill` are flags on the rollouts that have them, so their mean is always 1.

### W&B charts

| Question | Series |
|---|---|
| Did answers improve on held-out tasks? | `eval/reward`, `eval/pass_rate`, `eval/core`, `eval/rationale` |
| How often does the explanation miss its threshold when the core answer meets its own? | `eval/rationale_miss_given_high_core` |
| How often did all answers to a training question earn the same reward? | `train/flat_group_rate`, `train/mean_group_reward_range` |
| Is the model using more tokens or hitting the cap? | `train/sampled_tokens`, `eval/answer_words`, `eval/cutoff_rate` |
| How many answers were graded successfully, and at what judge cost? | `eval/graded_rollouts`, `eval/grader_failure_rate`, `cost/judge_usd` |

Quality metrics average successfully graded answers, including format failures scored as zero.
Judge failures count toward the failure rate. The rationale-miss series omits checkpoints where no answer
met the core threshold. A standalone evaluation linked to a training run adds a history point for the
evaluated weights under `standalone_k<samples>/*`. Set `compute_post_kl=True` to plot
`train/post_update_kl`, an estimate of how far token probabilities move in one optimizer step.
This uses additional Tinker scoring calls and defaults to off.

## The reward, briefly

- **Answer and reward.** The answer is the text after the reply's first `</think>`, as vLLM's qwen3 parser
  returns it. It is graded exactly as an evaluation grades it.
- **A failed grade is not a zero.** A failed judge vote, an error or a hang is graded again, up to 3 times,
  with a backoff after an error. If it still fails, the rollout is left out of its group. A group with no
  graded rollout is skipped.
- **The load is bounded.** At most 6 gradings run at once in the process (`grader_parallel`). The limit is the
  CPU: each grading starts a rewardkit process that costs about 4 CPU-seconds, so 6 fits a 4-CPU allocation.
- **The judge is the dataset's.** The `_b1` datasets judge each section in one batched call with 1 vote, about
  10% of the cost of the original datasets' (one call per criterion, 3 votes). Its scores are not comparable
  with theirs: on the same answers it scores rationale about 0.035 lower on held-out (see
  `outputs/rl/judge_checks/analysis.txt`). Pass `dataset=` and `test_dataset=` for the original judge.
- **Sampling stops at either end token** (`<|im_end|>` or `<|endoftext|>`), as the server's does. A sampling
  call that runs past an hour is sampled again.

## Tests

```bash
cd rl_tinker && uv run pytest -q                                   # offline: no Tinker, no judge
cd rl_tinker && uv run pytest -m live tests/test_live_grader.py -q -s   # about $1 of judge calls
```
