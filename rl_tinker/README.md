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

The repo's own venv must exist too (`uv sync` at the repo root): test.sh's `finalize.py` runs on its python,
as it does under Harbor. The Qwen3.8 tokenizer is downloaded from Hugging Face on first use.

## Run

```bash
set -a; source ~/.api_keys >/dev/null 2>&1; set +a                       # TINKER_API_KEY, ANTHROPIC_API_KEY
cd rl_tinker && uv run p2c-rl-train run_name=rr106-medium dry_run=True    # layout only: no Tinker, no judge
cd rl_tinker && uv run p2c-rl-train run_name=rr106-pilot max_steps=1 groups_per_batch=2 test_dataset=None
cd rl_tinker && setsid nohup uv run p2c-rl-train run_name=rr106-medium > ../outputs/logs/rr106-medium.log 2>&1 &
```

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
- **For whole-batch numbers,** use the `test/*` evaluations, which are not filtered, or `grades/*/*/`.
- **Rates:** read `cut_off`, `grade_failed`, `gated`, `within_word_cap` and `tool_markup`. `stop/*` and
  `group_fill` are flags on the rollouts that have them, so their mean is always 1.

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
