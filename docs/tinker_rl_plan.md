# Plan: RL training of Qwen3.8-27B on rr106 with Tinker — for review

Status: **built in `rl_tinker/` (see its README); the paid checks of §8 are not run yet.** It is built with the defaults below. An adversarial review's fixes are applied. Nothing billable has run. The goal is GRPO-style RL of
Qwen3.8-27B (LoRA rank 32, Adam lr 1e-5, 8 rollouts per task, 2 epochs, 32k output cap) on
`outputs/datasets/m1_atlas_rr106_defs_rewardkit`, with the rollouts sampled and trained on the Tinker API and
the reward given by each task's own rewardkit grader. Please review the decisions in §7.

How this was made: four investigations ran in parallel, and an independent skeptic re-checked each one against
primary sources. They covered Tinker's API and RL recipe, the reward path through rewardkit, Harbor's Tinker
support, and output lengths from the local Qwen sweep. The only call made to Tinker was the free capability
listing.

## 1. What is settled

- **Tinker serves the model.** `Qwen/Qwen3.8-27B` is trainable and sampleable with a 65,536-token context
  (`get_server_capabilities`, 2026-11-25). A 32k output plus the ~460-token prompt fits, so the 256K variant
  (`:peft:262144`, which costs more to train) is not needed.
- **Prices per 1M tokens:** prefill $0.6975 (cached $0.1395), sample $5.595, train $4.103. In RL, every sampled
  token is billed twice: at the sample rate when it is generated, and at the train rate when it is trained on.
  Source: tinker-docs `models.json`.
- **tinker-cookbook 0.7.1** (PyPI, 2026-11-20) has the RL trainer (`tinker_cookbook.rl.train`) and Qwen3.8
  renderers:
  - `qwen3_8_xhigh_reasoning` is the default.
  - `qwen3_8_medium_reasoning`, `qwen3_8_low_reasoning` and `qwen3_8_disable_thinking` are the others.
  - The renderers insert the same effort sentence as the HF chat template, so a prompt rendered on Tinker is the
    same as one rendered by our vLLM server.
- **Harbor has no RL trainer.** `harbor/llms/tinker.py` only samples, for Terminus-2. The cookbook's `harbor_rl`
  recipe is multi-turn: it runs a bash agent in a Modal sandbox and needs `environment/Dockerfile`. On any
  grading failure it returns 0. None of that fits these single-turn, container-free tasks.
  - **Decision: write a small loop on `tinker_cookbook.rl.train` that calls each task's own `tests/test.sh` on
    the host. Do not drive rollouts through Harbor.**

## 2. The reward

The reward is the one the evaluation reports: `tests/test.sh`, run as a subprocess (as
`scripts/rewardkit_calibrate.py` already does), with `TESTS_DIR` set to the task's own `tests/`, and
`OUTPUT_DIR` and `VERIFIER_DIR` set to temp folders. The step reads `verifier/reward.json`. Nothing is written
into the dataset (`PYTHONDONTWRITEBYTECODE=1`).

- **What goes into answer.json.** The single-shot agent saves the reply verbatim, and our vLLM server had
  already split the thinking off. On Tinker the sample is raw tokens, so the env must:
  1. call `renderer.parse_response`;
  2. keep only the text after the thinking (`get_text_content`);
  3. write that text to `output/answer.json`.
- **A cut-off reply.** One that hits the cap inside its thinking has no answer. The gate in `finalize.py` scores
  it 0 without a judge call, as the evaluation would.
- **A failed grade must not count as 0.** `finalize.py finish` exits 3 and deletes `reward.json` when a judge
  vote failed. Handling:
  - The env **regrades the same answer** up to 3 times, then raises.
  - The cookbook's defaults are wrong for this:
    - For Qwen it uses `FailFast`, which crashes the run on the first raise.
    - `RetryOnFailure` resamples a new answer. That pays the sample cost again, favours replies that grade
      easily, and drops the whole group of 8 once its retries run out.
  - So set `rollout_error_tolerance` only as a backstop.
- **Judge load.** One `test.sh` opens about 18–27 judge calls at once (`REWARDKIT_MAX_CONCURRENT_LLM=3`, all
  criteria in parallel). A step of 64 rollouts would open over 1,000. A module-level semaphore allows **16
  graders at once**, about 300–400 calls; about 160 concurrent calls ran cleanly in bench-m1-defs. Grading takes
  about 8–20 s per rollout, so about 1–2 minutes per step.
- **The graders' environment.** Put `harbor-rewardkit==0.2.4` (the version the tasks were checked against) in
  the training venv, so `test.sh` never falls back to `uvx`. Put the repo venv's bin on `PATH` for
  `python3`/`grade.py`, as `LocalEnvironment` does. `ANTHROPIC_API_KEY` comes from `~/.api_keys`.
- **Where the signal comes from** (the 35-task sweep, groups of 8):
  - At low and medium effort, the program-scored core varies within the group on only 7–9 of 35 tasks.
  - Most of the spread is in the judged rationale, and the judge's votes are 98.7% unanimous.
  - So a core-only reward (no judge) would leave 56–73% of groups with no gradient, against about 30% with the
    full reward.
  - **Train on the full reward.**
- **Reward hacking to watch.** The word cap (250 words, or 400 for F7) carries weight 0 and the text is not cut
  before judging, so RL can learn long rationales. We keep the reward identical to the evaluation and log the
  over-cap rate and length every step. If length grows, a follow-up can multiply the reward by
  `within_word_cap`.

## 3. Effort and the 32k cap

Taken from the local sweep (35 m1_bench_defs tasks × 16 rollouts, 128k cap):

| effort | mean reward | output mean / p95 / max | over 32k | groups of 8 not all equal |
|---|---|---|---|---|
| low | 0.393 | 1,686 / 3,327 / 7,104 | 0% | 22 / 35 |
| medium | 0.393 | 1,899 / 3,591 / 6,022 | 0% | 24 / 35 |
| xhigh | 0.358 | 15,027 / 37,434 / 54,434 | 10% | 26 / 35 |

- **xhigh** would cut 10% of rollouts at 32k. It costs about 7× more on Tinker and scores lowest.
- **Recommended: `renderer_name="qwen3_8_medium_reasoning"`**, which adds no sentence, the same prompt as the
  sweep's medium. Low is equally good and slightly shorter. The cap of 32,000 is far from binding at medium; we
  watch for length growing during training.
- **Sampling differs from the sweep.** Cookbook rollouts sample at temperature 1 with no top-k/top-p, while our
  vLLM server applied the model's top_k 20 and top_p 0.95. We keep the untruncated sampling, which keeps the
  sampler's logprobs consistent with the trainer's. We measure the step-0 baseline under the same sampling
  (§5), rather than reusing the sweep's numbers.

## 4. Training setup

`tinker_cookbook.rl.train.Config`:

| field | value | note |
|---|---|---|
| `model_name` | `Qwen/Qwen3.8-27B` | |
| `renderer_name` | `qwen3_8_medium_reasoning` | §3; the default would be xhigh |
| `lora_rank` | 32 | |
| `learning_rate` | 1e-5 | Adam β 0.9/0.95, ε 1e-8, **weight decay 0**: the trainer hard-codes its `AdamParams` (`rl/train.py:388`), so AdamW with decay > 0 needs a patched step (§7) |
| `max_tokens` | 32000 | |
| `group_size` | 8 | on the dataset builder |
| `groups_per_batch` | 8 | 8 tasks × 8 rollouts = 64 per step |
| epochs | 2 | the builder shuffles each epoch with a fixed seed. The cookbook's `num_epochs` replays the same order, so we pass 212 task slots with `num_epochs=1`: 27 steps, the last with 4 tasks |
| `loss_fn` | `importance_sampling` | synchronous, on-policy |
| `remove_constant_reward_groups` | True | skips training on groups with zero advantage. Their judge cost is already paid |
| `rollout_error_tolerance` | RetryOnFailure(max_retries=1) | backstop only; regrading happens in the env (§2) |
| `eval_every` / `save_every` | 9 / 9 | evaluations at steps 0, 9, 18 and 27 (the last step); checkpoints at steps 9, 18 and 27 |
| `log_path` | `outputs/rl/<run>/` | gitignored; metrics.jsonl gives tokens, cost and step time |

The advantage is `reward − group mean`, with no division by the SD, and the token losses are summed. The
cookbook suggests about 4e-5 as an RL start for this model (`get_lr` × 0.1). Our 1e-5 is more conservative,
which is fine; harbor_rl uses 1e-5 too.

## 5. Evaluation and contamination

- **Training on rr106 spoils three existing comparisons for the trained model.** rr106 = rr39 + gap20 + rr2_47.
  Its 59 rr39 and gap20 tasks are byte-identical to those datasets, so bench-m1-atlas-rr39-defs,
  bench-m1-atlas-gap20-defs and the oracle runs on them stop being fair for the trained model. Each instruction
  also opens with a p2c canary line, which marks it as not for training. Training on it here is deliberate, but
  the adapter should not leave this project.
- **The held-out set is `m1_bench_defs_rewardkit`.** It has 35 tasks and shares no tasks or papers with rr106.
  It already has a 16-rollout baseline for this model at each effort, from the sweep. It is used as the
  builder's test set (`RLTestSetEvaluator`): 4 samples per task, at steps 0, 9, 18 and 27 (the last). Each pass
  costs about $22 in judge spend.
- **After training:**
  1. Download the adapter (`weights.download` and `build_lora_adapter`).
  2. Serve it from our vLLM server (`--enable-lora`; llm_servers needs a LoRA option).
  3. Rerun the 16-rollout single-shot sweep on m1_bench_defs with `harbor run`, so the comparison with the
     baseline uses the same harness, sampling and grader.

## 6. Cost and time

Medium effort, 106 tasks × 8 rollouts × 2 epochs = 1,696 rollouts:

| item | estimate |
|---|---|
| Tinker: sampling (~3.2M tokens) + training (~4.0M) + prefill | ≈ $35 |
| Judge, as packaged (~$0.145–0.159 per graded rollout) | ≈ $245–270 |
| Held-out evaluations (4 passes × 35 × 4) | ≈ $90 judge + ≈ $4 Tinker |
| Pilot (§8) | ≈ $5 |
| **Total** | **≈ $390** |

- **xhigh effort** would add about $200 on Tinker.
- **Cheaper judging, if you want it:**
  - Skipping the weight-0 rationale criteria (32% of the calls) gives the same reward for about $170. It needs the
    in-process grader instead of `test.sh`: a prototype exists, and it calls rewardkit's internals.
  - One vote instead of three costs about $60–80, but changes the reward slightly.
  - Prompt caching of the judge's system block (identical across a group and across both epochs) could cut more.
    It needs a patch to rewardkit, and the saving is unconfirmed.
- **Time.** Tinker's decode speed for 64 parallel rollouts is unknown. At medium effort (≤ 6k tokens), a step
  should be the sampling time plus about 1–2 minutes of grading. Only the pilot will tell.

## 7. Decisions for you

1. **Effort:** medium (recommended), low, or xhigh (10% truncated, +$200).
2. **Weight decay:** 0 (the cookbook's Adam, recommended), or a value such as 0.01, which needs a patched train
   step.
3. **Batch:** 8 tasks per step (27 steps, recommended), or 16 (14 steps, fewer and larger updates, twice the
   judge load per step).
4. **Judge:** as packaged (identical to the evaluation, recommended), or with the weight-0 criteria skipped
   (same reward, −$75, a new grading path).
5. **Held-out evaluation:** m1_bench_defs at 4 samples × 4 passes (recommended), fewer passes, or none.
6. **Tasks:** all 106 (recommended), or without the 43 marked `open_issues` / the 1 not well-posed.

## 8. What to build, and the order

A separate uv project, `rl_tinker/`, like `llm_servers/`, so the cookbook's dependencies stay out of the repo
venv. It pins `tinker==0.40.1`, `tinker-cookbook==0.7.1`, `harbor-rewardkit==0.2.4`, and `harbor==0.26.0` for
`strip_canary`, so the training prompt is byte-identical to the evaluation's.

1. **`env.py`:**
   - `P2CTaskEnv`, single-turn: it renders `strip_canary(instruction.md)` as the only user message, parses the
     sample and grades it (§2).
   - Its group builder.
   - A dataset builder over the task folders, with the per-epoch shuffle and the m1_bench_defs test set.
2. **`grader.py`:** the `test.sh` runner, with the semaphore, the regrade on exit 3, a deadline per grade, and
   the reward-and-parts record (core, rationale, valid_answer, word cap, judge USD) logged with each rollout.
3. **`train.py`:** a chz CLI that fills the Config in §4.
4. **Offline tests:**
   - The renderer against our vLLM prompt: same tokens as the sweep's medium.
   - Parsing (thinking stripped; a cut-off reply gated to 0).
   - The grader on gold and wrong answers with a stand-in judge.
   - The regrade path.
5. **Paid checks, each only with your go-ahead:**
   1. One grade through `test.sh` on a few stored sweep answers, against their recorded rewards (≈ $1).
   2. A pilot of `max_steps=1` with 2 tasks × 8 rollouts (≈ $5), which measures step time, tokens and cost.
   3. The full run, launched detached (`setsid nohup`) under Slurm or on this host, with `metrics.jsonl` watched.

Research notes, the sketch, the prototype in-process grader and the sweep statistics are in the session
scratchpad (`tinker_research/`). They are not part of the repo.
