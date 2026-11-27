# Running the benchmark with Harbor's own tools

Evaluations can run through Harbor directly: `harbor run` starts a job, Harbor's rewardkit grades each
answer, and `harbor view jobs` shows the results. The in-process runner (`p2c-pipeline +experiment=eval`)
and the task's own `grade.py` verifier still work and are unchanged; this is a second path beside them.

```bash
uv sync --extra harbor                    # once: Harbor itself
uv tool install harbor-rewardkit          # once: puts `rewardkit` on PATH (~/.local/bin)
set -a; source ~/.api_keys; set +a        # ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
export HARBOR_TELEMETRY=0                 # Harbor otherwise reports model names, token totals and mean reward

# 1. A rewardkit copy of a dataset: only for a new dataset. It writes a new folder and refuses an existing one.
#    Already built: outputs/datasets/m1_bench_defs_rewardkit and outputs/datasets/m1_bench35_rewardkit.
uv run python -m p2c_task_re.stages.rewardkit outputs/datasets/<source> outputs/datasets/<source>_rewardkit

# 2. A job config: a roster's models over that dataset (`--models id,id` keeps a subset, `--also oracle,nop`
#    adds the controls). configs/harbor/bench_m1_defs.yaml and bench_m1.yaml are the two 17-model benchmarks.
uv run python -m p2c_task_re.harbor_job configs/harbor/two_models.yaml \
    --dataset outputs/datasets/m1_bench_defs_rewardkit --roster configs/models/bench.yaml \
    --models claude-haiku-5-5,gpt-6-luna --also oracle --job-name two-models -n 6

# 3. Run it, then look at it
uv run harbor run -c configs/harbor/two_models.yaml -y
uv run harbor view jobs
uv run python scripts/harbor_job_report.py jobs/two-models        # per-model means and the judge's spend
```

Results go to `jobs/<job name>/` (gitignored), one folder per trial. `harbor view jobs` serves on
`127.0.0.1`, on the first free port from 8080, and prints the address. From a laptop, forward that port
(`ssh -N -L <port>:127.0.0.1:<port> <host>`) and open `http://localhost:<port>`. Keep the viewer on the
loopback address: it can delete jobs and start runs.

## Before a full run

- **Keys.** Every task declares `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` for its verifier, so both must be
  set whatever the judge. The Gemini and OpenRouter models of the roster need `GEMINI_API_KEY` and
  `OPENROUTER_API_KEY`, which nothing checks up front: `harbor run --dry-run` validates the config only, and
  a missing key shows as `ApiError` on every trial of those models.
- **`rewardkit` on PATH.** `test.sh` uses the installed `rewardkit` and otherwise falls back to
  `uvx --from 'harbor-rewardkit==0.2.*'`, which needs the network on every trial. The `uv tool install`
  line is not pinned; the tasks were built and checked against rewardkit 0.2.4.
- **Spend.** Judging costs about $0.16 per trial that reaches the judge with the default settings; a trial
  the gate stops costs nothing. The full definitions-only job (`jobs/bench-m1-defs`, 17 models over 35
  tasks) cost $80.32 of judging (507 judged trials, 88 stopped by the gate) and $37.21 of solver calls,
  $117.53 in all; allow about $95 of judging if every answer is gradable. Harbor's cost columns show the
  solver only; `scripts/harbor_job_report.py` adds up the judge's spend from the trial folders. There is no
  budget cap.
- **Smoke test first.** A wrong judge name or a missing `rewardkit` fails every trial, each after calling
  its model up to three times. One reference-answer trial catches that for about 20 cents; give it the same
  `--ve` flags the job will use:
  `uv run harbor run -p <dataset> -e p2c_task_re.harbor_env:LocalEnvironment -a oracle -l 1 -y`.
- **Job names.** Running the same config again resumes `jobs/<job name>`; a changed config under the same
  name is refused, and `-n` and every `--ve` are part of the config. Use a new `--job-name` for a new run.
- **Judge variables.** Keep `REWARDKIT_*` unset in the shell and change the judge only with `--ve`: a value
  exported in the shell takes effect without being stored in the job's config. `judge.model` in each trial's
  `reward-details.json` shows what graded it.

## What a rewardkit task looks like

`stages.rewardkit` copies `instruction.md`, `solution/`, `environment/` and
`tests/{gold.json, rubric.json, question.md}`, installs the current grader as `tests/grade.py`, and writes
the rest:

| File | What it does |
|---|---|
| `tests/test.sh` | Runs `finalize.py gate`, then `rewardkit` on the tests folder, then `finalize.py finish`. |
| `tests/finalize.py` | `gate`: an answer that is missing, empty, not UTF-8, not the JSON envelope, or (F5) names no primary mechanism scores 0 on every key, and no judge is called. `finish`: removes a reward for which any judge vote failed, zeroes a judged core when the answer has fields its family does not define (with a warning in `reward-details.json`), and adds `passed`. |
| `tests/core/answer.py` | Families with a fixed answer (F1 to F4, F6): one programmatic criterion that scores the answer fields against `gold.json` with `grade.score_core`, the function the old grader uses. |
| `tests/core/rubric.toml` | Families with a judged core (F5, F7): a judge file holding the rubric's `core: true` criteria at equal weight. |
| `tests/rationale/rubric.toml` | A judge file holding every other rubric criterion, weighted by its points. A 0-point criterion is judged and shown, and moves nothing. |
| `tests/{core,rationale}/judge_prompt.md` | The judge's instructions, with the task's `question.md` set in. |
| `tests/reward.toml` | `reward = w_core * core + (1 - w_core) * rationale`, with the rubric's `w_core`. |
| `tests/valid_answer.py` | Reported, not scored: the answer parses, and its rationale and its own text stay inside the word cap. |
| `task.toml` | The same `[task]` and `[metadata]`; `[verifier.env]` declares the judge settings. |

Each trial's `verifier/reward.json` has five keys, all shown by the viewer:

| Key | Meaning |
|---|---|
| `reward` | The headline score, 0 to 1. |
| `core` | The core answer score. |
| `rationale` | The share of rationale points the judge credited. |
| `passed` | 1 when `reward >= tau`, `core >= 0.9` and `rationale >= 0.5`; its mean over a job is the pass rate. |
| `valid_answer` | 1 when the answer keeps to the format. 0 means it could not be graded (then every key is 0) or ran over the word cap; `reward-details.json` says which. |

`verifier/reward-details.json` holds every criterion with the judge's three votes, its reasoning and the
judge's token use.

Judge settings: the model, votes per criterion and call mode are written into the judge files (`--judge`,
`--samples`, `--mode` of `stages.rewardkit`; defaults `anthropic/claude-sonnet-5-5`, 3, one call per
criterion), so changing the votes or the mode means repackaging. At run time
`--ve REWARDKIT_JUDGE=openai/gpt-6.1-sol` swaps the judge for a job and
`--ve REWARDKIT_REASONING_EFFORT=high` its effort.

## Running jobs

- **Models** are named `<provider>/<model id>` as Harbor expects: `anthropic/claude-opus-5`,
  `openai/gpt-6.1-sol`, `gemini/gemini-4-neon`, `openrouter/qwen/qwen4-max`, and `vllm/Qwen/Qwen3.8-27B` for
  a vLLM server of ours (`configs/models/bench_local.yaml`; llm_servers/README.md says how to start one and
  point a job at it), and `tinker/Qwen/Qwen3.8-27B` or `tinker/<base id>+<training run>` for weights sampled on
  Tinker (`configs/models/bench_tinker.yaml`; rl_tinker/README.md, "On Slurm, and the benchmark jobs"). The agent
  (`p2c_task_re.harbor_agent:SingleShotAgent`) takes provider, output cap and price from
  `configs/models/default.yaml` and every `configs/models/bench*.yaml`; `harbor_job` refuses a roster entry
  that disagrees with them.
- **Concurrency** is `-n`: whole trials in flight, judging included. A trial judges three votes at a time
  and each vote is one call per criterion, so it opens 18 to 27 judge calls at once.
  `--ve REWARDKIT_MAX_CONCURRENT_LLM=1` cuts that to 6 to 9. Start near `-n 6` to `-n 8`. The 595-trial
  job took 2 h 03 min at `-n 8` with no errored trial; nearly all of that is waiting for slow solvers
  (model calls were 14.6 of 15.8 trial-hours, Gemini 4 Carbon, Qwen 3.8 Flash and Gemini 4 Neon alone 7.8),
  and judging took a median of 8 seconds per trial. The pilot's 7.5 minutes for 105 trials had two fast
  models and does not scale.
- **Failures.** A model call that fails (`ApiError`) is retried twice and is not sent to the judge. A trial
  left without a reward because a judge call or vote failed (`RewardFileNotFoundError`) is run again from
  the start, model call included, twice at most. A verifier that runs past its 30 minutes is not retried.
  Trials that end without a reward are left out of Harbor's means, not counted as zero: check the Errors
  column and the report script's "No reward" column. In `bench-m1-defs` one model call failed and was
  retried successfully (the job page shows "1 Retries"); the failed attempt leaves no record.
- **Resuming.** `uv run harbor job resume -p jobs/<job>` continues an interrupted job at its stored
  concurrency. To also run again the trials that ended in an error, name each error type; `-f` replaces the
  default (`CancelledError`): `-f CancelledError -f RewardFileNotFoundError -f ApiError -f VerifierTimeoutError`.
- **Effort sweeps.** Harbor's stored job statistics merge the efforts of one model (the viewer's Overview
  does split them). Use one job per level so the stored means stay separate:
  `harbor_job ... --effort low --job-name bench-m1-defs-low`.
- **Controls.** `--also oracle,nop` adds the reference-answer and empty-answer agents. `nop` costs nothing:
  the gate scores it 0 before any judge call.
- **No container.** This cluster has no container runtime, so jobs use
  `p2c_task_re.harbor_env:LocalEnvironment`, which runs on the host and admits only the single-shot agent,
  the atlas agent (`p2c_task_re.harbor_atlas_agent:AtlasAgent`, `harbor_job --agent atlas`), `oracle` and
  `nop`.
- **The atlas agent.** `--agent atlas --atlas-profile configs/atlas/<profile>.yaml` runs the roster through
  the tool-using arm (docs/atlas_harness.md). The job file carries the resolved profile, a trial timeout of
  the profile's deadline plus 300 s, and a no-retry, no-grade policy for the harness's own two error
  classes. `harbor_job` refuses an atlas job with `-n` above 256; passing `-n` to
  `harbor run` beside `-c` bypasses that check, so set concurrency when writing the job.
  `scripts/atlas_job_report.py jobs/<job>` reads such a job.

## What the viewer shows

- **Jobs list:** one row per job with its agents and models, trials, errors and solver cost. The Result
  cell shows the `reward` of the first model in the job config, not of the model named beside it in the
  Models cell, which is alphabetical (for `bench-m1-defs` it reads 0.07, Claude Opus 5.5's). Open the job for
  the per-model table.
- **A job, Overview tab:** one row per model and effort with the mean of each reward key. `core`, `passed`
  and `reward` show by default (the mean of `passed` is the pass rate); `rationale` and `valid_answer` are
  under the Columns menu. Rows are unsorted: click `Mean reward` to rank the models.
- **A job, Rollouts tab:** one row per trial; filter by model, task, effort or error. Task, effort, dataset
  and token columns are under the Columns menu.
- **A trial:** the question and the model's answer with tokens and cost (Trajectory tab), the reward keys,
  and each criterion with the judge's verdict and reasoning (Verifier tab). The three votes and the judge's
  token use are in the raw `reward-details.json` shown there.
- **Compare:** select jobs in the list to see a task-by-model grid coloured by `reward`. Tasks line up only
  between jobs that used the same dataset folder: `bench-m1-defs` beside `m1-defs-pilot` shows every question
  twice, once per dataset.
- Reference-answer and empty-answer trials have no model, tokens or trajectory. A reference answer is under
  Artifacts; an empty-answer trial has no answer file at all.

## How this grader differs from `grade.py`

Kept in code, as before:

- The core score of fixed-answer families (F1 to F4, F6) is computed by the same function.
- An unusable answer scores 0 and no judge is called; so does an F5 answer without a primary mechanism.
- An answer with fields its family does not define scores 0 on the core.
- The pass rule.

Judged differently. For F5 and F7 the core criteria, and for every family the rationale criteria, go to
rewardkit's judge: the same model, effort, three votes and decision rules, but rewardkit's layout (the
instructions and question in the system message, the raw answer file in the user message, a `score` and
`reasoning` in reply). rewardkit's judge cannot express five things the old grader did:

| Old grader | Under rewardkit | How often it mattered in 1,260 stored gradings |
|---|---|---|
| A "yes" vote counts only if its quoted evidence occurs in the answer | The prompt asks for the quote; nothing checks it | Flipped 15 of 8,273 criterion verdicts |
| Text copied from the question cannot serve as evidence | Not applied | Never fired |
| The rationale and the answer's own text are cut at the word cap before judging | Not cut; `valid_answer` reports an answer over the cap | No answer was over the cap |
| A rationale that contradicts its answer loses all rationale credit and a judged core | Not applied | 5 trials |
| A second judge model steps in when the first fails | None; the trial is run again | n/a |
| The judge is shown only the `answer` object and the rationale | The judge reads the whole file, so text under any other top-level key is judged and not counted toward the cap | 1 of 1,125 parsed answers has such a key (5 words) |

Measured on 70 stored answers graded by both (one per question, premises shown and definitions only, drawn
from answers that parse; `outputs/review/harbor_native/calibration/`):

| | Premises shown | Definitions only |
|---|---|---|
| Criterion verdicts that agree | 238 of 257 (92.6%) | 231 of 257 (89.9%) |
| Stored yes, rewardkit no / stored no, rewardkit yes | 15 / 4 | 15 / 11 |
| Core score identical | 34 of 35 | 33 of 35 |
| Mean reward, stored to rewardkit | 0.854 to 0.838 | 0.494 to 0.477 |
| Passed, stored to rewardkit (trials that changed side) | 29 to 26 (5) | 6 to 6 (4) |

rewardkit's judge is a little stricter, and about one trial in eight changes its pass flag. The three core
scores that moved are all F5 or F7. Scores from a Harbor job are therefore not comparable with scores from
the in-process runner: compare models within one grader. The 70 answers were graded with the first task
layout, whose judge prompt lacked one sentence the current one has ("a quote that is merely about the same
topic does not count"); the comparison has not been repeated with the current prompt.

## What has been run

- `jobs/bench-m1-defs` (`configs/harbor/bench_m1_defs.yaml`): the 17 roster models at effort high on the 35
  definitions-only tasks, current layout. 595 trials, none errored and none without a reward, one retry,
  2 h 03 min at `-n 8`, $37.21 of solver calls and $80.32 of judging. Mean reward runs from 0.456 (Claude
  Opus 5) to 0.073 (Claude Opus 5.5); 76 trials pass and 310 have the core right. The gate stopped 88
  answers before any judge call: 27 Claude Opus 5.5 answers refused by its provider, 50 replies cut off at
  the 32,000-token output cap with nothing written (Gemini 4 Carbon 26, Gemini 4 Neon 12, three other models
  4 each), and 11 that are not the JSON the task asks for. An independent recomputation of all 595 gradings
  found no difference (`outputs/review/harbor_native/bench_m1_defs_audit.txt`; per-model table in
  `bench_m1_defs_report.md` beside it). Claude Opus 5.5 was refused on 27 questions here and on 14 in the
  earlier in-process run of the same text, so its row measures the provider's refusals, not its answers.
- `jobs/m1-defs-pilot`: the reference answers, Claude Haiku 5.5 and GPT-6 Luna on the 35 definitions-only
  tasks. 105 trials, no errors, 7.5 minutes at `-n 6`, $16.17 of judging. Reference answers: all 35 pass,
  mean reward 0.998 (one 2-point criterion on `2026.02.03.703554-f2-bwd-01` is judged unmet by all three
  votes). Haiku: mean reward 0.409, 3 passes. Luna: 0.301, 2 passes.
- That job used the first task layout (`outputs/datasets/m1_bench_defs_rk`, whose reward key
  `answer_format` is now `valid_answer`). It had no gate, so two of its trials would score lower today:
  a Haiku answer that does not parse (reward 0.2, now 0) and a Haiku F7 answer with undefined fields
  (reward 0.4, now 0). In the viewer it also looks different from later jobs: the Overview shows
  `answer_format` instead of `passed` by default (turn `passed` on under Columns), the agent is listed by
  its import path, and trials have no token totals.
- `jobs/m1-defs-rewardkit-check`: the current layout through `harbor run`, nine trials on an F2, an F5 and
  an F7 task. The reference answers score 1.0, the empty-answer agent scores 0 with no judge call, and
  Claude Haiku 5.5 is graded on all three. $1.24 of judging.
- The gate was also run offline over all 1,855 stored answers: it stops exactly the 150 the old grader
  called invalid. The paths that drop a reward for a failed judge vote and that zero a judged core have run
  in tests only (`tests/test_rewardkit.py`); no live job, `bench-m1-defs` included, has needed them.
- A regrade of stored answers, to size the grader's own effect: `scripts/rewardkit_calibrate.py` on the 520
  readable answers of the in-process run `outputs/runs/bench_m1_defs/2026-11-20_12-32-50` (`--per-task 17
  --workers 4`). It was stopped after 136 answers and $19.33 of judging; what it graded is in
  `outputs/review/harbor_native/regrade_defs/trials.jsonl`, and the same command continues from there
  (a trial already in that file is not graded again). No summary has been drawn from the partial result.
- The results page (`scripts/results_page/`, see the README) reports `jobs/bench-m1-defs` as its
  definitions-only benchmark.
- Dataset folders: use `m1_bench_defs_rewardkit` and `m1_bench35_rewardkit`. The `_rk` folders are the
  first layout, kept because the pilot was graded with them. The `_rk2` folders are an intermediate build
  that no kept job used; they can be deleted.

## Limits

- Only the no-container profile is written. A container image for these tasks needs `python3`, and
  `rewardkit` or `uv`.
- Judge spend is not in Harbor's cost columns, and a retried trial's first attempt (its folder is deleted)
  leaves no record of what it spent.
- `harbor check` does not run here (it needs a container runtime). `harbor lint <task dir>` does.
- The answer folder must be `output` under the workspace (`/app/output`), which is where the instruction
  tells the solver to write.
