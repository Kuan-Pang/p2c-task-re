# p2c-task-re

Turns papers2cells perturbation triplets and their source papers into Harbor benchmark tasks. Each
task gives the solver a set of revealed findings and asks for a withheld result, and comes with a hidden
gold answer, a rubric and a standalone grader (deterministic checks plus an LLM judge). v1 tasks are
single-turn with no tools. [PLAN.md](PLAN.md) has the design and milestones, and
[docs/task_format.md](docs/task_format.md) is the binding contract for a task folder and its grading.
M0 built the harness: data readers, the LLM client and spend ledger, the grader, the packager, the
in-process runner, a container-free Harbor environment and agent, and three hand-built tasks. M1 adds the
synthesis pipeline ([docs/pipeline.md](docs/pipeline.md) is its contract): seed selection, fact sheets, the
candidate loop through the gates, packaging and the hand-review bundle.

## Setup

```bash
uv sync --extra harbor      # Python 3.12; the harbor extra is needed only for Harbor runs
source ~/.api_keys          # ANTHROPIC_API_KEY, OPENAI_API_KEY: needed only for real model or judge calls
```

Run every command from the repo root.

## Commands

**Pipeline: the M1 pilot.** Five pinned train papers (configs/experiment/pilot.yaml) → about ten questions
for hand review. The stages run in order: `facts` (S1: each pilot paper's material and its fact sheet),
`select` (S0 seeds, dropped where the fact sheet does not support them, and the abstract-leak gate), `candidates` (each kept seed through S2 and the gates S3 → leak →
V1 → V3 → S6 → S5 → V4 → V5 → V2 → D, revising on failure), `package` (the final selection into `dataset/`)
and `review`.

```bash
source ~/.api_keys
uv run p2c-pipeline +experiment=pilot --cfg job                     # print the config, run nothing
uv run p2c-pipeline +experiment=pilot                               # → outputs/runs/pilot/<timestamp>/
uv run p2c-pipeline +experiment=pilot run_name=smoke 'pilot.papers=[2026.05.28.728506]' \
    pilot.candidates_per_paper=3 pilot.max_tasks=3 pilot.min_backward=0 pilot.min_forward=0 \
    budget_usd=8 concurrency=3                                         # a one-paper smoke run
uv run p2c-pipeline +experiment=pilot hydra.run.dir=outputs/runs/pilot/<timestamp>   # resume
uv run p2c-pipeline +experiment=pilot hydra.run.dir=... run_stages=[package,review]  # re-select, re-review
```

What a pilot run folder holds:

```
pipeline.log  config.json  calls.jsonl     the log (one line per gate result), the config, the ledger
papers/<paper_id>/                         paper.txt, paper.json, extraction.json, facts.json
seeds.jsonl                                every seed with its status (kept / dropped) and the reason
candidates/<task_id>/status.json           accepted or dropped: version, gate, reason, cost_usd, revisions
candidates/<task_id>/v<N>/                 recipe.json, the task folder, gates.json, attack.json, answers/,
                                           probes/ and the panel trials of V2 and D
dataset/                                   the final selection as Harbor task folders, and dataset.toml
review/                                    index.md, one <task_id>.md per question, verdicts.csv
```

**Review**: open `review/index.md`, read each question's page (the instruction as the solver sees it, the
gold and its derivation with each step's licensing quote, the rubric, every gate's verdict, one closed-book
answer per panel model), and fill in `review/verdicts.csv` (`accept`, `fix` or `reject`, plus a note).
Writing the bundle again keeps the verdicts already there; a question that has left the selection keeps
its row, after the others, with its note marked "(no longer selected)", and its page is removed.

**Revisions.** A version that fails a gate with feedback is revised, up to `stages.candidate.max_revisions`
(3) times. The revision starts from the version that got furthest through the gates (the latest on a tie),
and the architect is told every failed version oldest first: that version's failing feedback in full, and
one line per other version, marked "already fixed" only when the base got past that version's gate, so it
does not reintroduce an old problem. The architect may withdraw a seed it cannot make sound (dropped
at S2, "architect withdrew: …"), and S5 may judge a question unworkable (dropped at S5).

**Resume** by passing the run folder as `hydra.run.dir`, with the run's own overrides: a paper's
facts.json, seeds.jsonl, a candidate's status.json, a version's recipe.json and each gate result already in
its gates.json are not redone (these files are replaced atomically, so a kill never leaves one cut
short), and the ledger reloads calls.jsonl, so `budget_usd` covers every attempt (raise it to finish a run
that stopped at its cap). Only `run_name`, `run_stages`, `budget_usd` and `concurrency` may differ from
config.json. An API error (after the client's own retries) ends only its candidate, without a status.json —
also when it leaves V2's panel short of valid trials or stops a judge — and the stage's last log line
counts them: resume to retry them. `stages.candidate.max_usd` caps each
candidate's spend; candidates run `concurrency` at a time, and each V2 or D panel runs up to `concurrency`
trials of its own.

**Pipeline: evaluate a dataset in-process.** Hydra composes `configs/`. The config is validated before
anything runs, so a misspelled key in a YAML file fails with one line per bad key.

```bash
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks eval.agents=[nop]           # free, offline
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks eval.agents=[oracle,nop]    # judge calls
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks eval.agents=[panel] eval.k=3
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks --cfg job     # print the config, run nothing
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks 'models.roles.judge=${models.gpt}'
uv run p2c-pipeline +experiment=eval eval.dataset=examples/tasks hydra.run.dir=outputs/runs/eval/<timestamp>
```

A run writes outputs/runs/eval/<timestamp>/: `config.json`, `calls.jsonl` (the ledger: every solver and
judge call, with its cost), `pipeline.log`, `eval/summary.json` and
`eval/<task_id>/<agent>/<NN>/{answer,reward,grading}.json`. Passing an existing folder as `hydra.run.dir`
resumes it: a finished stage or trial is not run again. `nop` is free; `oracle` calls the judge; a model
agent (any role in `models.roles`; `panel` means each of its models) calls the solver and the judge.
`budget_usd=…` caps the run's spend, and `stages.grading.judge_samples=1` cuts the judge calls to a third.
`+experiment=full` stops at once: its `audit` stage (S9) arrives in M2.

**Grade one answer** with the same `grade.py` every task ships in its `tests/`:

```bash
uv run p2c-grade --check --tests-dir examples/tasks/2026.04.25.720790-f4-bwd-01/tests   # rubric + gold, no judge
uv run p2c-grade --tests-dir examples/tasks/2026.04.25.720790-f4-bwd-01/tests \
    --answer tests/fixtures/ablations/2026.04.25.720790-f4-bwd-01/gold_paraphrase.json --out-dir outputs/graded
```

The second writes `reward.json` and `grading.json` to `outputs/graded/`. The judge settings come from
`JUDGE_MODEL`, `JUDGE_REGRADE_MODEL`, `JUDGE_SAMPLES`, `JUDGE_EFFORT`, `JUDGE_RETRIES` and
`JUDGE_CONCURRENCY` (docs/task_format.md §7).

**Sync the example tasks** after editing an `instruction.md`, `question.md`, `rubric.json` or `gold.json`,
or the grader, the judge prompt or a template. It rewrites every generated file (`task.toml`,
`environment/README.md`, `solution/solve.sh`, `tests/test.sh`, `tests/grade.py`, `tests/judge_prompt.md`);
a second run changes nothing, and tests/test_package.py fails until the examples are in sync.

```bash
uv run python -m p2c_task_re.stages.package --sync examples/tasks --split train --provenance handbuilt
```

**Harbor, `local` profile: no container.** Each trial runs on the host, in a folder of its own, with no
isolation. That is acceptable only because a v1 task never executes model-written code.

```bash
uv run harbor run -p examples/tasks -e p2c_task_re.harbor_env:LocalEnvironment -a nop -y -o outputs/jobs
uv run harbor run -p examples/tasks -e p2c_task_re.harbor_env:LocalEnvironment -a oracle -y -o outputs/jobs
uv run harbor run -p examples/tasks -e p2c_task_re.harbor_env:LocalEnvironment \
    -a p2c_task_re.harbor_agent:SingleShotAgent -m claude-sonnet-5-5 -k 1 -y -o outputs/jobs
uv run harbor job regrade outputs/jobs/<job> -p examples/tasks -e p2c_task_re.harbor_env:LocalEnvironment \
    -o outputs/jobs
```

- Both `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` must be set for every agent, `nop` included, because
  task.toml declares them for the verifier; for `nop` any placeholder value will do.
- `-y` accepts Harbor's prompt that the verifier reads host variables; without it the run stops there.
- `--ve JUDGE_SAMPLES=1` (or any other `JUDGE_*` variable) changes the judge for a run or a regrade.
- Each trial's `verifier/grading.json` holds the grader's full record, its own judge spend included
  (`judge_usage`); the agent's tokens and cost are in the trial's `result.json`.
- `LocalEnvironment` runs only `oracle`, `nop`, `SingleShotAgent` and `AtlasAgent`, the agents that execute
  nothing a model wrote, and refuses a jobs folder (`-o`) whose path holds a space.
- `scripts/harbor.sbatch` runs one shard of this on Slurm; submit it from the repo root (its jobs go to
  `outputs/jobs`). The `singularity` and `cloud` profiles (PLAN §9, docs/task_format.md §8) are packager
  options (`--environment`, `--image`), kept for later.

**Harbor-native runs: `harbor run`, rewardkit grading, `harbor view jobs`.** A dataset can be repackaged so
that Harbor's rewardkit grades it, run for a whole model roster as one Harbor job, and browsed in Harbor's
viewer. docs/harbor_native.md has what to check before a full run, the task layout, the reward keys and how
this grader differs from `grade.py`. The commands above (`-o outputs/jobs`, the `JUDGE_*` variables) belong
to the `grade.py` path only: rewardkit tasks read `REWARDKIT_*` variables, and their jobs go to `jobs/`.

```bash
uv tool install harbor-rewardkit
set -a; source ~/.api_keys; set +a
export HARBOR_TELEMETRY=0
# a new dataset only (it refuses an existing folder); m1_bench_defs_rewardkit and m1_bench35_rewardkit exist
uv run python -m p2c_task_re.stages.rewardkit outputs/datasets/<source> outputs/datasets/<source>_rewardkit
uv run python -m p2c_task_re.harbor_job configs/harbor/two_models.yaml \
    --dataset outputs/datasets/m1_bench_defs_rewardkit --roster configs/models/bench.yaml \
    --models claude-haiku-5-5,gpt-6-luna --also oracle --job-name two-models -n 6
uv run harbor run -c configs/harbor/two_models.yaml -y
uv run harbor view jobs
uv run python scripts/harbor_job_report.py jobs/two-models
```

**The atlas harness: a solver that can query the p2c atlas.** A second arm beside single-shot: the same
model on the same tasks, with eight read-only actions over an index of the curated atlas (search setups,
inspect an experiment, compare interventions, reveal an outcome, record a hypothesis and three more). One
YAML profile sets the index, the leakage rules, the actions and the budgets. The default profile does not
prevent leakage (version 1 is a proof of concept) and logs when a question reached its own paper.
docs/atlas_harness.md has the profiles, the actions, the time and budget design and what is still
unverified. Only `harbor run` below calls models and costs money.

```bash
# once; skip when outputs/atlas/p2c_v2_r3 exists: a non-empty folder is refused (a rebuild goes to a new one)
uv run python -m p2c_task_re.atlas.build --sources configs/atlas/sources/p2c_v2.yaml --out outputs/atlas/p2c_v2_r3
uv run python -m p2c_task_re.atlas.config configs/atlas/poc_none.yaml             # validate a profile
uv run python -m p2c_task_re.atlas.tools configs/atlas/poc_none.yaml resolve_entity '{"text": "TNF-alpha"}'
uv run python -m p2c_task_re.harbor_job configs/harbor/atlas_poc.yaml \
    --dataset outputs/datasets/m1_bench_defs_rewardkit --roster configs/models/bench.yaml --models claude-haiku-5-5 \
    --agent atlas --atlas-profile configs/atlas/poc_none.yaml --job-name atlas-poc -n 6
uv run harbor run -c configs/harbor/atlas_poc.yaml -y
uv run python scripts/atlas_job_report.py jobs/atlas-poc
```

The `p2c_v2` atlas holds the source paper of 6 of the 35 questions. The extended atlas `p2c_v2_ext` (index
`outputs/atlas/p2c_v2_ext_r2`, profiles `configs/atlas/*_ext.yaml`, made by `scripts/atlas_extend.py`) adds
400 papers of the question generator and holds all 35; docs/atlas_harness.md, "The extended atlas", says what differs in the added rows.

**The results page.** `scripts/results_page/` builds one self-contained HTML page from finished runs: the
first benchmark (premises shown, graded in process), the definitions-only benchmark (the Harbor job
`jobs/bench-m1-defs`, graded by rewardkit), the same questions with the atlas to query (the Harbor job
`jobs/p2c-exp-simulation-harness-v1`) and the reasoning-effort sweep. Each `build_*_data.py` reads run
outputs under `outputs/` and `jobs/` and writes one JSON file; `build_page.py` fills `template.html` from
them and asserts every number its prose quotes, so a stale figure stops the build.

```bash
P=scripts/results_page; OUT=outputs/review/results_page; mkdir -p $OUT
uv run python $P/build_data.py $OUT/data.json                               # first benchmark, 17 models
uv run python $P/build_examples.py $OUT/examples.json                       # four example questions
uv run python $P/build_harbor_data.py $OUT/data.json $OUT/examples.json $OUT/harbor.json
uv run python $P/build_harness_data.py $OUT/data.json $OUT/harbor.json $OUT/harness.json
uv run python $P/build_effort_data.py $OUT/data.json $OUT/effort.json
uv run python $P/build_page.py $OUT                                         # writes $OUT/m1-benchmark-results.html
```

## Layout

```
configs/              Hydra values: pipeline.yaml, data/, models/ (the role roster), families/, stages/, experiment/
src/p2c_task_re/      cli.py → config.py (schema) → run.py (stage order, candidate loop); context.py (model
                      calls by role), records.py (run-folder records); llm.py, ledger.py; evaluate.py (runner)
  grading/            grade.py + judge_prompt.md, standalone, copied into every task's tests/
  stages/             select (S0), facts (S1), architect (S2), build (S3 + leak), critic (S5), adversary (S6),
                      package (S10), rewardkit (a dataset regraded by Harbor's rewardkit), review;
                      prompts/*.md and templates/
  gates/              provenance (V1), derivability (V3), uniqueness (V4), separation (V5), wellposed (V2),
                      difficulty (D); prompts/*.md
  data/               extraction-JSON, .meca and JATS readers
  harbor_env.py       LocalEnvironment;  harbor_agent.py  SingleShotAgent;  harbor_job.py  job configs
  atlas/              the atlas harness: build (index), store (read-only reader), config (profiles), view
                      (leakage rules), tools (the eight actions), episode (the tool loop)
  harbor_atlas_agent.py  AtlasAgent, the Harbor agent that runs the loop (docs/atlas_harness.md)
  exp_oracle/         the experiment-oracle harness, a separate arm: OracleAgent, its tools (docs/exp_oracle.md)
examples/tasks/       three hand-built tasks (F2 forward, F4 backward, F5); see its README
tests/                offline tests and fixtures; tests/live/ calls real APIs or reads /lfs
docs/                 task_format.md (task + grading contract), pipeline.md (M1 stage contract),
                      harbor_native.md (harbor run, rewardkit, harbor view), atlas_harness.md (the
                      tool-using arm), M0 notes
containers/           p2c-base.def, the Apptainer recipe for the singularity profile
scripts/              harbor.sbatch (one Harbor shard), probe_refusals.py (the M0 refusal probe),
                      harbor_job_report.py (a Harbor job's means and judge spend), atlas_job_report.py (an
                      atlas job's stops, actions, cost and own-paper counts), rewardkit_calibrate.py
                      (stored answers graded again by a rewardkit dataset), bench_report.py (per-trial
                      tables of an in-process benchmark run), keep_definitions.py and hide_premises.py
                      (variants of a dataset with a cut-down Background), premise_ablation.py and
                      variant_summary.py (runs of such variants side by side), atlas_round_robin.py (papers
                      for generation, drawn by round robin over the atlas's perturbation classes; with
                      configs/data/p2c_atlas.yaml and configs/models/m1_generation.yaml) and collect_rr.py
                      (those runs' questions gathered into one dataset)
  results_page/       the benchmark results page: build_*.py and template.html (see below)
llm_servers/          local vLLM servers on Slurm (a uv project of its own; see its README)
rl_tinker/            RL training on the Tinker API, graded by the tasks' own test.sh (a uv project; see its README)
outputs/              run folders (gitignored)
```

## Tests

```bash
uv run pytest -q                                   # offline: no API key, no /lfs, no network
uv run ruff check src tests scripts

(cd llm_servers && uv run --no-sync pytest -q)     # the servers' own offline tests, after its setup

source ~/.api_keys && uv run pytest -m live tests/live/test_llm_live.py -q -s        # both providers, < $0.05
source ~/.api_keys && uv run pytest -m live tests/live/test_judge_live.py -q -s      # the real judges on F2
source ~/.api_keys && uv run pytest -m live tests/live/test_evaluate_live.py -q -s   # in-process, <= $2
source ~/.api_keys && uv run pytest -m live tests/live/test_harbor_live.py -q -s     # harbor CLI, <= $1
uv run pytest -m live tests/live/test_corpus_live.py -q                              # reads /lfs, no API
source ~/.api_keys && uv run pytest -m live tests/live/test_select_facts_live.py -q -s  # S0 + S1, ~$0.30
source ~/.api_keys && uv run pytest -m live tests/live/test_architect_live.py -q -s     # S2 + S3 + leak, < $1
source ~/.api_keys && uv run pytest -m live tests/live/test_gates_a_live.py -q -s       # V1 V3 S6 S5 V4, < $1
source ~/.api_keys && uv run pytest -m live tests/live/test_gates_b_live.py -q -s       # V5 V2 D + review, <= $4
```

Live tests are marked `@pytest.mark.live` and are deselected by default. Each one calls a real API (which
costs money) or reads the /lfs corpus, so run them one file at a time. The two with a budget stop before
they would pass it.
