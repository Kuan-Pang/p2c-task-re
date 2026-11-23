# The atlas harness: a solver that can query the p2c atlas

The benchmark's first arm is single-shot: the model reads the question and replies once. The atlas harness
is a second arm. The same model answers the same task, but it may first query the curated p2c atlas
(44,523 perturbation records from 3,445 preprints; an extended index has 50,051 from 3,845) through eight
fixed, read-only actions. It runs as a Harbor agent, is graded by the same rewardkit grader, and shows up in
`harbor view jobs` like any other trial.

Version 1 is a proof of concept: **the default profile does not prevent leakage**. A question can find the
records of its own source paper, and the run logs when it did. Leakage prevention is a profile setting
(below), not a code change.

Status: built and tested offline (scripted models, local fakes of the provider SDKs, loopback servers).
It was run live on 2026-11-22: a small check (Claude Haiku 5.5, three questions, all three arms; jobs
`atlas-live-*`) and the full def-only benchmark (17 models, 35 questions, `poc_none`, 32,000-token cap; job
`p2c-exp-simulation-harness-v1`). What it leaves unverified is listed at
the end.
The offline tests of the harness:

```bash
uv run pytest tests/test_atlas_index.py tests/test_atlas_tools.py tests/test_atlas_episode.py \
    tests/test_atlas_agent.py tests/test_llm_tools.py
```

## Quick start

```bash
# 1. Build the index once (about 13 s, 110 MB, deterministic; reads /lfs/ampere2, writes outputs/atlas/).
#    Skip this when outputs/atlas/p2c_v2_r3 exists: the build refuses a non-empty folder. A rebuild goes
#    to a new folder, and the `index` key of the profiles must then name it.
uv run python -m p2c_task_re.atlas.build --sources configs/atlas/sources/p2c_v2.yaml --out outputs/atlas/p2c_v2_r3

# 2. Check a profile (prints it resolved, with the index_id it will run on)
uv run python -m p2c_task_re.atlas.config configs/atlas/poc_none.yaml

# 3. Try an action by hand, as the solver would call it (observation on stdout, the log line on stderr)
uv run python -m p2c_task_re.atlas.tools configs/atlas/poc_none.yaml resolve_entity '{"text": "TNF-alpha"}'
#    A profile with a leakage rule needs the question: two more arguments, TASK_ID and PAPER_ID
#    (the paper id is [metadata].paper_id of the task's task.toml, the DOI suffix).

# 4. Write a job (no model call yet)
uv run python -m p2c_task_re.harbor_job configs/harbor/atlas_poc.yaml \
    --dataset outputs/datasets/m1_bench_defs_rewardkit --roster configs/models/bench.yaml \
    --models claude-haiku-5-5 \
    --agent atlas --atlas-profile configs/atlas/poc_none.yaml --job-name atlas-poc -n 6

# 5. Run it (this calls models and costs money), then read it
HARBOR_TELEMETRY=0 uv run harbor run -c configs/harbor/atlas_poc.yaml -y
uv run harbor view jobs
uv run python scripts/atlas_job_report.py jobs/atlas-poc --csv atlas_poc_trials.csv
```

Before step 5, install the grader and export the keys as in docs/harbor_native.md
(`uv tool install harbor-rewardkit`; the judge's keys and the solver provider's key).

- `--models` takes model ids of the roster, comma-separated. Without it every model of the roster runs
  (17 in `configs/models/bench.yaml`).
- One job takes one profile. Write one job file per arm, each with its own `--job-name`
  (for example `atlas-control`, `atlas-poc`, `atlas-source-paper`).
- A job is meant to stay near models x tasks x `max_usd` on solvers, but that is not a hard bound. The cap
  is checked between model calls, so a trial can pass it by the call that crosses it plus the forced final
  call, and a trial Harbor runs again (up to twice, after an `ApiError` or a failed grading) starts its
  count again. The judge is extra.

## The three arms

| Profile | What the solver has | Use |
|---|---|---|
| `configs/atlas/control_no_actions.yaml` | no action: one call, the request the single-shot agent sends | control: same code path, no atlas |
| `configs/atlas/poc_none.yaml` | all eight actions, no leakage rule | upper bound: how much the atlas helps when the answer may be in it |
| `configs/atlas/source_paper.yaml` | all eight actions, the question's own paper hidden | does the rest of the atlas help |

Only 6 of the 35 tasks of `m1_bench_defs_rewardkit` (5 of 27 papers) have their source paper in this index,
so `poc_none` and `source_paper` differ on those 6 tasks only. Each profile also exists as `*_ext.yaml`, on an
index that holds the source paper of all 35.

## The extended atlas

The questions and the p2c atlas were made from different extraction runs, which is why the atlas lacks most of
the questions' papers. `p2c_v2_ext` is the atlas plus every paper of the generator's corpus it lacked (400, among
them the 22 other papers of the 35 questions). The atlas itself is not changed: the source
files of the extension are new files that hold the atlas's rows first, byte for byte.

| | `p2c_v2` (`outputs/atlas/p2c_v2_r3`) | `p2c_v2_ext` (`outputs/atlas/p2c_v2_ext_r2`) |
|---|---|---|
| profiles | `poc_none`, `source_paper`, `control_no_actions` | the same with `_ext` |
| `index_id` | `3b37ecd4b396ea3e` | `8e9286ecfb053e0b` |
| papers / experiments / records | 3,445 / 14,994 / 44,523 | 3,845 / 17,139 / 50,051 |
| tasks with their source paper in the index | 6 of 35 | 35 of 35 |

Unless it says otherwise, a count in this document or in an existing job is about `p2c_v2`. The papers,
experiments, records and their texts of `p2c_v2` have the same ids in both indexes. Aliases do not, and neither
do search ranks: the added rows compete in every search, so results on the two indexes are not one group (the
job report prints `MIXED` when it is given jobs on both). No benchmark run has used the extended index so far.

How it is made: `scripts/atlas_extend.py` (its docstring has the commands). The generator
loads 455 papers; 39 are in the atlas, 16 have no triplets, and the other 400 are added: 2,145 experiments, 5,528
records, `source` `post_jan_2026_top300`. The atlas's own code (papers2cells) flattens and normalizes them. Normalization asks
GPT-5.5 (411 requests, $8.98, stored in `normalize_raw.jsonl`); every other step is free and repeatable.

What to know before reading results on it:

- **The added rows were normalized with the prompt of now**, the atlas's with an earlier one that was not kept.
  17,628 atlas records (1,304 papers, all of source cancer_immune) have an answer under both prompts. 71% of them
  get the same set of perturbagen keys; the prompt of now raises `other|` from 7.3% to 10.0% of the keys and
  lowers gene mutations from 2.3% to 0.7%. Of the added perturbagen rows 10% are `other|` and 0.6% gene
  mutations, of the atlas's 7% and 3%.
- **`setting`.** The prompt of now says `ex_vivo` for primary cells in culture, which the atlas calls `in_vitro`.
  An added row keeps `ex_vivo` only when its own context says "ex vivo", otherwise it becomes `in_vitro` (738
  rows). On the same 17,628 records the prompt's label is the atlas's for 85.0%, this one for 98.4%. Among the
  added rows 1.4% are `ex_vivo` now (14.8% before; the atlas 2.4%). `added/triplets_norm.csv` keeps the model's
  answers.
- **Cell lines.** The prompt of now names a line per record, the old one per starting state. In 141 added
  experiments the records differ, and these experiments show no `cell_line`. Each record is found under its own.
  The header's `context_key` stays the majority's, as everywhere in the atlas; arms that differ carry their own.
  36 added lines that occur in such experiments only are listed by `resolve_entity` under the bare key.
- **Six tasks have the atlas's rows of their paper, not the triplets they were made from**: the papers
  2024.12.16.628649, 2025.06.20.660633, 2025.10.23.684131, 2025.12.29.696903 (two tasks) and
  2026.02.28.708681 were in the atlas already and keep its rows, from another extraction run and, for all but the
  last, another archive file of the preprint. The other 29 tasks find exactly the triplets their question was
  made from (without the mechanism text, which the atlas does not store).
- **`source_paper_ext` hides one paper, not its relatives.** Companion preprints stay visible. Closest pairs found
  by title, authors and text (not a complete list):
  2026.02.17.706358 and 2021.11.02.466904 (two tasks), 2026.04.30.721530 and 2026.04.30.721618 (added),
  2025.10.23.684131 and 2025.10.28.685153, 2026.04.25.720790 and 2021.07.28.454202, 2026.05.07.723296 and
  2025.05.09.653010 (two tasks). Looser ones (same authors, same gene or compound): 2024.04.21.590479 with
  2020.10.20.347401 and 2020.10.20.347633, 2026.05.07.723296 with 2022.04.16.488495, 2026.03.30.715436 with
  2022.06.08.495273 (two tasks), 2026.05.24.721255 with 2025.01.06.630457. A `blocklist` can hide them: the row ids
  of the companions per task, and an empty list for every other task.
- One added paper (2026.04.30.722105) reports work that is in the atlas under 2025.03.18.643950 as well.
- Added experiments have no cluster: `inspect_experiment` shows `cluster_label` null for them and for no other
  experiment, so a solver can tell the two kinds apart (and by the handles: added ones have the highest numbers).
- `outputs/atlas/p2c_v2_ext` and `outputs/atlas_sources/p2c_v2_ext` are the first build, without the `setting`
  and cell-line rules. No profile names it and no run used it.

## The index

`python -m p2c_task_re.atlas.build` reads the atlas's source files (named exactly in
`configs/atlas/sources/p2c_v2.yaml`, never "latest") and writes `atlas.sqlite` plus `manifest.json`.

- **Units.** A *record* is one finding: starting cell state, perturbation, outcome. An *experiment* is one
  paper x one starting state (14,994). A *paper* is one preprint (3,445). Handles: `R<n>`, `E<n>`, `P<n>`.
- **Setup and outcome are stored apart.** Setup is the state, the perturbation, perturbagen keys and
  context. Outcome is what changed and the end state. The store reads the outcome tables through five
  named readers only (`outcomes`, `search_outcome_text`, `outcome_word_counts`, `end_links`,
  `end_state_eids`), and a test checks that no other code path touches them.
- **Names.** Each perturbagen key and each cell-line key carries the names the atlas uses for it. Gene and
  protein keys also carry HGNC's alias symbols, previous symbols, gene name, alias names and previous
  names when the sources file names an `hgnc` file (`alias.source` is `atlas` or `hgnc`).
- **Identity.** `index_id` is a hash of the source files, so two builds of the same sources with different
  code share it; the manifest's `schema_version` tells them apart, and the store refuses an index of
  another schema version. A profile can pin `index_id`; a run refuses to start on another one. A build
  that does not reach the expected counts fails.
- **Dates.** `doi_date` is the date the DOI was first registered (the first preprint version), which is what
  the dated leakage rule compares.

## Profiles

A profile is one YAML file (`configs/atlas/*.yaml`, schema in `src/p2c_task_re/atlas/config.py`). Unknown
keys and wrong types are refused. Every key has the default of `poc_none.yaml` except `name` and `index`.
A relative `index` or `blocklist_path` is taken from the folder the command runs in.

### Leakage

| Key | Values | Meaning |
|---|---|---|
| `rules` | any of `source_paper`, `dated_on_or_after_question`, `blocklist` | which records are hidden for a task |
| `blocklist_path` | JSON `{task_id: [row_id, ...]}` | rows hidden per task; the rule also hides every experiment a blocked row ends in |
| `undated` | `keep` / `drop` | dated rule: what to do with papers whose DOI carries no date |
| `outcomes` | `revealable` / `hidden` | `hidden` withholds every record's own outcome: `search_outcomes` and `reveal_outcome` are not offered and `compare_interventions` loses `with_outcomes` |
| `end_state_experiments` | `show` / `hide` | `hide` removes every experiment that some record ends in (see below) |
| `hide_paper_identity` | bool | no title or DOI in any result (the paper's year is still shown) |
| `audit` | bool | log which own-paper handles a result held |

- `source_paper` hides every record of the task's own paper, matched by DOI suffix against the task's
  `paper_id`.
- `dated_on_or_after_question` hides papers first registered on or after the question's paper.
- A rule that cannot be applied fails the trial (`AtlasHarnessError`): no paper id on the task, an
  unreadable blocklist, a blocklist with no entry for the task or with row ids the index does not have.
- Two cases hide nothing and only leave a note in the trial's `atlas.notes` (the report prints them):
  `source_paper` when no atlas paper has the task's paper id, and `dated_on_or_after_question` when the
  task's paper id carries no date.

**Known limits of the leakage rules.** These hold in version 1 and are stated here so nobody reads more
into a profile than it gives.

- `outcomes: hidden` alone is not outcome-blind. For about one record in six (7,333), the end state is
  stored word for word as the starting state of another experiment of the same paper, and a starting state
  is setup. Set `end_state_experiments: hide` to remove those experiments (3,703 experiments, about a
  quarter of the records).
- The blocklist rule follows the end-state link one step. A visible record that ends in the same state
  still shows it when revealed.
- Names are matched against the names of the whole index, hidden papers included. A name that only a
  hidden paper uses still resolves to its key when a visible record carries that key. The keys, counts and
  names returned are taken over visible records only.
- Search ranking uses word statistics of the whole index, so the order of visible hits can shift slightly
  with hidden text. Counts (`n_matching`, `n_all_words`) are over visible records only.
- Handles are dense integers, so a gap in a sequence of handles says a record exists.

### Actions

`actions.enabled` lists the actions offered (default: all eight). An empty list is the control arm.
`reveal_requires_hypothesis: true` makes outcome actions refuse until a hypothesis has been recorded (it
needs `record_hypothesis` enabled).

| Action | What it does | Cost |
|---|---|---|
| `resolve_entity` | a name (gene, compound, biologic, cell line) to the keys the atlas files it under | 1 action |
| `search_evidence` | text search over setups, with filters and paging | 1 action |
| `search_outcomes` | text search over outcomes; each hit shows part of an outcome | 1 action + 1 reveal per new hit |
| `inspect_experiment` | one starting state in full, its arms, the paper's other experiments | 1 action |
| `compare_interventions` | 2 to 8 records side by side; optionally with the start of each outcome | 1 action (+ reveals with outcomes) |
| `find_related_experiments` | other records with the same perturbagen or context, other papers first | 1 action |
| `reveal_outcome` | the full outcome of up to 5 records | 1 action + 1 reveal per new record |
| `record_hypothesis` | a note of what the solver expects or concludes; logged, never checked | free |

A call that returns an error is not charged. A search that finds nothing is. The solver is told all of this
in a system guide (`Toolbox.guide()`), which also explains keys, handles and the final-answer format; the
control arm gets no guide and no tools.

**Observations.** Every observation is a JSON object that ends in `budget: {actions_left, reveals_left}`.
A refused call is `{error: {code, message}, budget}` with code one of `unknown_handle`, `bad_argument`,
`budget_exhausted`, `reveals_exhausted`, `outcomes_hidden`, `hypothesis_required`, `action_disabled`. A
result longer than `max_result_chars` loses its last items and says how many (`dropped`).

**How `search_outcomes` picks its hits.** Every hit costs a reveal, so the search is strict about what it
returns.

1. Records whose outcome holds every word of the query come first, best match first. A hyphenated name is
   one word and is found in its other spellings (`IL-6` / `IL6`, `TNF-α` / `TNF-alpha` / `TNFA`).
2. If those are fewer than the limit, the list is filled with records that hold the one term the query is
   about. Nothing else is added, so a list can be short or empty.
3. The term is the rarest piece of the query that is written like a name (a digit, a capital after the
   first letter, a Greek letter) and stands in at most 5% of the outcomes; with no such piece, the rarest
   piece of all. Rarity is counted over the records the question may see.
4. Some pieces are never the term: direction, readout, time and function words in their listed forms
   (`increased`, `expression`, `staining`, `day`, `treatments`, `rate`, `assay`, `dose`, `dependent`),
   numbers and measures (`24h`, `2-fold`), time points (`day7`, `day-7`, `week2`), and a written-out list
   of 63 hyphenated forms that say only when, how much or beside what (`time-dependent`, `pre-treated`,
   `low-dose`, `fold-change`, `non-significant`, `positive-control`; `_HYPHENATED_FILLER` in
   `atlas/view.py`). One letter with two or more digits (`H19`, `H1299`), a number beside any other word
   (`16-cell`, `VS-6063`) and every other hyphenated term (`cell-cell`, `activation-induced`,
   `double-negative`) are ordinary pieces. A piece of one or two characters (`D3`, `M2`, `ER`) is never the
   term by itself.
5. Two words can be one term. `M2`, `G1` and the like join the word after them (`M2 polarization`). Two
   words the query writes next to each other are one expression when the outcomes write them so in at
   least 20% of the outcomes that hold the one and of those that hold the other (`DNA damage`,
   `cycle arrest`, `oxidative stress`). A record holds the expression when it writes the words next to each
   other in any form the index files as the same word (`M2-polarized`).
6. A name that opens an expression (`PARP cleavage`, `NLRP3 inflammasome`) lists the records that write
   the expression first, then the name's other records.

Known limits of this search, none of which the guide tells the solver:

- A name in lower case without a digit (`parp cleavage`) is not seen as a name and is narrowed to the
  expression. Names should be written as the papers write them.
- `rate` after a word is never the term: `growth rate` is searched as `growth`.
- The filler lists are written out, not general. A single word such as `timing`, `duration`, `onset`,
  `dose` or `vehicle` is never the term, so a search for it alone finds only records that hold every word
  of the query. A hyphenated dose, time or control expression outside the list (`daily-dose`,
  `lower-level`, `time-depending`) is searched as a term and can crowd out the phenotype beside it; written
  with a blank it is not.
- A filler form in capitals inside an ordinary query (`DAY-7`, `TIME-DEPENDENT`) is taken for a name, and
  so is an unlisted hyphenated piece with a capital inside it (`Cell-Cell`): it can win over a real name
  in the same query. In a query written all in capitals no expression is formed and `HRS-3` reads as
  hours.
- Not handled: `G2/M arrest`, `ER stress`, `S phase`, `polarised` against `polarized`, and `stemness`,
  which the index files under `stem`.
- Only the first 8 candidate expressions of a query are examined. An ordinary search takes 5 to 50 ms
  the first time a trial searches its terms and a few ms after; a
  500-character query of common words built to be slow takes 1 to 2 s.

The request for this harness listed five actions (search evidence, inspect experiment, compare
interventions, reveal an outcome, submit hypothesis). Three were added: `resolve_entity` (names to keys,
without which key filters are guesswork), `search_outcomes` (search by what happened, charged as reveals)
and `find_related_experiments` (the same perturbagen or context in other papers). "Submit hypothesis"
became `record_hypothesis`: a logged note. The final answer is the model's last reply, in the task's own
answer format, so the grader is unchanged.

### Budgets

| Key | Default | Meaning |
|---|---|---|
| `max_actions` | 20 | charged actions per trial |
| `max_reveals` | 15 | outcomes shown per trial |
| `max_turns` | 30 | model calls per trial, the final answer included |
| `max_result_chars` | 6000 | per observation (at least 2000) |
| `max_total_tokens` | 1,200,000 | input + output over the trial; a safety stop |
| `max_usd` | 5.0 | list-price cost over the trial; a safety stop |
| `deadline_sec` | 2400 | wall clock for the episode |
| `final_answer_reserve_sec` | 900 | acting stops this long before the deadline |

`max_actions` and `max_reveals` are the limits a trial is meant to run into. The token and dollar stops are
ceilings. For the most expensive models with long replies the dollar stop can still end an episode before
20 actions; the report's Stops column counts the causes (`forced_by` in the CSV). `max_usd` is a stop per
trial that is checked between calls, not the expected spend and not a hard bound. With an action enabled, a profile must leave at least 60 s between
`final_answer_reserve_sec` and `deadline_sec`.

## How a trial runs

1. Harbor builds `AtlasAgent` (`p2c_task_re.harbor_atlas_agent:AtlasAgent`, name `p2c-atlas`) with the
   resolved profile in its kwargs, so the job file records exactly what was run.
2. The agent opens the index read-only, applies the leakage rules for this task, and starts the loop
   (`atlas/episode.py`): model call, run the tool calls it made, send the observations back, repeat.
3. The episode ends when the model replies with no tool call (`answered`), or when a limit forces a last
   call with tools switched off (`forced_final`, with `forced_by` one of `max_turns`, `max_total_tokens`,
   `max_usd`, `deadline`, `cut_off`, `lost_call`), or on a refusal or a cut-off final reply.
4. The agent uploads only the final reply to `/app/output/answer.json`. The strict-JSON answer rule and the
   grader are the single-shot arm's.

**Time.** Acting turns must end `final_answer_reserve_sec` before the deadline, and one is not started
with less than 30 s of acting time left: the next call is then the forced final one (`forced_by:
deadline`), which is why a profile needs a window of at least twice that. Each model call has a
wall-clock limit. The forced final call may run until `deadline_sec + 270`; the agent gives up at
`+ 285` and raises `AtlasTimeLimit`; Harbor's own timeout is `+ 300`. A trial that runs out of time is
therefore recorded as a time limit and not graded, instead of being scored as a wrong answer. The report
counts these beside the means.

**Errors.**

- `AtlasHarnessError` (bad profile, missing index, a leakage rule that cannot be applied, a failed answer
  write or upload) and `AtlasTimeLimit` are not retried and not graded.
- A provider failure is an `ApiError`, which Harbor retries.
- A provider that answers "wait N seconds" is handled by how long N is. A wait the call can sit out inside
  its own time limit is sat out. On an acting turn, a longer wait of at most `final_answer_reserve_sec`
  ends the acting time: the turn is dropped (`turned_away_turns`) and the trial goes to its final answer.
  Anything else is an `ApiError`: a wait longer than the reserve (a quota, not a passing rate limit), or
  a wait that the final call or the control's one call cannot sit out.
- With the shipped budgets the provider's first answer to a first turn that starts on time never drops
  it: the turn has 1500 s, more than the 900 s reserve, so a wait is either sat out or an `ApiError`. A
  first turn can still be dropped after it has used more than 600 s of that time, when the trial starts
  late, or under a profile whose acting window is not longer than its reserve. Such a trial answers with
  no action and shows `actions` 0 and `turned_away_turns` 1 in the CSV.
- A fault inside an action is answered `bad_argument` and the trial goes on: a broken index would show as
  that error on every call. `errors` is a mapping of error code to count in the `atlas` block of
  `result.json`; the report and the CSV do not show it, so look there or in `atlas_actions.jsonl`.

**Per trial, under `<trial>/agent/`:**

| File | Content |
|---|---|
| `trajectory.json` | ATIF v1.8: every model step, tool call and observation (`harbor view` renders it) |
| `atlas_actions.jsonl` | one line per action: arguments, charge, handles returned, own-paper audit |
| `calls.jsonl` | the model-call ledger: tokens, cost, latency per call |
| `answer.json` | the final reply as uploaded |

`result.json` carries an `atlas` block under `agent_result.metadata`: profile, `index` (the index folder's
name, never its path), `index_id`, `schema_version`, task and paper id, `own_papers` (0: the paper is not in the index), the leakage rules with what they hid and their
`notes`, stop and `forced_by`, `turns` (model calls), `calls` (tool calls the Toolbox answered, refused ones and
`record_hypothesis` included), `calls_not_run` (tool calls it never saw: unreadable arguments, a cut-off
reply, the forced last reply), actions, reveals, hypotheses, errors, `timed_out_turns` (acting turns
that ran out of time; they were billed, and that bill is in no total), `turned_away_turns` (acting turns
dropped because the provider said to wait; billed nothing), `lost_call_turns` (replies that announced a
tool call and held none; dropped and asked for again, at most three times), `first_call_wait_s`, the prompt-cache counts,
and five audit counters (`own_paper_records`, `own_paper_outcomes`,
`own_paper_experiments`, `own_paper_end_states`, `own_paper_end_states_named`).

## Reading a job

`scripts/atlas_job_report.py jobs/<job> [jobs/<job> ...]` prints one row per agent, profile, model and
effort: trials, trials without a reward, time limits, the mean of each reward key, turns, actions and
reveals used, how the episodes stopped, how many trials touched their own paper (records or experiments,
outcomes, end states), how many questions are not in the atlas, the share of input read from the prompt
cache, and solver and judge cost. `--csv` writes one row per trial, with the token counts. Give several job
folders to put arms side by side.

- Under the table the report names the index the trials ran on (folder name, `index_id`, schema version).
  When the trials of one job ran on different builds, it prints `MIXED atlas indexes` instead; when the
  jobs given together did, each job keeps its own line and a last line `Across these jobs: MIXED atlas
  indexes ...` is added. Those trials are not comparable as one group. Two builds of the same sources share an
  `index_id`, so the schema version and folder name are what tell them apart.
- A line `Acting turns dropped: ...` appears when any acting turn was dropped, with the two kinds apart:
  turns that ran out of time and turns the provider told to wait. Only the first kind was billed, and that
  bill is missing from the solver spend.
- **Own paper** counts trials where a result held a record or experiment of the question's own paper. Under
  `poc_none` this is the leakage measure; under `source_paper` it must be 0.
- **Own end states** counts the trials (`n of m`) in which an own-paper end-state experiment was shown in
  full; **Named end states** counts the trials in which a card or list named one. The CSV has the number
  of experiments per trial.
- The Profile column shows the profile's `name` key: `poc-none`, `source-paper` and `control-no-actions`
  for the three files on `p2c_v2`, the same with `-ext` for the three on `p2c_v2_ext`.
- The totals line lists the exceptions recorded (`ApiError`, `AtlasTimeLimit`, ...). A line about trials
  that began their loop 10 s or more after they started appears when `first_call_wait_s` is that long:
  those trials waited for a worker thread, and the wait came out of their deadline, so lower `-n`.
- **Stops** shows `cut_off` on turn 1 apart from later turns. A model that spends its whole output cap
  thinking ends the episode with an empty answer, as in the single-shot arm.
- Compare arms on the same tasks: control against single-shot checks the harness itself, `poc_none` against
  control is the effect of the atlas, and `poc_none` against `source_paper` on the 6 in-atlas tasks (all 35
  with the `_ext` profiles) is the effect of the own paper.

## Running it safely

- Every running trial holds one thread of the agent's own pool (288 threads; nearly all of that time is
  spent waiting for a provider). `harbor_job` refuses an atlas job with `-n` above 256, which leaves 32 for
  model calls that outlive their trial. Passing `-n` to `harbor run` beside `-c` bypasses that check. Memory and CPU
  run out first: each grader is a process of about 230 MB that takes 4 CPU seconds to start. Set
  `max_graders` under `environment: kwargs:` (12 in configs/harbor/p2c_exp_simulation_harness_v1.yaml, with
  64 trials at once on 4 CPUs and 16 GB) so that only so many graders run at a time.
- `P2C_REQUESTS_PER_MINUTE="model=15"` in the environment spaces out one OpenRouter or Gemini model's
  requests, for an account limit that a burst would keep hitting. Off by default.
- Trials that ended in an error are run again with `harbor job resume -p jobs/<job> -f ApiError`, at the
  job's own settings. Changing the stored concurrency first does not work: `lock.json` holds it too.
- `--max-tokens N` gives every model of a job that output cap, for a run that is to be compared with one
  made under another cap. It is written into the job and so into every trial's `result.json`.
- `LocalEnvironment` admits the atlas agent because its tool calls only select fixed read-only queries:
  nothing the model writes is executed. Installed agents (claude-code, codex) stay refused.
- The agent reads the index from the host. Nothing of the atlas is copied into the task folder.

## Not verified yet

The live runs covered tool calls and the action schemas on all four providers, prompt caching on Anthropic,
grading, and the source-paper rule. Still open:

- Replies longer than 32,000 tokens. At the speeds of the runs so far, 128,000 tokens take longer than the
  1500 s acting window for the slower models, and longer than the 1800 s task timeout of a single-shot trial.
- That Harbor applies the no-retry, no-grade policy to `AtlasTimeLimit` and `AtlasHarnessError` in a real job
  (neither has occurred), and how `harbor view` renders tool steps.
- `compare_interventions` and `find_related_experiments`, which models hardly use (2 and 25 calls of about
  6,700 in the full run).
- The leakage settings other than hiding the source paper.

With the tools on, models more often write a sentence before the JSON or an extra brace after it, which grades
as an invalid answer: 56 of 595 trials in the full run, 11 in the single-shot run. Read `valid_answer` beside
the means.
