# The experiment oracle: a solver that can run experiments before it answers

The experiment oracle is a third arm beside single-shot and the atlas harness. The model gets the same
question. Before it answers, it may propose experiments: a perturbation, a cell and what to measure. The
oracle answers with the closest experiments that were really done in other preprints, and what their papers
reported. It runs as its own Harbor agent (`p2c-exp-oracle`). It has its own package, profiles and report,
and it is graded by the same rewardkit grader.

It is a separate harness. The atlas harness (`atlas/`, `harbor_atlas_agent.py`, `configs/atlas/`,
`scripts/atlas_job_report.py`) is unchanged. The oracle imports from it read-only: the index reader, the
leakage rules (`atlas.view.View`), the argument checks and the trajectory writer. The design and its reasons
are in docs/experiment_oracle_plan.md. This file says how to use what was built.

Status: built and tested offline only. No live run has been done (see "Not verified yet").

```bash
uv run pytest tests/test_exp_oracle_*.py -q     # offline; the golden tests also read the real indexes
```

## Quick start

```bash
# Validate a profile and print it resolved (absolute paths, index_id from the manifest).
uv run python -m p2c_task_re.exp_oracle.config configs/exp_oracle/m1_eval_ext.yaml

# Try one tool call as a given task would see it: PROFILE TOOL 'JSON' [TASK_ID [PAPER_ID]].
# It prints the observation on stdout and the log line on stderr.
uv run python -m p2c_task_re.exp_oracle.tools configs/exp_oracle/m1_eval_ext.yaml query_experiment \
    '{"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"]}' 2025.08.30.673282-f2-bwd-02 2025.08.30.673282

# Write a job config. This calls nothing. Only `harbor run` calls models and costs money.
uv run python -m p2c_task_re.harbor_job configs/harbor/oracle_m1.yaml \
    --dataset outputs/datasets/m1_bench_defs_oracle --roster configs/models/bench.yaml --models claude-haiku-5-5 \
    --agent exp-oracle --oracle-profile configs/exp_oracle/m1_eval_ext.yaml --job-name oracle-m1 -n 6
HARBOR_TELEMETRY=0 uv run harbor run -c configs/harbor/oracle_m1.yaml -y
uv run python scripts/exp_oracle_job_report.py jobs/oracle-m1 [--csv trials.csv]
HARBOR_TELEMETRY=0 uv run harbor view jobs
```

`--agent exp-oracle` and `--oracle-profile` go together. A job holds either an atlas profile or an oracle
profile, never both. Every model entry gets `import_path: p2c_task_re.exp_oracle.agent:OracleAgent`, the
resolved profile in its kwargs, and a Harbor timeout of `deadline_sec + 300`. `OracleHarnessError` and
`OracleTimeLimit` are neither retried nor graded. `-n` above the agent's episode pool (288) less the spare
threads is refused. `harbor_env.SAFE_AGENTS` lists the agent, so LocalEnvironment runs it: it executes
nothing a model wrote.

## Profiles (`configs/exp_oracle/`)

A profile is YAML read by `exp_oracle/config.py` (`OracleProfile`). Unknown keys are refused. `leakage` is
the atlas harness's block, applied the same way.

| File | Index | Leakage | Use |
|---|---|---|---|
| `m1_eval_ext.yaml` | `p2c_v2_ext_r2` | `source_paper` + `blocklist` (`outputs/exp_oracle/m1_companions_ext.json`) | M1 evaluation |
| `m1_eval_r3.yaml` | `p2c_v2_r3` | the same, with `m1_companions_r3.json` | M1 on the base index |
| `native_train.yaml` | `p2c_v2_r3` | `source_paper` + `dated_on_or_after_question` with `split_before: "2025-07-01"`, undated dropped, + `blocklist` (`native_companions_r3.json`) | atlas-native training |
| `native_eval.yaml` | `p2c_v2_r3` | `source_paper` + `blocklist` (`native_companions_r3.json`) | atlas-native evaluation |

`split_before` is the oracle profile's one key beside the atlas `leakage` block. It gives the
`dated_on_or_after_question` rule a fixed date in place of the question's, so the View
(`exp_oracle/split.py`, `SplitView`) hides every paper dated on or after it. It must be written YYYY-MM-DD
and needs that rule in `leakage.rules`.

`configs/atlas/v1_hidden_ext.yaml` is a new atlas-harness profile with the same leakage as
`m1_eval_ext`. It is the v1-tools baseline to compare against.

The defaults: `k: 2` matches per query (one per paper); 6 oracle calls (`max_calls`) and 10 replies
(`max_turns`); 6,000 characters per observation. The token stop is 600,000, the dollar stop $5, and the
deadline 5,400 s, with the last 600 s kept for the final answer. Two invalid answers are refused before the
next one is taken as it is, and there is one nudge. `audit_fault: true` makes any own-paper row in an
observation an `OracleHarnessError`, and so any record or experiment the View hides or the audit's own
read of the blocklist holds back. `carrier_keys`
(anti-CD3/CD28, IL2, DMSO) are keys that, as extra keys on a record, do not demote a "same" perturbation
match. Named in a proposal beside another perturbation they are background too (a note says so); named
alone, they are matched on. IL2 is a carrier only in T-cell culture or beside anti-CD3/anti-CD28.

## The tools

The system message is the guide (`OracleToolbox.guide()`): the plan's §3 text, with the visible experiment
and paper counts, `k` and the budgets filled in. The first user turn is the instruction, verbatim.

| Tool | Cost | What it does |
|---|---|---|
| `query_experiment` | 1 call | Takes `agents`, `knockdown`, `overexpress`, `mutate`, `background`, `cell`, `species`, `setting`, `readouts`, plus `conditions` and `expect`, which are logged but never matched. It resolves the proposal (`asked`, `unresolved`, `notes`), then builds a pool of visible records and grades each one on perturbation, cell and readouts. It labels each `close`, `related` or `distant` and returns the top `k`, one per paper, with `setup`, `outcome`, `match.differs` and `n_arms`. `pool` gives record, paper and readout-reported counts; `relaxed` says what had to give. With no perturbation it searches by readout (`mode: readouts`). A proposal left with neither (blank names only, or every agent also given as `background`) is a free `bad_argument`. `conditions` and `expect` may be empty. |
| `open_experiment` | 1 call | All arms (at most 12, the matched arm first) of an E handle shown earlier in this episode, each with its outcome. Any other handle gets `unknown_handle`. No sibling experiments are listed. |
| `submit_answer` | free | `{"answer": <the task's answer object>, "rationale": string}`. The answer is checked against the task's `answer_schema`. A bad one gets `invalid_answer` with the reason and does not end the episode. A valid one ends it. |

The tools forgive near-miss names, such as `cell_line` for `cell`, `compounds` for `agents`, `knockout` for
`knockdown` and `final_answer` for `submit_answer`. A renaming is echoed in `notes`. Errors are free. Every
observation ends with `budget: {calls_left, replies_left}`. No observation shows a paper title, DOI, P
handle, end-state link or sibling list.

The answer is taken in this order:

1. `submit_answer`.
2. A reply with no tool call whose last JSON object `{"answer": ...}` validates. Otherwise there is one
   nudge, if a reply is left.
3. A forced final turn: tools off, `response_format` json_schema of the envelope. If that fails, the
   envelope is extracted from the text. If that fails too, the turn is retried once without a schema (at
   effort `none` on vLLM). If that also fails, the raw text is used, and it grades as invalid.

`answer_source` in the metadata says which of these produced the answer.

## Files per trial (`<trial>/agent/`)

| File | Contents |
|---|---|
| `answer.json` | The envelope `{"answer", "rationale"}` as JSON (or the raw last reply). It is also uploaded to `/app/output/answer.json`. |
| `trajectory.json` | ATIF, rewritten after every turn. Step 1 is the guide, step 2 the instruction, then one agent step per model call. `final_metrics.extra.oracle` is the metadata block. |
| `oracle_actions.jsonl` | One line per tool call: turn, call id, seq, tool, arguments, error, the R/E handles returned (with row ids), charged, `asked`, `pool`, `relaxed`, labels, chars, ms and the `own_paper_*` counts, `hidden_handles` when the View hides any handle the observation held, and `blocklist_rows` when the audit's own set (blocklist rows and own paper) holds any. |
| `calls.jsonl` | One line per model call (the spend ledger). |

The agent context's `metadata.oracle` holds the profile, index and index_id, task and paper id, the
leakage rules and hidden counts, and stop / forced_by / answer_source. It also holds the turns, calls,
charged, queries, opens, label histogram, relaxed count, invalid answers, nudges and errors, the calls not
run, the `own_paper_*` counters and `blocklist_rows`. `scripts/exp_oracle_job_report.py` reads it. It prints one row per
model and effort: trials, mean reward, the GRPO spread numbers (within-task SD, flat groups), stops, answer
sources, calls, labels, relaxed rate, invalid answers, own-paper rows (must be 0), the audit's blocklist
handles (`Blocklist`, must be 0) and cost.

## Datasets

```bash
# The M1 variant: a copy of m1_bench_defs_rewardkit whose task.toml [metadata] also carries answer_schema
# (JSON text, from families.answer_fields_schema of the rubric) and answer_word_cap. Built at copy time.
uv run python -m p2c_task_re.exp_oracle.dataset outputs/datasets/m1_bench_defs_rewardkit outputs/datasets/m1_bench_defs_oracle

# Companion blocklists: the hand list in docs/atlas_harness.md mapped to row ids, one file per index.
uv run python -m p2c_task_re.exp_oracle.companions --index outputs/atlas/p2c_v2_ext_r2 \
    --dataset outputs/datasets/m1_bench_defs_oracle --out outputs/exp_oracle/m1_companions_ext.json [--candidates -]
# The same hand list for the atlas-native tasks, keyed by native task id.
uv run python -m p2c_task_re.exp_oracle.companions --index outputs/atlas/p2c_v2_r3 \
    --dataset outputs/datasets/atlas_native_v1 --out outputs/exp_oracle/native_companions_r3.json

# Atlas-native tasks (T-A: which arm gave this masked outcome; T-B: which outcome this setup gave).
uv run python -m p2c_task_re.exp_oracle.native_tasks --index outputs/atlas/p2c_v2_r3 --out outputs/datasets/atlas_native_v1
```

Every command refuses a target that is not empty. A rebuild goes to a new folder.

- `outputs/datasets/m1_bench_defs_oracle`: 35 tasks. All other files are byte-identical to the source.
- `outputs/exp_oracle/m1_companions_ext.json`: 11 of the 35 tasks have companions (10 papers, 154 rows).
  `m1_companions_r3.json` covers 10 tasks (143 rows); one companion paper is not in r3. The `--candidates`
  rare-key detector only prints candidates for review. It found 2, both already on the hand list.
- `outputs/exp_oracle/native_companions_r3.json`: the same hand list for the 4,637 native tasks. 4 tasks
  have companions (3 of the 8 companion papers the native task papers relate to are in r3, 67 rows): the
  two T-A tasks of 2025.10.28.685153 (companion 2025.10.23.684131) and the T-B tasks of 2020.10.20.347401
  and 2020.10.20.347633 (each the other's companion). The detector's 62 candidates for the native task
  papers are not reviewed and not in the blocklist.
  This blocklist is keyed by the task ids of atlas_native_v1. A native dataset rebuilt into a new folder
  needs its blocklist made again with the command above (`--dataset` set to the new folder, a new
  `--out`), and the profiles pointed at it: a task without an entry fails to open with an
  `OracleHarnessError` that names the profile, the task id and the blocklist file.
- `outputs/datasets/atlas_native_v1`: 4,637 tasks (T-A 2,087, T-B 2,550). The split is by the paper's
  date: before 2025-07-01 is train (3,498), the rest is eval (1,139). A word-overlap baseline solves 28.4%
  (`lexical_solvable`, flagged in task.toml and counted in manifest.json). Each folder is a programmatic
  rewardkit task with no judge.

The agent reads only `task.toml` `[metadata]`: `paper_id` (for the leakage rules and the audit) and
`answer_schema` (a JSON string or a TOML table). It never reads tests/.

## Leakage

- **The question's own paper** is hidden by `source_paper`. The question's companion preprints are hidden
  by `blocklist`, and so is every experiment a blocked record ends in.
- **The audit.** After each observation is built, `View.audit` counts the rows of the own paper in it, and
  every R and E handle in it is checked against the View: one it hides (the own paper, a blocklisted
  companion, a paper the dated rule hides) is logged as `hidden_handles`. The audit also keeps a set of
  its own, read from the store and the blocklist file without the View (`tools.py`, `audit_rows`): the
  task's rows in `leakage.blocklist_path` whenever it is set, whether or not the `blocklist` rule is on,
  the experiments all of whose records they are, the experiments they end in with all their records, and
  every record and experiment of the own paper (by its pid). A handle of that set is logged as
  `blocklist_rows` and counted in the counter of that name. With `audit_fault` on, any of the three
  raises `OracleHarnessError` before the observation is sent or charged. So a profile that names a
  blocklist but leaves its rule out, or a View that reads a blocklist wrong, still cannot show a
  companion row. An experiment that keeps records off the blocklist is not in the set: the View shows
  it, rightly.
- **The native split.** `native_train` hides every paper dated on or after 2025-07-01 (`split_before`), and
  the undated ones. Every train task's oracle is the whole train split less its own paper: on r3 the guide
  says about 11,000 experiments from about 2,500 preprints for each of them.
- **Shown-only handles.** `open_experiment` takes only handles shown earlier, so dense handles cannot be
  probed.
- **Outcome reads.** Outcomes are read only through View methods. A test scans the exp_oracle sources for
  direct outcome reads.
- **The tests.**
  - `tests/test_exp_oracle_golden.py` replays strong proposals (the agents and cell each instruction names)
    for all 35 M1 tasks on the real ext index, and requires 0 own-paper and 0 companion rows.
  - `tests/test_exp_oracle_e2e.py` runs one whole trial, from the job file to the agent to the real
    toolbox, with a blocklist.

## Stage-0 checks (offline, 2026-11-23)

Read-only on the real indexes. The scripts and JSON outputs are in the session scratchpad
(`build/stage0/`). They are not committed.

**Replay of the logged Qwen queries.** The source is jobs `m1-defs-qwen-local-atlas-{low,medium,xhigh}-k16`:
1,680 trials. Each trial's `resolve_entity` texts and `search_evidence` queries were turned into
`query_experiment` proposals by a heuristic: atlas names become agents, cell lines become `cell`, and
gene-like leftovers become readouts. That gave 9,274 queries (1,995 in readout mode; 23 trials gave none).
Each ran under `m1_eval_ext` with the trial's own task.

The replay ran three times: before the review fixes, after round 1 and after round 2 (`replay.json`,
`replay_v2.json`, `replay_v4.json`; `replay_v3.json` is the round-2 matcher fixer's run before the
integrator's fixes, with the same label numbers).

| | Before | After round 1 | After round 2 |
|---|---|---|---|
| Top match label | close 35.7%, related 37.2%, distant 4.2%, none 22.9% | close 24.9%, related 39.9%, distant 14.6%, none 20.6% | close 25.2%, related 39.8%, distant 14.6%, none 20.5% |
| All labels shown (close / related / distant) | 5,474 / 6,598 / 1,027 | 3,860 / 6,779 / 2,969 | 3,891 / 6,778 / 2,969 |
| `relaxed` non-empty | 67.2% | 68.1% | 79.4% |
| A name left unresolved | not counted | 14.6% of queries | 14.5% |
| Errors, OracleHarnessError, hidden handles, own-paper rows | 0, 0, not checked, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Latency per query | p50 1.6 ms, p95 27 ms, max 350 ms | p50 1.7 ms, p95 33 ms, max 274 ms | p50 2.1 ms, p95 47 ms, max 315 ms |
| Opening a trial's View | about 20 ms | about 20 ms | about 40 ms (with the audit set) |
| Observation size | p50 1,729 chars, p95 2,439, max 3,087 | p50 1,772, p95 2,435, max 3,087 (limit 6,000) | p50 1,788, p95 2,470, max 3,138 |

**Round 2, query by query** (all 9,274 queries against round 1, `fullreplay.py`):

- 2,354 queries differ only in `relaxed`. Almost all of them gain the line "cell: no cell was asked;
  matched by species only". The heuristic sets a species and seldom a cell, so `relaxed` is non-empty far
  more often; no line says "same species only".
- 126 queries from 22 distinct proposals differ in a key, a label, a cell or a top match:
  - Right new keys: C. difficile (27 queries), bevacizumab (34), TMZ (9), IRE (7), S. pneumoniae,
    5-fluorouracil.
  - Wrong round-1 keys now unresolved: PD-1 → SNCA (25), iNOS → ISYNA1 (9).
  - p65 → RELA, which was plausible, is unresolved now (5): HGNC gives p65 to RELA and SYT1.
  - The cell "DE-TMZR" now matches nothing; before, it got a step-4 profile from a word.
  - "NSG" (a mouse strain written as a cell) gets a different made-up profile.
- The logged proposals are mostly single, clean atlas names. So the combination, cell-qualifier and
  family-readout regressions the round-2 skeptic found do not show in this replay. They are covered by
  tests (`tests/test_exp_oracle_matcher.py`, the `test_real_*` cases on r3).

The round-1 label shift has three causes, found by running both versions query by query on a sample of 250 trials
(1,361 queries, `diff_v2.py`):

- Most of it is the label table. The heuristic sets `species` from the logged search filters and seldom
  sets a cell. A same_species match was `close` and is now `related`; with a partial perturbation, or in
  readout mode, it is now `distant`. That moved 153 of 491 close results to related, and 146 related
  results to distant.
- Names that only a text match or a prefix gave are now unresolved: 28 close results became empty.
- Disease names asked alone are now matched on: 31 empty results became close.

In the same sample, 208 of the 301 empty results come from agents that do not resolve. These are mostly the
question's own new compound, which is hidden or not in the atlas, and the heuristic's artefacts. The other
93 are readout-mode queries, mostly on a word the heuristic took as a readout (a cell-line name, for
example).

**Leakage replay.** The 35 tasks of `m1_bench_defs_oracle` ran under `m1_eval_ext` with golden-style
strong proposals: 74 queries, and every one of the 78 shown experiments opened, showing 458 records. The
result was 0 own-paper rows, 0 companion rows and 0 audit faults. As a control, the same run without the
blocklist rule shows 38 companion rows. The numbers are the same after the fixes (`leakage_v2.json`), now
with the audit checking every handle.

**Native profiles.** On 20 sampled tasks of each split, `native_train` showed 13 to 10,763 experiments from
4 to 2,488 papers before the fix, and 11,016 to 11,024 experiments from 2,545 papers after it.
`native_eval` shows 14,979 to 14,993 from 3,444 papers, before and after. Both had 0 audit faults and 0
own-paper rows.

**Guide size.** The guide for 2025.08.30.673282-f2-bwd-02 (ext: about 17,000 experiments from about 3,800
preprints) is 488 words and 2,924 characters, about 660 tokens (o200k). It is byte-identical after both
rounds of fixes (checked with `cmp` after round 2). The three tool specs add about 970 tokens (3,216
characters; 3,248 before the empty `conditions` fix dropped `minLength`).

## Review fixes (2026-11-23)

An adversarial review found 23 real defects, some of them by two reviewers. 20 are fixed, each with a test
that failed before the fix:

- **Leakage.** The audit checks every R and E handle against the View, not only own-paper rows
  (`tools.py`, `OracleToolbox._hidden_handles`). `native_train` hides by the fixed split date
  (`split_before`, `split.py`), not by each question's date. The native profiles carry the hand-listed
  companions (`native_companions_r3.json`).
- **The matcher** (`matcher.py`).
  - A text-match candidate is never taken as a key. The name is unresolved, and a note lists up to 4
    candidate keys. A prefix or token guess is taken only when the atlas name holds the written name as
    whole words, with no added word that changes its meaning ("estrogen deprivation", "anti-…"). It is
    labelled at most `related`, with the note "X is a guess". Combination names ("LPS+IFNg",
    "PMA/ionomycin") are read as their parts. The cost is recall: names the old text vote got right
    (ATRA, IR, H2O2, "PD-1 blockade") and family names (IFN, TGF, dex) are now unresolved. The right key
    is then among the candidates the note lists.
  - Cells: hyphenated qualifiers are split off ("THP-1-derived M1 macrophages" is THP1, not the kidney
    line M1). A line name of 2 or fewer letters and digits gives way to a longer one. Markers, stages and
    culture words (CD8+, E18, 3D, Th17, M1/M2) are not taken as line names. Bare numbers no longer drive
    cell step 4.
  - A disease_state key that is all a proposal asks is matched on. Readout mode searches every spelling of
    a readout. Greek letters after a digit and Greek isoforms match (IL-1beta, PKCδ, p38γ).
  - Carriers: IL2 is a carrier only in T-cell culture. A carrier named beside another agent is background.
    A same_species match is `related`, not `close`.
- **Tools and episode.** A proposal left with nothing to match is a free `bad_argument`. `conditions` and
  `expect` may be empty. `nudges` counts only nudges that were sent.
- **Report.** A reward Harbor marks invalid (`reward_valid: false`) is not graded. The CSV has a `graded`
  column.

**Open, awaiting the user's review.** These are three defects in the native task generator
(`native_tasks.py`). They are not fixed. A fix needs a rebuild into a new dataset folder, and
`atlas_native_v1` stays as built.

- **[native 0] T-A tasks with several right options.** `make_ta` never checks that the distractor arms'
  masked outcomes differ from the target's. 48 T-A tasks have a distractor that reported the same outcome
  text, so a right answer can grade 0 (e.g. native-ta-2021.02.19.431942-e10021).
- **[native 3] T-B tasks with two arms of the same text.** `make_tb` groups arms by core keys only, so two
  options can have word-for-word the same perturbation text (3 of 2,550 T-B tasks, e.g.
  native-tb-2025.10.21.683770-e6290).
- **[leakage 3] Names the masker misses.** `_SEP` joins a name's pieces with at most one blank, hyphen,
  underscore, slash or dot. So poly(I:C), CL316,243 and 2'3'-cGAMP are not masked, and the gold option's
  agent stays readable in a few training tasks (e.g. native-ta-2025.02.15.638470-e12506).

Also open: the 62 companion candidates the `--candidates` detector found for the native task papers are
unreviewed and not in the blocklist. "Zorblax 7 b" still reaches cell step 3 through the one-letter token
"b". In readout mode a same_lineage match is labelled `distant`, as the plan says.

### Round 2 (2026-11-23)

A second review rechecked the round-1 fixes with reproductions. A matcher fixer and an audit fixer
fixed what it found, a skeptic rechecked each of them, and an integrator fixed the regressions the
skeptics confirmed. Each fix has a test that failed before it.

- **The audit** (`tools.py`, `audit_rows`). The audit reads the task's blocklist itself, so a profile that
  names a blocklist but leaves the rule out now faults (see Leakage). Every blocklist error names the
  profile, the task and the file. A profile that sets `blocklist_path` needs an entry for every task it
  runs. The `audit_fault` comments in the four profiles now say what it stops.
- **Combinations** (`matcher.py`, `_agent_parts`, `Matcher._wanted_agents`, `Matcher._wanted_agent`).
  - A part that is no name takes the stem before it: "TGF-β1/2", "IL-4/13", "IFN-α/β", "IL-12/18",
    "IL-17A/F".
  - "OGD/R" and "H/R" are read whole.
  - T-cell activation written as one name is anti-CD3 plus anti-CD28: "Dynabeads CD3/CD28", "anti-mouse
    CD3/CD28".
  - A part is read as the name alone is, by an HGNC name of one gene too: "TNF-α + LPS", "anti-PD-1/PD-L1",
    "IFNγ+TNFα". A part is never a guess, so "UV" of "UV + LPS" is unresolved.
  - A dose's "/" joins units: "JQ1 50 mg/kg/day", "LPS 100 ng/ml + IFN-γ 20 ng/ml".
  - "anti" written again on a later part stops "anti" from spreading: "anti-CD3/anti-CD28/IL-2" has IL-2.
  - A blockade of several targets is read whole ("PD-1/PD-L1 blockade", "IL-4/IL-13 blockade"), unless a
    target is an agent that no antibody is against ("LPS/PD-1 antibody").
- **HGNC names of more than one gene** are no key ("PD-1": PDCD1 and SNCA; "iNOS"; "p65"; "TAK1"). The
  note names the genes.
- **Recall** (`_normal_forms`, `Matcher._exact_agent`).
  - A name is read without a dose, a route, brackets, "recombinant"/"rh", or a species.
  - A position prefix is dropped, but never an enantiomer the plain name is not: "D-serine", "β-alanine",
    "L-glucose" stay unresolved.
  - A hand list of common names and drug names (`_COMMON_NAMES`; it needs review).
  - An antibody written by its target ("PD-1 blockade", "αPD-1").
  - A short name the visible records define (`_defined`), only when it abbreviates the long name
    (`_abbreviates`) and is no HGNC name. So "p38 (SB203580)", "CBP (carboplatin)" and "ERK1/2
    (temuterkib)" define nothing.
- **Cells** (`_cell_words`, `Matcher._cell`).
  - An agent qualifier and the agent before it are dropped, and so is the qualifier: "PMA-activated
    Jurkat" is JURKAT, not "as activated B cell"; "Dox-induced HEK293T" is not iPSC.
  - A stem-cell word is never a line, except "HESC" in capitals or a text that says endometrial or
    "T HESC".
  - An "h" or "m" before a stem-cell word gives the species: "hESC" is human.
  - An atlas type that names the origin wins ("iPSC-derived neuron").
  - A plural line name is read ("HUVECs", "T HESCs").
  - Step 2 skips agent names, genotypes ("p53-/-") and mutations ("G12D"). A number in brackets is no dose
    ("BE(2)-C").
  - Step 4 needs a visible record that holds every word kept, so "Zorblax-7 GFP" (or spheroids, M2,
    CD8+, ...) is unresolved.
- **Readouts** (`Matcher._readout`, `readout_reported`, `_readout_pool`).
  - Greek spellings are searched ("IL1B": "IL-1β").
  - "X1/2" is matched as its members and their HGNC symbols, and as the family name only when that is an
    HGNC name of a member ("ERK", "AKT", "JNK"). The family name is never matched as another member:
    "ERK1/2" is not "ERK5", "SMAD2/3" is not "SMAD4", and "JAK1/2" is not "JAK-STAT".
- **Carriers.** IL2 is background in a T-cell therapy record (CAR-T, TILs) and in a proposal whose words
  name T cells, but not T cells taken away. So {IL-2, "CD8 depletion"} keeps IL2 as the key, and R41852
  (an NK expansion after "CD3+ T-cell depletion") is not T-cell culture.
- **Species only.** With no cell resolved, the relaxed line says "matched by species only". When no
  record of the pool is of that species, it says "no visible X record is S" instead. It never claims
  that the matches are all of that species.

**Open after round 2** (not fixed; ids from the round-2 skeptic reports):

- [m1] "LPS,IFN-γ" and "TGF-β1,2" (a comma without a blank) are not split, so that "CL316,243" stays
  whole. "Dynabeads CD3" without CD28 is unresolved.
- [m2] Single-gene HGNC names that are also common words or other things keep their gene keys: T3
  (SLC25A5), T4 (CD4), CO (AQP1), Cis (CISH), ROS (ROS1). "activin A" is a guess for ACVR1.
- [m2] Still unresolved:
  - "anti-PD-1 antibody", "aPD-1", "plate-bound anti-CD3";
  - "0.1% DMSO", "X-ray 10 Gy", "IL-2 1000 U ml-1";
  - "NaB", "PA" (two meanings), "mTORC1", "TAK1" and "CPT1" (HGNC names of two genes), and "IL-17F"
    (not in the atlas).
- [m3] "H4", "H4 cells" and "H4 neuroglioma" are unresolved or named in text by histone H4. The round-1
  read of "H4 neuroglioma" as neural/glial came from a majority of 19 mixed "H4" hits. "E14 cortical
  neurons" is the E14 mESC line, and "M1 cells" is the M1 kidney line.
- [m4] The family name of "X1/2" is matched only when it is an HGNC name of a member, so a text that writes
  "STAT" or "SMAD" for STAT1/3 or SMAD2/3 is not counted.
- [native 0], [native 3], [leakage 3] above, and the 62 unreviewed companion candidates.

## Not verified yet

- **No live run.** No model has been called through this agent, and no Harbor job has run.
- **The forced final under vLLM.** The tool-free turn with `response_format` json_schema has not run
  against vLLM's qwen3 reasoning parser. The request shape is checked one layer down in a test. Whether
  Qwen returns a parseable envelope there, and how often the retry at effort `none` is needed, is unknown.
- **The forced final under Anthropic and OpenAI** keeps the tool definitions in the request with
  `tool_choice: none`, because a history with tool calls must carry them. This is untested against the
  real APIs.
- **The nudge and the replies budget** have not been measured on a real model.
- **The native split** follows plan §7: `native_train` hides by the fixed split date, not by the question's
  date (it used to, and the earliest train tasks then saw 0 papers). Not run with a model yet.
