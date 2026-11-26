# Plan: the experiment oracle (atlas harness v2) — for review

Status: **draft for review. Nothing is built.** The goal is to turn the atlas harness into an experiment
oracle that can also serve as an RL environment. The agent describes an experiment it would run, and gets
back the closest experiments that were really done, with their outcomes and a report of how close each one
is. Please review §3 (the prompt) and §4 (the tools) in particular, and the decisions in §9.

How this was made:

- Four read-only maps: the harness code, the atlas data, the 35 tasks, and the tool use in the Qwen k16 and
  harness-v1 jobs.
- Three competing designs: "lab simulator", "RL first" and "change v1 least".
- A critic, which re-checked the designs against the code, the SQLite indexes and the job logs.
- This plan is the critic's recommended synthesis: the RL-first design as the base, with parts taken from the
  other two.
- A final fact-check of this document against primary sources. Its corrections are applied.

## 1. What the current harness tells us

- **Nearly all of the atlas arm's gain is leakage.**
  - On the 6 tasks whose own paper is in r3, the mean reward rose by +0.31 / +0.24 / +0.39 (Qwen low /
    medium / xhigh, against single-shot).
  - On the other 29 it changed by 0.00 / −0.03 / +0.05.
  - The trials on those 6 tasks touched their own paper in 95–96 of 96 per effort.
  - The largest win outside them (723296-f4, 0.00 → 0.54) came from a companion preprint of the same lab.
- **The extended index hands back the answer.** On `p2c_v2_ext_r2`, 29 of the 35 target triplets are stored
  word for word. `search_evidence "NFIC overexpression primary SHPT parathyroid cells"` returns the target
  R49250 first, and its outcome is the gold answer.
- **The models use few of the tools.** Shares of all calls, at all three efforts:

  | Tool | Share of calls |
  |---|---|
  | `search_evidence` | 43% |
  | `search_outcomes` | 21% |
  | `resolve_entity` | 16% |
  | `compare_interventions` | 0.1–0.4% |
  | `find_related_experiments` | 0.1–0.4% |

  33% of `resolve_entity` calls find nothing, and 148 calls passed filter keys at the top level. A typical
  failure was a setup that was found but whose outcome was never revealed.
- **Time, not the action budget, ends a Qwen episode.**
  - 29% / 34% / 46% of rollouts were forced to a final answer by the 1,500 s acting window.
  - Three jobs ran at once, 96 streams on one 2×A100 server: about 246 output tok/s in all, 3.7–4.8 tok/s per
    call.
  - A rollout read 84k–110k input tokens on average, because every turn re-sends the conversation and vLLM
    bills no cache.
- **The 4 tasks that score 0 everywhere need evidence the question no longer gives.**
  - With full premises they score 0.70–0.88 (the mean over 17 models); definitions only, 0.00–0.04.
  - The definitions-only rewrite removed the source paper's context triplets, which is what an oracle returns.
    A transfer oracle can only partly restore them.
- **Not mentioned is not unchanged.**
  - Outcomes are free text: `delta` averages 167 characters. Dose and time are only in the perturbation text.
  - Exact replicates in another paper are rare. 5.8% of records share both the key set and `context_key` with
    another paper's record; 27.9% share the key set alone.
  - So most matches will be partial, and the oracle must say how close each one is.

## 2. The environment

| | |
|---|---|
| **State** | The task instruction plus the oracle observations so far. Hidden: the question's paper, its companion preprints and the gold answer. |
| **Action** | One reply with 0–n tool calls: `query_experiment`, `open_experiment`, `submit_answer`. |
| **Observation** | Compact JSON: up to k matched records, each with setup, outcome and match report; pool counts over visible records; what was relaxed; the budget left. |
| **End** | Any of three: a valid `submit_answer`; a reply that holds a valid answer object; or the last reply, which is sent without tools and answered through a schema-constrained turn. |
| **Reward** | Terminal only: the task's rewardkit reward, unchanged. Atlas-native training tasks (§7) score programmatically, with no judge. |
| **Determinism** | The oracle is a pure function of (proposal, index, hidden set), so the variance within a GRPO group comes from the policy alone. |

It runs as today: `AtlasAgent` under Harbor, a new profile, `answer.json` graded by rewardkit. The `complete=`
seam of `run_episode` (`atlas/episode.py:215`) lets a GRPO trainer drive the same episode with its own sampler.

## 3. The system prompt (verbatim; about 450 words, about 670 Qwen tokens)

`{…}` is filled from the profile and from the counts of the visible index at render time. Today's guide plus
the tool specs is about 4.3k tokens; this prompt plus the three specs comes to about 1.8k.

```text
You can run experiments through an experiment oracle before you answer.

The oracle holds {n_experiments} real experiments from {n_papers} biology preprints, mostly human and mouse.
A record is one finding: a starting cell state, a perturbation, and the outcome its paper reported. The
oracle does not simulate anything: it returns the closest experiments that were really done and what their
papers reported. The study this question comes from, and preprints reporting the same work, are not in it,
so you will not find the answer itself: you find related experiments and decide whether their results
transfer.

Tools
- query_experiment: describe the experiment you would run: agents added, genes knocked down, overexpressed
  or mutated, the cell, the setting, the readouts you care about, and what you expect. You get up to {k}
  records from different papers, each with its setup, its outcome and a match report. Leave out the
  perturbation and name readouts to ask what changes those readouts in that cell.
- open_experiment: all arms of an experiment (E...) shown in an earlier result, each with its outcome: its
  controls and its other conditions.
- submit_answer: your final answer, the object the instruction's Answer format shows, and your rationale.
  It ends the question. If it does not fit the format you are told why and can send it again.

Reading a match
- perturbation: same | contains (the record adds agents, listed in extra) | partial (it shares some of
  yours; missing lists the rest) | same_target (the same gene or protein hit another way; direction says
  whether its effect should point the same way as yours or the opposite way).
- cell: same_line | named_in_text | same_cell_type | same_lineage (and the same cancer status) |
  same_species | other. Read the record's starting state too: a resistant, knockout, infected or surviving
  population is not a naive one.
- readouts: for each readout you named, reported or not_reported. not_reported means the paper did not
  describe it, not that it did not change.
- overall: close | related | distant, and matches come in that order. When nothing close exists, relaxed
  says what had to give.
- Dose, time and route are never matched. They are in the record's perturbation text: compare them before
  you transfer a result.

Budget
- {max_calls} oracle calls (query_experiment and open_experiment cost 1 each, a call that returns an error
  costs nothing, submit_answer is free) and {max_turns} replies. Every result ends with what is left.
- Put calls that do not depend on each other in one reply.
- When the calls run out, call submit_answer. Your last reply has no tools: if you get there, write only
  the answer object.

Records were extracted automatically and can be wrong. A distant match is weak evidence and an empty result
is no evidence: then answer from what you know. In your rationale, say which records you used and how they
differ from the question.
```

Why each line is there:

| Line | Failure it answers |
|---|---|
| "each with its setup, its outcome" | Setups were found and their outcomes never bought. |
| "an empty result is no evidence" | Answers got worse than single-shot after empty searches (673282-f2 went 0.55 → 0.12; one xhigh rollout had 9 empty results). |
| `not_reported` ≠ unchanged; the dose and time line | Over-transfer, e.g. irradiation records used as evidence about TMZ. |
| `submit_answer` | Prose around the JSON, and calls to tools that do not exist (`final_answer`, `answer`). |

The model never writes a perturbagen key and there is no reveal currency. The oracle resolves names itself;
the only handles the model passes are E handles it has been shown.

## 4. The tools

All three tools share these rules:

- **Validation.** Arguments are checked by `check_arguments` (`tools.py:642-697`), strictly on types and
  enums. In code the specs are built with the `_object` / `_string` helpers (`tools.py:473-501`), which add
  the `minItems`, `minLength` and `required` fields that `check_arguments` reads. The JSON below is the shape
  the model sees.
- **Forgiving names.** These are accepted and renamed, with the renaming echoed in `notes`:

  | Given | Taken as |
  |---|---|
  | `cell_line`, `cell_type` | `cell` |
  | `compounds`, `perturbations` | `agents` |
  | `knockout`, `loss_of_function` | `knockdown` |
  | `gain_of_function` | `overexpress` |
  | `final_answer`, `answer` | `submit_answer` |

  An unknown key gets `bad_argument` with the allowed keys.
- **Errors** are free, as today.
- **Budget.** Every observation ends with `"budget": {"calls_left": n, "replies_left": m}`.

### 4.1 `query_experiment` — the oracle (1 call)

```json
{"type": "object", "additionalProperties": false, "properties": {
  "agents":      {"type": "array", "maxItems": 4, "items": {"type": "string", "minLength": 1, "maxLength": 80},
                  "description": "compounds, proteins, pathogens, microbial products or conditions applied, e.g. 'JQ1', 'TNF-alpha', 'LPS', 'hypoxia'"},
  "knockdown":   {"type": "array", "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 40},
                  "description": "genes lost: knockout, knockdown, deletion"},
  "overexpress": {"type": "array", "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 40}},
  "mutate":      {"type": "array", "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 40},
                  "description": "genes carrying a mutation, e.g. 'KRAS G12D'"},
  "background":  {"type": "array", "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 80},
                  "description": "agents present in every arm (e.g. anti-CD3/CD28): not counted when matching"},
  "cell":        {"type": "string", "minLength": 1, "maxLength": 80, "description": "a cell line or a cell type"},
  "species":     {"type": "string", "enum": ["human", "mouse", "other"]},
  "setting":     {"type": "string", "enum": ["in_vitro", "ex_vivo", "organoid", "in_vivo"]},
  "readouts":    {"type": "array", "maxItems": 5, "items": {"type": "string", "minLength": 1, "maxLength": 40}},
  "conditions":  {"type": "string", "maxLength": 200, "description": "dose, time, comparator: logged, never matched"},
  "expect":      {"type": "string", "maxLength": 300, "description": "what you expect, before you see it: logged, never checked"}}}
```

At least one of `agents`, `knockdown`, `overexpress`, `mutate` or `readouts` must be given, else
`bad_argument`. The slot fixes the action, so the model never writes a key such as `gene|gof|MGMT`.

**The matcher.** It is categorical and lexicographic, with no weighted sum and no number shown. It runs
inside the View, over visible rows only.

1. **Resolve the perturbation.**
   - Each name goes to a key through the alias table, constrained by its slot:

     | Slot | Key |
     |---|---|
     | `knockdown` | `gene\|lof\|S` |
     | `overexpress` | `gene\|gof\|S` |
     | `mutate` | `gene\|mut\|S` |
     | `agents` | compound, biologic, pathogen, microbial_product, environmental, diet, cell or other |

   - Action words inside an agent string are parsed as a fallback: "MGMT OE", "shBRD4", "KRAS G12V".
   - Only keys that visible records carry are kept (`View.resolve`, `view.py:1026`). A symbol that resolves
     but has no visible key in its slot is kept as a symbol, for same-target matching.
2. **Separate the background.** Keys in the proposal's `background`, `disease_state|*` keys, and a short,
   reviewed list of carrier keys are ignored on both sides. The carrier keys are T-cell activation (anti-CD3,
   anti-CD28), IL2 in T-cell culture, tumor implantation and vehicle. A paper-count threshold is not used:
   at 50 papers it would also catch TNF, IFNG, hypoxia, ionizing radiation, cisplatin and TP53 loss.
3. **Resolve the cell.** The first of these that holds wins:
   1. a cell-line alias with a visible holder;
   2. a whole-word line name in a record's context or perturbation text (`named_in_text`). This is needed
      because U373 has no alias outside its hidden paper, yet 18 visible records name it as a whole word
      (25 counting U373MG);
   3. a token-set match to `experiment.cell_type` (1,613 values on ext), with a cancer-type token fallback
      for synonyms;
   4. the majority species, lineage and cancer status of the matched records.

   The model is never asked for a lineage, because the atlas files melanoma under three lineages.
4. **Build the pool.**
   - Visible records holding any resolved key.
   - Records acting on the same symbol another way: `gene|lof|S`, `gene|gof|S`, `gene|mut|S`, `biologic|S`
     and `biologic|ANTI-S`.
   - With no perturbation given (readout mode): the records whose outcome reports a named readout, narrowed
     by the cell.
5. **Grade each candidate.**
   - **Perturbation** (non-background keys only):

     | Grade | When |
     |---|---|
     | `same` | the same key set |
     | `contains` | all of the proposal's keys and more; the extras are listed in `extra` |
     | `partial` | some of the proposal's keys; `missing` lists the others |
     | `same_target` | the same symbol under another key; `direction` is `same`, `opposite` or `unclear` |

     The sign of each key: lof −, ANTI- −, gof +, biologic +, mut and compounds unclear.
   - **Cell**: the prompt's ladder. An equal non-line `context_key` counts as `same_cell_type`.
   - **Readouts**: each named readout is `reported` when it is in `delta`.
     - It is matched by whole token, with Greek letters spelled out and HGNC aliases.
     - It is case-sensitive for symbols, so "pERK" and "PERK" (EIF2AK3) stay apart. ERK sits inside a longer
       word in about 75 outcomes, so substrings are never used.
     - `end_text` is never read.
6. **Label.** Readout mode has no perturbation grade; there a match is `related` with a cell of
   `same_cell_type` or better, and `distant` otherwise. Anything not listed is `distant`.

   | Label | Perturbation | Cell |
   |---|---|---|
   | `close` | `same` or `contains` | `same_cell_type` or better |
   | `related` | `same` or `contains` | any |
   | `related` | `partial`, or `same_target` in the same direction | `same_cell_type` or better |

7. **Rank by the label first, so that the order and the labels never disagree.** Then:
   1. Perturbation: same > contains > partial > same_target (same direction) > same_target (unclear) >
      same_target (opposite).
   2. Cell, in the ladder's order.
   3. Setting equal.
   4. The number of readouts reported.
   5. Confidence: validated > multiple > single > preliminary.
   6. Record id.

   At most 1 record per paper is kept; k = 2 by default, at most 3.

**Observation** (typically 2.5–3.5k characters; the 6,000-character cap stays):

```json
{"asked": {"perturbation": ["compound|jq1"], "unresolved": [], "background": [],
           "cell": "ASPC1 (human, pancreatic ductal adenocarcinoma cell, tumor)", "readouts": ["BRD2"]},
 "matches": [
  {"record": "R10535", "experiment": "E3712", "overall": "related",
   "match": {"perturbation": "same", "extra": [], "missing": [], "cell": "same_lineage", "setting": "same",
             "readouts": {"BRD2": "not_reported"}},
   "setup": {"state": "NUT carcinoma cell",
             "perturbation": "Treatment with the BET bromodomain inhibitor JQ1 (… up to 12 h) …, assayed for MYC protein level …",
             "context": "NC797 patient-derived NUT carcinoma cell line, in vitro", "setting": "in_vitro",
             "year": 2022, "confidence": "single_experiment"},
   "outcome": {"change": "12 h JQ1 reduced tagged MYC protein ~5-fold … and decreased MYC genomic occupancy …",
               "end_state": "NUT carcinoma cell"},
   "n_arms": 2},
  {"record": "R…", "…": "…"}],
 "pool": {"records": 44, "papers": 17, "readout_reported": {"BRD2": 0}},
 "relaxed": ["cell: no visible JQ1 record in ASPC1 or another pancreatic ductal adenocarcinoma cell",
             "readout: no visible JQ1 record reports BRD2"],
 "notes": [], "budget": {"calls_left": 5, "replies_left": 9}}
```

**Left out on purpose:**

- a numeric score;
- the paper's title, DOI and P handle (the year stays);
- `end_text` and the end-state link;
- the list of sibling experiments.

The returned records count as revealed, so the logging and the own-paper audit work unchanged.

**Errors:** `bad_argument`, `budget_exhausted`, `action_disabled`.

### 4.2 `open_experiment` (1 call)

- **Argument:** `{"experiment": string ≤ 20}`, required.
- **Shown handles only.** Any E handle not shown earlier in this episode gets `unknown_handle`. This closes
  the probing of dense handles.
- **Returns:** the starting state and up to 12 arms, each with its perturbation text, keys, setting and
  outcome. When the arms do not fit, they are trimmed, keeping the matched arm first.
- **No sibling list.** Sibling experiments are not listed, because their names carry outcomes as setup.

### 4.3 `submit_answer` (free; ends the episode)

- **Arguments:** `{"answer": <the task's answer object>, "rationale": string}`, both required.
- **The schema.** It is built per task from the family's contract, `families.answer_fields_schema`
  (`families.py:45`), which reads the task's rubric `core` block. It is shipped in the task's metadata, in a
  new dataset folder. The existing folder is not edited, and the solver never sees gold or tests.
- **Validation.** It checks enums, required keys and no extra keys. It is done by hand or with `jsonschema`,
  which would be a new dependency.
- **On failure** the reply is `invalid_answer` with the reason. It is free and does not end the episode. After
  2 invalid answers the third is accepted as it is and graded.
- **On success** `answer.json` holds the object exactly as rewardkit reads it today.

### Tools dropped from this profile

The v1 tools keep working in the v1 profiles, unchanged.

| Tool | What happens to it |
|---|---|
| `resolve_entity` | Becomes internal: the observation echoes `asked` and `unresolved`. |
| `search_evidence`, `search_outcomes`, `reveal_outcome` | Replaced by `query_experiment`. |
| `compare_interventions`, `find_related_experiments` | Dropped: together 0.2–0.6% of calls. |
| `record_hypothesis` | Replaced by the `expect` field. Its correlation with reward within a task was +0.21 at low and −0.10 / −0.11 at medium / xhigh, so it is no reliable signal. |

## 5. Two worked examples (real rows; the shapes are final, the exact ranking is fixed later by golden tests)

**A. Nothing measures the readout** (task 673282-f2-bwd-02).

- **Proposal:** `{"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"], "setting": "in_vitro"}`.
- **Pool.** Under the M1 evaluation profile (ext, its paper P3751 hidden), `compound|jq1` has 44 visible
  records in 17 papers. On r3 it is 38 in 14. None is in a pancreatic cell, and none reports BRD2.
- **Top match:** R10535, NC797 NUT carcinoma, the only epithelial JQ1 record, so `same_lineage`. Its outcome
  is that JQ1 reduced MYC protein about 5-fold. This is the observation shown in §4.1.
- **What it gives the agent.** One call says the atlas cannot settle BRD2 after JQ1. In v1, the xhigh rollout
  went through 9 empty searches without learning that. The prompt then sends the agent back to its priors
  (single-shot scored 0.55 here, the v1 atlas arm 0.12).

**B. An independent close analog** (an atlas-native held-out record, r3).

- **The question** is built from R14570: TNF-α on THP-1-derived M1 macrophages, paper P1076. All of P1076 is
  hidden.
- **Proposal:** `{"agents": ["TNF-alpha"], "cell": "THP-1 macrophage", "readouts": ["NFκB", "IL-6"]}`.
- **Pool:** 557 visible `biologic|TNF` records in 134 papers, 20 of them on THP1.
- **Top match: R38864** (THP1, validated): same perturbation, `same_line`, NF-κB reported. Its outcome:
  increased phosphorylation of ERK1/2, p38, JNK, c-Jun and NF-κB p65, and increased NF-κB/AP-1 reporter
  activity.
- **Second: R18617** (THP1 NFκB-GFP reporter monocytes, 10 ng/mL for 24 h, single experiment). Its outcome:
  NFκB pathway activation and a pro-inflammatory response.
- **The held-out truth agrees with both:** "NFκB p65 nuclear translocation and proinflammatory cytokine
  expression". That is the cross-paper transfer the environment should reward.

## 6. Leakage, budgets, the final answer

### Evaluation profile (M1 tasks)

- **Index:** `p2c_v2_ext_r2`.
- **Hidden:** `source_paper` plus a companion blocklist.
  - The hand list from `docs/atlas_harness.md` has 10 companion papers, 154 rows.
  - Candidates from a rare-key signature detector are added after manual review. The detector recovers only 3
    of the 10 known pairs, so the hand list is required.
- **Why the source paper alone is not enough** (checked with the CLI):
  - A TMZ/U373 query under `source_paper_ext` returns the companion P18 in second place.
  - `gene|lof|ZC3H12C` occurs only in a companion and in the hidden paper, so any key-based oracle returns
    the companion.
- **What is left once companions are hidden.** Among other papers' records with the same key set as a source
  record, the closest outcome has token Jaccard 0.33. No near copy is left.
- **End states.** No end-state link crosses papers (0 of 8,143 on ext), so hiding a paper also hides its end
  states.
- **What the agent cannot see.** Paper identity is hidden (year only), and `open_experiment` takes only
  handles already shown.
- **Audit.** Any own-paper or blocklist row in an observation is a harness fault (`AtlasHarnessError`, not
  graded). A CI test replays an ideal proposal for each of the 35 tasks and for 300 random held-out records,
  and requires zero hits.

### Budgets

- 6 oracle calls and 10 replies.
- The deadline stays only as a safety stop, at 5,400 s. A rollout that reaches it is answered by the forced
  final call and graded. Dropping slow rollouts would bias the GRPO groups.
- Run one effort at a time, or lower `-n`, so that the streams do not crawl at about 4 tok/s each.

### Final answer

It is tried in order:

1. `submit_answer`.
2. A reply with no tool call. If its text holds a JSON object that validates (the last one in the text), that
   object is the answer and goes into `answer.json`. Otherwise the agent gets one nudge, if a reply is left.
3. The last reply: a tool-free turn with `response_format` json_schema (`complete(schema=…)`,
   `llm.py:1109-1111`). If that fails, the last JSON object is extracted; if that fails too, the turn is
   retried once at effort `none`.

That path exists in the code but has never run, least of all under vLLM's qwen3 reasoning parser, so it is
checked first (stage 0). A named `tool_choice` is not possible today: `complete()` takes only `auto` or
`none` (`llm.py:422-423`), and Qwen's template has none.

## 7. Tasks: evaluate on M1, train on atlas-native tasks

- **M1's 35 tasks are for evaluation only.** Training on them would be training on the test set, and their
  judge costs $0.123 per rollout, about $69 per 35 × 16 step.
- **Atlas-native training tasks** go into a new dataset folder, `outputs/datasets/atlas_native_v1/`. They
  have a programmatic rewardkit reward and no judge.
  - **T-A, "which arm produced this outcome"** (like F4). The pool is the 2,112 experiments with at least 3
    arms whose core key sets all differ. The task shows the state, the arms as options, and one arm's outcome
    with the agent names masked.
  - **T-B, "which outcome did this setup produce"**: the held-out outcome against 3 sibling arms' outcomes,
    masked the same way. The pool is the 2,672 experiments with at least 4 arms of distinct core key sets.
- **Split by paper and date.** Train on papers dated before 2025-07-01; evaluate on the rest.
  - The training oracle sees train-split papers only.
  - That needs a new mechanism, a global split rule or a train-only index folder. A per-task blocklist would
    need thousands of rows.
- **Curriculum filter.** Each task gets 4 rollouts without tools and 4 with the oracle. A task is dropped
  when the run without tools already solves it 4/4, or when a word-overlap baseline solves it (which catches
  masking leaks).
- **Headroom.** About 11–13% of records have an analog in another paper at the cell-type level or closer:
  13.3% by the focal key, 10.8% by the full key set. The pilot reports the gain apart for tasks with and
  without one.
- **T-C, marker directions** (like F1), needs an LLM pass that turns `delta` into marker:direction pairs. It
  is deferred.

## 8. Build and roll out

| File | Change | Size |
|---|---|---|
| `atlas/oracle.py` (new) | proposal parsing, slot → key, background, cell resolution, grades, labels, `differs`/`relaxed`; pure functions over View results | about 450 lines |
| `atlas/view.py` | `cell_profile`, `oracle_pool`, `readout_hits` (a new outcome reader, added to the reader-closure test) | about 200 lines |
| `atlas/config.py` | the three actions, `max_calls`, a long safety deadline, an `oracle` block (`k`, carrier keys), an `answer` block (`extract`, `max_invalid`), `audit_fault` | about 80 lines |
| `atlas/tools.py` | the three actions, a cost per action, the shown-handles set, the oracle guide | about 350 lines |
| `atlas/episode.py` | stop `submitted`, extraction and nudge, the schema-constrained last turn | about 120 lines |
| `harbor_atlas_agent.py`, `scripts/atlas_job_report.py` | the answer schema per task; oracle fields in `result.json` (label histogram, relaxed rate); within-group SD; cost at market price | about 160 lines |
| `atlas/native_tasks.py` (new) | the T-A / T-B generator, the split, the blocklists | about 450 lines |
| `configs/atlas/oracle_eval_ext.yaml`, `oracle_train.yaml`, `v1_hidden_ext.yaml` (new) | profiles | — |

That is about 1.8k lines plus tests. No existing profile, dataset or index changes, and the v1 arms stay
comparable.

**Tests:**

- determinism: the same proposal gives byte-identical observations across processes;
- golden examples frozen to an `index_id`;
- the leakage replay;
- the outcome-reader closure;
- budget accounting;
- `submit_answer` validation for every family;
- forgiving names;
- answer extraction;
- labels and ranking always agree.

**Stages:**

0. **Offline, no model cost.**
   - The tests above.
   - Turn the logged Qwen queries into proposals (3,277 `resolve_entity` and 8,867 `search_evidence`). Measure
     the label mix, the relaxed rate, latency (target under 50 ms) and observation size (p95 under 4k
     characters).
   - Check the json_schema last turn on the vLLM server.
1. **Canary.** 6 M1 tasks plus 30 native tasks × 4 rollouts at effort low. Expected: 0 own-paper rows. Also
   measured: forced-final rate, invalid rate, tokens and cost.
2. **Pilot.** 200 native training tasks × 16 at low, oracle against no tools. Measured:
   - within-group SD and the share of dead groups (SD < 0.05);
   - the gain by best available label;
   - calls per rollout.
3. **Sweep.** Three efforts on native evaluation and on M1-35, with these arms:
   - `oracle_eval_ext`;
   - `v1_hidden_ext`, the v1 tools with source and companions hidden. This is the honest baseline, since the
     v1 gain was leakage;
   - single-shot.

   Then GRPO.

**Go criteria before GRPO:**

| Measure | Target |
|---|---|
| own-paper rows | 0 |
| forced finals | ≤ 5% |
| invalid answers | ≤ 1% |
| median input tokens | ≤ 40k |
| dead groups | ≤ 30% |
| mean within-group SD | ≥ 0.15 |
| oracle gain on native eval | ≥ +0.05, and ≥ +0.10 where a cell-type-level analog exists |
| M1-35 | not below single-shot |

**Throughput to plan around:**

- In the v1 xhigh job, 560 rollouts produced 4.2M output tokens, more counting the turns that timed out. At
  about 246 tok/s that is 4.5–5 h for one GRPO step. Fewer replies should shorten it; the pilot measures by
  how much.
- At market price a v1 rollout cost $0.05–0.07; the target here is $0.03 or less.

## 9. Decisions for you (each with the default I recommend)

1. **The prompt (§3) and the tools (§4):** as written, or what to change.
2. **What M1 hides.** Default: the source paper plus companions, a transfer test.
   - The alternative hides only the target and its arm rows, and keeps the paper's other experiments. It could
     revive the 4 tasks that score 0.
   - But sibling records that end in the same state make it a lookup inside the paper: for 723114-f1-fwd-02
     they give 5 of the 6 gold markers. Its blocklist also cannot be built for 6 tasks.
   - So the alternative is a diagnostic only.
3. **Tool set for RL.** Default: only `query_experiment`, `open_experiment`, `submit_answer`. A setup-only
   browse tool is possible, at the cost of a larger action space.
4. **Matches per query.** Default: k = 2, at most 3.
5. **Readouts in the ranking** (it reads outcome text to rank). Default: yes, after label, perturbation, cell
   and setting, counted in `delta` only.
6. **Budget.** Default: 6 calls and 10 replies. The deadline is a safety stop, and a rollout that reaches it is
   graded, not dropped.
7. **Reward.** Default: terminal only, no cost per call. `expect` and the labels are logged for shaping later.
8. **Training data.** Default: atlas-native T-A and T-B on r3, split by paper date (before 2025-07-01 is
   training), in a new dataset folder with a train-only index or rule.
9. **Paper identity.** Default: hidden, year only. A title can state the result, e.g. "BRD2 upregulation as a
   pan-cancer adaptive resistance mechanism to BET inhibition".
10. **A structured index of dose, time, assay and direction** (a new index folder, a one-time LLM cost).
    Default: wait until after the canary.
11. **Reasoning echo for Qwen.** Today the earlier turns' thinking is sent back (`CHAT_ECHO_FIELDS`). Default:
    keep it for comparability, and measure in the pilot what dropping it saves.

## 10. Market price for Qwen (done, not committed)

- `configs/models/bench_local.yaml` now prices `vllm/Qwen/Qwen3.8-27B` at $0.425 / $2.55 per million input /
  output tokens. That is what `bench.yaml`'s `qwen/qwen3.8-27b`, the same weights on OpenRouter's pinned
  host, was billed on 2026-11-20.
- Input is billed at the full rate, because vLLM reports no cache.
- `tests/test_llm_vllm.py` is updated, and it passes.
- The k16 jobs keep the 0 they recorded. At this rate those atlas runs would have cost $26.27 / $28.69 / $36.85
  (low / medium / xhigh).
