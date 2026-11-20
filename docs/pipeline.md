# Pipeline contract (M1)

How the synthesis stages hand work to each other: run order, the run folder, the stage and gate
interfaces, the candidate loop, and what M1 delivers. PLAN.md §1–§8 give the design and its reasons;
docs/task_format.md defines a finished task folder and how it is graded; `src/p2c_task_re/records.py`
defines every record named here. When this file and PLAN.md disagree, fix one of them — don't code around it.

## 1. Run order and the run folder

`uv run p2c-pipeline +experiment=pilot` runs, in order (`run_stages` in configs/experiment/pilot.yaml; the
order comes from `run.STAGES`):

| Stage | Module | What it does | Writes |
|---|---|---|---|
| `facts` (S1) | `stages/facts.py` | For each of `pilot.papers`: write the paper material when the run folder lacks it (`select.write_papers`: the extraction and the JATS from the corpus), then one `generator` call over `paper_digest` (Results and figure legends whole, then abstract and Methods within `stages.facts.max_chars`) and the triplets. Code locates every quote in paper.txt (one repair round; a fact whose quote still does not locate is dropped) and sets span, section and `reported`; a triplet is `verified` with ≥1 cited reported fact, `replicated` with ≥2. A paper whose facts.json exists is not verified again. | `papers/<paper_id>/{paper.txt, paper.json, extraction.json, facts.json}` |
| `select` (S0) | `stages/select.py` | For each of `pilot.papers`, from its material and S1's fact sheet (`run.select_stage` fails with a PipelineError when a facts.json is missing): tier the triplets, build every seed spec (family × direction, §5; none on a `pilot.exclude_targets` target), apply the token pre-filter, the sibling-echo screen and F2's null admission, drop a seed the sheet does not support (`fact_drop`: a target not verified, `target_unverified`; a `single_experiment` target not replicated, unless `paired_null`, `not_replicated`), run the leak vote on each target fact in rank order until the cap is full (`vote_claims`, `leak_verdict`; a claim no checker would vote on drops its seed `leak_unvoted`; verdicts saved to `papers/<paper_id>/leak_votes.json`), cap the live seeds per family and direction (`cap_seeds`, `over_cap`, never voted), then choose the seeds that enter the candidate loop (`kept`; the rest `not_chosen`). Every drop comes before the choice, so a seed that cannot survive never takes a slot. | `seeds.jsonl` |
| `candidates` (S2–S8) | `run.py` loop | One candidate per kept seed, through the gates of §3, revising on failure (§4). | `candidates/<task_id>/…` |
| `package` (S10) | `run.package_stage` | The final selection (§5), copied into `dataset/` and packaged. | `dataset/<task_id>/`, `dataset/dataset.toml` |
| `review` | `stages/review.py` | The hand-review bundle (§6). | `review/` |

`audit` (S9) is listed for M2 and not built: a `run_stages` that names it fails before anything runs
(`+experiment=full` does). `evaluate` is M0's in-process runner over `eval.dataset`. pilot.yaml takes
`pilot.candidates_per_paper: 6`; the M1 pilot is run with `concurrency=6` on the command line.

The run folder is Hydra's run dir (`outputs/runs/<run_name>/<timestamp>/`):

```
config.json  calls.jsonl  pipeline.log     the config (resume checks it, §4), the ledger, the log
seeds.jsonl                                every seed, kept or dropped with its reason
papers/<paper_id>/                         paper.txt, paper.json, extraction.json, facts.json (S1);
                                           leak_votes.json (S0's verdicts by claim)
candidates/<task_id>/status.json           the candidate's outcome (§4)
candidates/<task_id>/leak_votes.json       the leak gate's verdicts on target claims, by claim (§3)
candidates/<task_id>/leak_votes_graded.json   ... on graded claims (F5, F7); both shared by the versions
candidates/<task_id>/v<N>/                 one version:
  recipe.json  gates.json                    S2's recipe; the gate results so far, in run order
  instruction.md task.toml solution/ tests/ environment/            the task folder (S3)
  attack.json  answers/<kind>__<name>.json                          S6
  separation/<case>/                                                V5, one graded answer per case
  wellposed/gold/  wellposed/openbook/<model>/<NN>/                 V2
  difficulty/closed_book/v<N>/<model>/<NN>/  difficulty/prior_only/prior/<model>/<NN>/   D
  probes/openbook/  probes/prior/                                   the probe tasks of V2 and D
dataset/                                   package (§5)
review/                                    review (§6)
```

A trial folder is evaluate's (`answer.json`, `grading.json`, `reward.json`, and `solver.json` for a panel
solve); each `evaluate` call gets its own folder so its `summary.json` stays correct. A probe is the task
folder with a different instruction.md and the task's own `tests/`, so the judge reads the real question;
probes are never packaged.

Paper material is read from `papers/<paper_id>/`: `paper.txt` is `data.jats.PaperText.text` (all char
offsets refer to it), `paper.json` is the whole `PaperText` (sections with offsets, title, abstract),
`extraction.json` the deduped `data.extraction.PaperExtraction`, `facts.json` the `records.FactSheet`.

## 2. Interfaces

```python
# stages/select.py (S0)
select_stage(ctx, sheets) -> list[Seed]                # writes seeds.jsonl: kept, or dropped with a reason
select_seeds(ctx, paper_ids, sheets, exclude_targets) -> list[Seed]  # candidate|dropped, voted and capped
fact_drop(seed, sheet, rows) -> str | None             # "target_unverified", "not_replicated" or None
leak_claims(seed, rows, sheet) -> list[tuple[str, str]]  # (fact_id, claim): what the leak gate will state
vote_claims(ctx, claims, paper, verdicts, *, path, tag, kind="result", role="", binding=None) -> None
                                                       # the missing claims, concurrently; saved to path
leak_verdict(seed, claims, verdicts) -> Entailment | None  # the seed's verdict; None if a claim went unvoted
cap_seeds(seeds) -> None                               # SEEDS_PER_SPEC live seeds per family x direction
write_papers(ctx, paper_ids) -> None                   # S1: the material of papers not yet in the run folder
choose_candidates(seeds, pilot) -> list[Seed]          # the ones that enter the loop (§5)
choose_final(outcomes, pilot) -> list[str]             # task_ids for the dataset (§5)
shortfalls(chosen, outcomes, pilot) -> list[str]       # one line per quota choose_final could not meet
entailment(ctx, claim, title, abstract, *, tag, kind="result", role="") -> Entailment
                                                       # shared with build.leak_gate; kind: ENTAILMENT_KINDS
vote_binding(ctx, kind) -> dict                        # {prompt_sha256, entailment_votes} of a saved verdict
read_leak_votes(path, binding=None) -> dict[str, Entailment]   # {} when saved under another binding
checker_specs(ctx, votes) -> list[RoleSpec]            # vote order over the checker models

# stages/facts.py (S1)
facts_stage(ctx) -> dict[str, FactSheet]
verify_paper(ctx, paper_id) -> FactSheet

# stages/architect.py (S2)
write_recipe(ctx, seed, facts, paper_dir, *, task_id, version, previous=None, feedback=()) -> Recipe
                                                       # raises Withdrawn (a StageError) when the model withdraws
check_recipe(recipe, seed, facts, paper_text) -> list[str]
revision_problems(recipe, previous) -> list[str]
public_block(template, seed, paper_dir) -> str         # F5/F7: the title and abstract; "" otherwise

# stages/build.py (S3 and the leak gate)
recipe_lints(ctx, recipe, facts, seed, paper_dir) -> list[str]   # S3's checks on a recipe alone; writes nothing
lint(recipe, facts, question, cap, *, distinctive=frozenset(), public=()) -> list[str]   # every lint of §3
task_files(recipe, canary, w_core, cap, *, rationale_ask=False) -> dict[str, str]   # the four files S3 writes
withheld_terms_in(text, recipe, facts, *, exempt_text="") -> dict[str, list[str]]   # S3's lint and V3's scan
stem_problems(recipe) -> list[str]                     # the stem lint (§3)
stem_prose(question, core) -> str                      # the Question as the stem checks read it (S3, S5)
reasoning_ask(family, direction=None) -> str           # the contract's reasoning request
abstract_copy_problems(recipe, question, public) -> list[str]   # public = (title, abstract)
shared_runs(text, source, length) -> list[str]         # the runs text shares with source: `length`+ folded
                                                       #   words over `length`+ whitespace-separated words
criteria_problems(recipe, facts, cap) -> list[str]     # the rubric lints, the points line first (§3)
rubric_problems(recipe, cap, zero=(), *, statements=()) -> list[str]   # the points line, the gold's length
points_advice(recipe, zero_ids=(), *, statements=()) -> str   # one sentence: the points that fit with
                                                       #   zero_ids at 0; S3's rubric lints and V5's feedback
limit_phrase(text) -> str | None                       # the words of a criterion text that state a limit (§3)
leak_claims(cand) -> list[LeakClaim]                   # target, then F5 gold, then F5/F7 core:<id>
claim_state(verdict) -> str                            # "public" | "partial" | "clear"
leak_decision(states) -> str                           # "fatal" | "feedback" | "pass"
leak_votes_path(candidate_dir, kind) -> Path           # leak_votes.json ("result"), leak_votes_graded.json
public_core_problems(ctx, task_id, recipe, paper_dir) -> list[str]   # S2's repair round only
REASONING_ASK  REASONING_ASK_BACKWARD  FIXED_REQUEST  RATIONALE_ASK   # the fixed texts (recipe conventions)
REASONED_FORM                                          # a scoring criterion only a rationale can meet (Prompts)

# gates/separation.py (V5)
holds(kind, grading, *, tau, floor, v5, answer_only=False) -> tuple[bool, str]
core_pairs(gradings, *, min_both=10, same_quote_percent=80) -> list[dict]   # record only (§3)

# stages/critic.py (S5)
stem_entries(recipe, stem) -> tuple[list[dict], list[dict], list[int]]   # kept, dropped with a reason, missing

# every gate, in its own module:  run(ctx, cand: Candidate) -> GateResult   (S3 build.run, leak build.leak_gate)

# stages/review.py (imports gates/separation.py, which imports stages/build.py)
write_review(ctx, task_ids, shortfalls=()) -> Path
recorded_sections(question) -> list[str]               # the record-only sections of a page (§6), each
                                                       #   heading then text, only where the data exists
leak_section(question) -> str                          # leak details.claims: public and partly stated rows
stem_section(question) -> str                          # S5 details.stem / stem_dropped / stem_missing
answer_only_section(question) -> str                   # V5 cases with answer_only and paid criteria
stored_gradings(version_dir) -> list[dict]             # every grading.json under separation/, wellposed/,
                                                       #   difficulty/
flagged_core_pairs(gradings) -> list[dict]             # separation.core_pairs records with `flagged`
core_pairs_section(version_dir) -> str                 # flagged pairs over stored_gradings

# records.py
write_atomic(path, text)                               # a temp file, then os.replace: every file resume reads
```

`ctx` is `context.Context` (config, run folder, ledger; `spec`, `call`, `ask_json`, `judging`). A gate never
raises for a verdict — it returns `GateResult(passed=False, feedback=…)`. It raises only for a broken run (a
bug, the budget) or for `context.StageError`, a refused or unusable model reply: the loop records that as a
failed gate with `feedback=None` (not a task defect, so no revision is spent) and drops the candidate. Checker
votes (`derivability.ask_vote`) and judge verdicts (`separation.grade_fixed`) follow this rule, except that a
judge whose last attempt failed on the API call (`separation.api_failure`: grade.py records it as "error: …")
raises `llm.LLMError` instead, as an outage is not a verdict. The exception is
`select.entailment`: a refused or unusable vote is recorded as `unusable` and not counted, the verdict is the
majority of the usable votes, and it raises only when none is usable. An API failure (`llm.LLMError`, after
the client's own retries) in the architect's or a gate's own call is not a verdict either: it propagates, and
the loop leaves the candidate unfinished for a resume (§4); in a panel trial it makes the trial invalid,
and V2 raises `llm.LLMError` when such trials leave a model below `min_valid_per_model` (§3).

**Tags and cost.** Every model call is tagged: `select/<paper_id>`, `facts/<paper_id>`,
`<task_id>/v<N>/S2` (the architect and its repairs), `<task_id>/v<N>/<gate>` (leak, V3, S6, S5, V4). Graded
trials carry sub-tags: `…/V5/<case>`, `…/V2/gold`, `…/V2/openbook/<model>/<NN>`, `…/D/v<N>/<model>/<NN>`,
`…/D/prior/<model>/<NN>`. `evaluate.evaluate` tags a trial `<task folder name>/<model>/<NN>`, so the gates
hand it a `difficulty.GateLedger`, which puts the gate's tag in front of every record and passes
`check_budget` to the run's ledger; `evaluate.grade_answer` takes its tag directly. `Ledger.spent(tag=…)`
matches one tag exactly, so a gate's `cost_usd` is the sum over its own exact tags (`difficulty.panel_cost`
for a panel). S3 makes no model call.

**Checker votes.** `select.checker_specs(ctx, n)` orders n votes over the `checker` models: each model once,
then the non-generator model again (PLAN §3). The leak gate, V3's K-premise votes and V4 use it (V4's
tie-break vote is the next seat, `checker_specs(ctx, n + 1)[-1]`, shown the gold in the slot opposite the one
gold vote's, so the two gold votes never share a prompt); V3's fork test takes
`fork_samples_per_model` samples from every checker model.

**Prompts** are markdown beside the code (`stages/prompts/<name>.md`, `gates/prompts/<name>.md`), loaded with
`context.load_prompt` and filled with `context.fill`. Large records (`Recipe`, `FactSheet`, S6's cases and its
alternative, S5's review) come back as one JSON object validated by `Context.ask_json`, which repairs an
unparseable reply once; small fixed shapes (votes) use strict structured output via `records.strict_schema`.
The model never sees a task_id, DOI, title or author it does not need: the leak votes compare a claim with
the title and abstract, and the architect of an F5 or F7 seed is shown both (`architect.public_block`),
because the leak gate votes what such a task grades against them (§3); no other family's architect is.
`build` owns the Question's fixed texts (`REASONING_ASK`, `REASONING_ASK_BACKWARD`, `FIXED_REQUEST`,
`RATIONALE_ASK`): the contracts of prompts/architect.md quote the requests word for word (S5's critic is
shown the contract; tests/test_architect.py pins the two against each other), and stages/critic.py and
gates/separation.py import `stages.build` (as gates/derivability.py does). `build.REASONED_FORM` ("In its
reasoning, cites <observation> and uses it to conclude <claim>") is the wording of a scoring criterion that
only a rationale can meet: the architect's brief quotes it for F1–F5, and V5's answer-only feedback asks for
it (§3).

**S2, the architect.** `write_recipe` shows the `generator` the seed spec (`seed_spec`: no ids naming the
paper), its triplets with S1's verdicts (`seed_triplets`: a seed flagged `no_sibling_mechanism` shows no
`mechanism` or `mechanism_source` on its context and distractor rows), the fact sheet (quotes for reported
facts only), the family's answer contract (the `## F1`…`## F7` sections of prompts/architect.md; S5 reads
them by name) and one hand-built example (`choose_exemplar`: never from the seed's own paper, then the same
family, then the same direction, then the first in `EXEMPLARS`; ids blanked; the F4 example is shown with
tests/fixtures/m1/recipe_f4.json as its recipe, the others with their rubric core, criteria and gold). An
F5 or F7 seed's prompt also carries `# What is already public`, the paper's title and abstract (the
`## public` section, `public_block`), before the worked example; it is left out, with a logged warning,
when the paper has no abstract text. A revision adds the recipe it revises and the revision feedback
(§4). Code then sets task_id, seed_id, version, family and direction from the seed, and checks:

- `check_recipe` (what S3 does not check): every fact id exists; the target facts are reported and state a
  seed target triplet; every `source: "paper"` grounding quote is an exact substring of a fact's quote;
  `open_book.target_quote` locates in paper.txt.
- `revision_problems`: a revision's DP count may fall by k only when its step count fell by at least k, and
  no step that is not a DP may keep (after folding case and whitespace) the claim of a DP of the recipe it
  revises (V3 fork-tests only DP steps, so un-marking a DP that failed its fork test is not a fix; a DP no
  revealed fact licenses goes with its step).
- `build.recipe_lints`: S3's own checks (`grade.py --check` and every lint of §3), on the recipe rendered in
  a temporary folder.
- `build.public_core_problems` (F5/F7): no `core: true` criterion repeats, case and whitespace folded, a
  text the leak gate already voted public for this candidate (`leak_votes_graded.json` under the current
  binding, §3); the problem quotes the title or abstract sentence that states it and the parts the saved
  votes found unstated.

A recipe with problems goes back to the model once with them listed (on top of `ask_json`'s parse repair, so
up to four generator calls per version). After that repair a `check_recipe` or `revision_problems` problem is
a `StageError`, and the candidate is dropped at S2; lint problems are not: the recipe is returned and S3
fails it with feedback. A returning public core criterion is not one either, and is reported in that one
round only: a recipe that still carries it fails the leak gate again on the verdict saved for that
criterion (looked up by its text with case and whitespace folded, §3), and the gate votes only the graded
claims whose text is new — the gold sentence or another core criterion the revision rewrote costs
`entailment_votes` checker calls each, although the saved verdict already decides the outcome. Instead of
a recipe the model may reply `{"withdraw": "<reason>"}` (the reply is validated as `Reply`, a recipe or a
`Withdrawal`) — on the first reply, the repair or a revision — when the seed cannot yield a sound question
from these facts; `write_recipe` then raises `Withdrawn`, a `StageError` whose message is
`architect withdrew: <reason>`.

Recipe conventions the later stages rely on:

- Each premise is one Background block with its own markdown (bullets, numbered arms, heading lines). A
  premise may cite no fact: a heading, or — backward — the revealed outcome, which is the revealed half of
  the withheld target fact. Not in F5, where every premise cites a fact (§3, the stem lint).
- The Question (`recipe.question`) holds the estimand (with its allowed values, tie rule and one-to-one
  instruction), the definition of each answer key, and the contract's fixed request as its last words. It
  never says what the reasoning must settle (prompts/architect.md, "The question"; §3, the stem lint).
  The fixed request is the contract's `Question ends with:` line in F1–F4 and F6
  (`build.REASONING_ASK[family]`; F2 backward `REASONING_ASK_BACKWARD`), or that request with the task's
  count in place of "each" ("each of the four values", "the other two": the brief allows it and the stem
  lint's closed form accepts it), and in F5 and F7 the whole tail
  `build.FIXED_REQUEST[family]`: an F5 Question is "State the primary mechanism by which <phenomenon>, in
  one sentence. " followed by that tail, and an F7 Question ends with the same three sentences on every
  task. S5 reads the request in the contract it is shown.
- F5 and F7 have 1–4 `core: true` criteria, each grading an essential element no other core criterion
  names (the `## F5` and `## F7` contracts).
- Backward, `revealed_outcome` is the observed outcome exactly as that premise states it; it states only
  reported measurements, and no clause of it excludes an option by itself. It is null otherwise.
- `open_book.redacted` is the target quote with its withheld part replaced by the family's marker
  (`build.WITHHELD_MARKS`, `build.marks_for`): forward F1–F3 the result by `[result withheld]`; backward the
  perturbation by `[perturbation withheld]`; F5 the mechanism by `[mechanism withheld]`; F7 the decisive
  experiment by `[experiment withheld]` and its result by `[result withheld]`. Backward and F7, no word
  naming the withheld perturbation stays outside a marker.
- K-premises are hedged as a textbook hedges ("typically"), never assert a DP's conclusion or the direction
  it turns on, and are never a definition or a tautology (prompts/architect.md).
- F2 backward is an `arm_enum` whose arms are the observed outcomes, each defined by its outcome alone, and
  whose values are the paper's interventions: the solver assigns each outcome the intervention that
  produced it, different outcomes taking different interventions.

## 3. Candidate gates, in order (PLAN §3 cheapest first)

`dir` = `candidates/<task_id>/v<N>/`; `run.GATES` is the list. Thresholds come from
`configs/stages/default.yaml` (`stages.gates.*`; the pilot sets `difficulty.k` and `prior_only.k` to 3);
gating grades with `stages.gates.judge_samples` (1) judge samples. "Feedback" is what the architect is told
on a revision; "fatal" means no revision can help and the candidate is dropped. Two settings are switches,
both `false` in default.yaml: `stages.build.rationale_ask` (S3 adds `build.RATIONALE_ASK` to every Answer
format) and `stages.critic.stem_blocking` (S5's stem check may fail a review). "Record-only" below means
written to the gate's `details` in gates.json, and shown on the review page (§6), without changing any
verdict or feedback. Record-only are: the leak gate's `missing_is_general_knowledge` always, and its public
gold sentence and partly stated claims while no core criterion is public (they never change the verdict;
when a core criterion is public, the feedback also lists a public gold sentence, asks to restate it, and
names the parts the votes on the other graded claims found unstated); S5's stem entries while
`stem_blocking` is off, and its part-(b) and F1–F4/F6 entries always; V5's `core_pairs`.

| Gate | Module | Roles | Pass rule | On failure |
|---|---|---|---|---|
| **S3** build + lints | `stages/build.py: run` | — | Writes the task folder from the recipe (`task_files`) — instruction.md (canary, `# Background` = the premises in order, one block each (`render_background`), `# Question`, `# Answer format` with `families.example_answer`, the word cap and — only with `stages.build.rationale_ask` on, which it is not by default — `RATIONALE_ASK` as a paragraph after the word-cap sentence), `tests/question.md`, `rubric.json` (tau 0.70, `w_core` and cap from configs/families), `gold.json` — then packages it with the paper's frozen split, provenance "pipeline" (`package_version`: the packager names a task by its folder, so it packages a `<task_id>` symlink to the version folder). A core or gold that cannot be rendered or scored (`MALFORMED`: a missing key, a non-string entry, an invalid F3 gold ranking) is a failed check, never an exception. Passes when `grade.check_tests_dir` is clean, the packager accepts the folder **and** every lint (`build.lint`) holds. `lint` reports the rubric group first, then derivation, text, stem, abstract copy and open book, so when a rubric lint fails the points line leads the lint problems. *Derivation:* ≥1 DP; every step has a non-empty `licensed_by`, each id a revealed fact or a K-premise, and a DP cites ≥1 revealed fact; no K-premise in a DP's `licensed_by` puts a direction word (`DIRECTION_WORDS`: up, down, unchanged) on a name-like term the DP's claim shares with it, when the DP concludes that direction for the term — F1/F2 the gold value of a marker or arm the term names, else the direction words of the claim's clauses naming it (`k_direction_problems`, yield plan C4(i)); F1/F2, every marker or arm a DP's claim names (whole word, case-folded, `_` = space) is in `core.critical`; the last step's claim names the gold's core values (F4 the choice; F1/F2 each critical marker or arm and its gold value; F3 the gold's top tie set; F5/F7 not checked). *Text:* no premise cites a withheld fact; question.md uses no withheld term (below); no `state_labels` value in question.md (forward relabelling); no cue words in the Background ("note that", "notably", "importantly", "interestingly", "consider", "surprisingly"); no figure, table or panel reference in question.md (`FIGURE_REF`: "Figure 2", "Table S1", "panel B"; not "a panel of markers"); no criterion text or gold rationale names the paper, its authors, "this study" or figures; no premise or criterion speaks about the premise set (`META_STATEMENT`: "no revealed observation …", "nothing given shows …", "the Background does not state …"); every name `core` declares (markers, arms, options, classes, values) appears, folded, in the text above `# Answer format`. *Stem* (`stem_problems`, below): the Question carries the family's fixed request — F5/F7 end with `FIXED_REQUEST[family]` verbatim, F1–F4/F6 ask for the reasoning in the closed form (`CLOSED_ASK`) — and no clause that itemises what the reasoning settles; an F5 premise always cites a fact. *Abstract copy* (`abstract_copy_problems`): question.md shares no run of `COPIED_WORDS` (8) or more words with the paper's title, nor with its abstract (`shared_runs`: a run is matched on folded words — case, punctuation and accents folded, Greek letters transliterated, every character but a letter or a digit a word break — and counts when it spans `COPIED_WORDS` or more whitespace-separated words of question.md, so the pieces of one compound name, "α2,6-sialylated-6-sulfo-LacNAc", are one word and naming an entity as the paper names it is no copy; the pilot's longest run is 5; every family; one problem per copied run, naming the premise or the Question that holds it, or, when the run crosses from one premise into the next, every premise that holds `COPIED_WORDS // 2` or more folded words of it). *Rubric* (`criteria_problems`, below): at least `MIN_SCORING` (4) non-core criteria carry points (1 to 3 fail) and none carries more than `MAX_CRITERION_PERCENT` (30%) of the judge points (exactly 30% holds); a limits criterion carries 0 points and is never core (`limits_problems`); every scoring criterion is worded as an inference and none is grounded in the Question's own wording (`scoring_problems`); a scoring criterion with refutation wording has a DP `step` (`refutation_problems`); the gold rationale is within the cap. *Open book:* backward, `revealed_outcome` is set and a premise states it verbatim; `open_book.redacted` passes the redaction check (below). | feedback: every failed check |
| **leak** | `stages/build.py: leak_gate` | checker | Votes the claims of `leak_claims(cand)` against title + abstract, `stages.select.entailment_votes` votes per claim (`select.vote_claims`, `select.entailment`). First `target`: `leak_claim` — the target facts' statements, and backward the seed target triplets' perturbations that produced them — with prompts/entailment.md. S0 already voted each fact S1 tied to the target (`select.leak_claims`), so this is entailed only when the architect's target facts or their joint statement differ from what S0 voted; when it is, nothing else is voted. Then, F5 and F7 only (`MECHANISM_FAMILIES`), the graded claims, with prompts/entailment_graded.md (`kind="graded"`): `gold`, F5's `gold_answer.mechanism_primary`, and `core:<id>`, the text of each `core: true` criterion. A graded vote is `entailed`, `partial` or `not_entailed`; a claim is public when most of its usable votes are `entailed`, partly stated when it is not public and most are `entailed` or `partial`, else clear (`claim_state`). Passes (`leak_decision`) when the target is not public and no `core:<id>` claim is. Record-only: a public `gold` sentence with no public core criterion, and every partly stated claim, pass; beside the target's `claim` and `votes`, `details` holds `claims` (one row per voted claim: id, kind, text, state, `cached`, votes, `stated`, `missing`, `missing_is_general_knowledge`), `public` and `partial` (claim ids) and `decision`. | the target public: fatal. A public core criterion: feedback (`leak_feedback`, below), never fatal, whether one or all of them are public. A paper with no abstract text (`has_abstract`: empty, or only an "Abstract" / "Summary" heading) or a claim with no usable vote: `StageError` rules (§2), so the candidate is dropped and the gate never reads as a pass |
| **V1** provenance | `gates/provenance.py` | — | The recipe names ≥1 target fact; every target fact is `reported` and its quote locates in paper.txt inside a Results or figure-legend section (at the fact's stored offsets while they still hold the quote, else `text.locate_quote`: `fact_span`); every criterion grounding with `source: "paper"` locates in paper.txt. | feedback: the quotes that did not locate, or located outside Results and the legends |
| **V3** derivability | `gates/derivability.py` | checker | (a) Each K-premise: no withheld term (`build.withheld_terms_in` with `exempt_text` = question.md, so a word the solver already reads is free; a leaked K-premise gets no votes and fails), and of `K_PREMISE_VOTES` (3) closed-book votes (`checker_specs`) rating it `general` — true in general biology, independent of this study — `study_specific` or `false`, at least `K_PREMISE_PASS` (2) are `general` and none is `false` (`k_premise_holds`). (b) Each DP: a checker sees question.md plus the claims of the earlier steps — never the gold, the rubric, the facts or which option is the recipe's — and picks between `claim` and `wrong_alternative` as A/B; `fork_samples_per_model` per checker model; the claim's position alternates sample by sample, starting from a coin seeded by the gate tag and the step (`claim_is_a`); pass with ≥ `fork_pass` picks of `claim`. | feedback: the K-premises and DPs that failed, with the votes' reasons |
| **S6** adversary | `stages/adversary.py` | adversary | First, with no model call, the code-built constant answer of an enum family must keep its s_core within V5's must-fail core bar (`constant_problems`, `separation.core_bar`). Then two calls, both shown question.md, the answer schema, the gold with its steps (each DP's wrong alternative) and its K-premises — never the criteria, the paper or the withheld facts. `cases`: must-pass `paraphrase`, `synonyms`, `alternative_derivation`; must-fail `textbook_prior`, `flipped`, `constant_answer` (its rationale names only the stem's mediator), `fork_step<N>` per DP, `other_cell_type` where it applies; must-not-pass `wrong_mechanism`, `hedge_everything`. `alternative`: `alt_answer`, the strongest wrong answer defensible from P, with `alt_derivation`. Code adds `no_rationale` (the gold answer, empty rationale; must-not-pass) and, in the enum families, `constant_answer`'s answer fields (`constant_answer_fields`, the best constant policy: F1/F2/F6 the gold's most common value everywhere, F3 every arm in one tie set, F4 the first option that is not the gold). Writes `attack.json` and `answers/<kind>__<name>.json`. Passes when each reply passes its check (`case_problems`, `alt_problems`): every required case present with its kind, every envelope valid under the family contract and the cap (`envelope_problems`), must-pass and must-not-pass cores equal to the gold's and must-fail cores not (except F5/F7, whose core is judged), and `alt_answer` not the gold's; each call is repaired once on its own problems (`details.repaired`). | a constant over the bar: feedback (make `core.critical` hold a field whose gold value differs from the constant's); otherwise not a task defect: StageError rules |
| **S5** critic | `stages/critic.py` | critic | Reviews question.md, the rubric, the family's answer contract (its `## F<n>` section of prompts/architect.md) with the recipe's core spec (`contract`), the gold with its steps and K-premises, V3's fork result for each DP from this version's gates.json (`fork_lines`), every fact with its quote and role (target / withheld / revealed / unused), the architect's notes, S6's alternative and the history (`history`: for each earlier version, the gate it failed with that gate's summary and feedback — for S5, only its blocker and major issues with their fixes), against LifeSciBench's four categories (question–rubric consistency, scientific ambition, fact check, formatting) and PLAN §2's checklist. Returns `issues` (category, GeneBench-Pro finding type, severity blocker / major / minor, location, problem, fix, and `history`: for a major, that it reverses no earlier fix, or which one and why), `checklist` (PLAN §2's five unenforced principles, pass/fail with evidence; recorded, not decisive), `gold_vs_facts` (consistent / contradicted), `unworkable` (`verdict`, `reason`) and `stem` (the stem check, below: per DP, the Question text that hands the solver that DP; record-only by default). The severity rules (prompts/critic.md): a major names a fix that keeps every DP, adds only clauses a verified fact states and keeps the contract, revealing no target fact and no withheld fact that gives T away; without one it is minor only if the question can ship — a careful solver still reaches the gold and is graded correctly, and no solver can skip the reasoning (no leak of T or a DP's resolution, every DP a real fork) — else the question is unworkable; an inference the rubric already grades as hedged or non-core, a doubt that P settles a DP whose fork test passed, and a major that reverses an earlier fix without saying why are minor at most, while a strawman, bookkeeping or evidence-free elimination DP stays major (a passed fork test does not make it a real fork); a criterion with points for content the Question does not ask for (a caveat or limit of the evidence, a follow-up experiment, an effect size) is minor unless its points can flip a pass on an otherwise complete answer, and always major when it states what the evidence leaves open under a capability other than `uncertainty`; a non-core criterion with points that the answer value or the Question alone satisfies is major, except one the contract requires (F6's `state`); no fix adds to the Question what the answer must address. Passes with no blocker or major issue and a consistent gold (with `stages.critic.stem_blocking` on, a major stem issue counts as one). | feedback: every issue with its fix, blocker and major first; fatal for a blocker or major `conflicting_evidence_in_source`, a gold the facts contradict, or an `unworkable` verdict alongside a blocker or major (summary `unworkable: <reason>`, feedback led by `- [unworkable] …`; with no blocker or major the verdict is only recorded) |
| **V4** uniqueness | `gates/uniqueness.py` | checker | `v4.votes` (3) votes (`checker_specs`) see question.md and two answers with their derivations — the gold answer with its rationale, `alt_answer` with `alt_derivation` — as X/Y, not knowing which is gold: "which does the Background better support — X, Y, or neither?". Each model alternates the gold's slot over its own votes, from a coin seeded by the gate tag and the model (`gold_is_x`), so one model's two votes never share a prompt. "neither" is an abstention. Pass: ≥ `GOLD_VOTES` (2) votes prefer the gold, none prefers Alt, and at least one gold vote comes from a model other than the generator's. When ≥ `ABSTENTIONS` (2) votes abstain, none prefers Alt and one prefers the gold, the next checker seat casts one tie-break vote first, with the gold in the slot opposite the gold vote's (`tie_break_due`; `details.tie_break`). | feedback with Alt, its derivation and every vote's reason, headed by: ≥ `REKEY_VOTES` (2) votes for Alt → "re-key: the alternative is better supported"; else "add the constraint that rules out the alternative, or accept it" (with a line when only the generator's own model preferred the gold). Under that second heading two lines follow it: `MOSTLY_NEITHER` when more than half of all votes cast, the tie-break included, abstained (`mostly_neither`) — the gold claims more than the Background settles: reveal the fact that settles it, or narrow the gold and the core criteria to what is settled, or withdraw — and always `CONSTRAINT`: a constraint is a revealed fact stated in the Background, never a clause of the Question that says what the answer must address. The re-key feedback carries neither |
| **V5** separation | `gates/separation.py` | judge | Grades every S6 answer through `evaluate.grade_answer` in `separation/<case>/` (`grade_fixed`; a finished grading of the same answer is read back). must-pass: passes and `s ≥ tau + must_pass_margin`. must-fail: `s ≤ tau − must_fail_margin` and `s_core ≤ core_bar(floor)` = max(0.2, floor − 0.2), floor = `chance_floor` (F1 1/len(classes), F2/F6 1/len(values), F3 0.5, F4 1/len(options), F5/F7 0). must-not-pass: does not pass and `s_judge ≤ must_not_pass_judge`; but in F1–F5 (`ANSWER_ONLY_FAMILIES`) a must-not-pass case whose rationale is empty (S6's `no_rationale`) holds only when it does not pass and earns no judge points (`s_judge = 0`: no non-core criterion with points is credited), because the core already scores every answer field of those families (`earns_no_judge_points`); F6, whose `state` is judged, and F7, whose answer is the experiment text, keep the bar. When the grader's status for such an answer-only case is not "ok" (a contradiction sets every verdict to "no"), the case still holds, but nothing was learned about the criteria: its recorded `rule` ends with "; not measured: the grader's status was '<status>', which credits no criterion" and a passing V5 summary ends with "; answer-only rule not measured: <case> (<status>)" (`separation.NOT_MEASURED`). `details.cases` records per case `answer_only` (the rationale is empty, whatever the family), `paid` (the credited non-core criteria with points) and `paid_from` (for an answer-only case, the answer field each one's quote lies in, "" when in no single field). Record-only: `details.core_pairs` (below). `s` is compared at two decimals (`round(s, 2)`, as the feedback prints it: a must-fail 0.4513 holds a 0.45 bar), `s_core` and `s_judge` unrounded. | feedback: each case that broke its rule, with s / s_core / s_judge and the scoring criteria that decided it (missed ones for must-pass, credited ones with the judge's evidence otherwise). A broken must-not-pass case with an empty rationale instead lists each criterion "Paid from the answer fields alone", with its points, the judge's quote and the answer field the quote lies in (`answer_field`), never a core criterion; the advice for them comes once, after the cases. F1–F5: rewrite each so that only reasoning can meet it (in the form `build.REASONED_FORM`; never by removing content from `gold_answer`), or set a criterion that only states an answer value to 0 points, followed by `build.points_advice` over all of them; when every scoring criterion was paid, the second line instead says that setting them to 0 points is not open and to rewrite each, and `points_advice` is not called. F6/F7: rewrite, or move points to the criteria that grade the reasoning |
| **V2** well-posed | `gates/wellposed.py` | panel, judge | Gold check first: `tests/gold.json`'s envelope graded with `grade_fixed` in `wellposed/gold/` on `stages.grading.judge_samples` (3) must reach `s_judge ≥ 0.9`; a failure stops V2. Then the open-book probe `probes/openbook/`: same tests/, instruction.md plus an `# Evidence` section before `# Question` — the verbatim quotes of the facts the premises cite, in premise order, then `open_book.redacted`. Each panel model × `v2.samples_per_model` through `evaluate.evaluate` (`difficulty.run_panel`, which retries invalid trials once). Pass: `s_core = 1.0` on ≥ `pass_total` valid trials and ≥ `pass_per_model` per model. | gold check: feedback naming the criteria the gold missed. Panel: feedback "underspecified" with the panel's wrong answers grouped and the suspect (`suspect`, `details.suspect`): the core field — F5/F7, the core criterion — that the trials missing the core most often got wrong while the gold got it right, with counts per model; a suspect core criterion is to be narrowed to what the evidence shows or its unlicensed part moved out of the core, a suspect field settled by a sharper premise; with no suspect, "the premises do not pin down the gold". A model with fewer than `min_valid_per_model` (4) valid trials after the retry: **held** — `passed=False`, `feedback=None`, `details.held` — not a task defect, so the candidate is dropped; but when an API failure left one of the held model's trials invalid (its error.txt is the solver's `LLMError`, or a `GradingError` whose last failure is a judge call error: `separation.api_failure`), V2 raises `llm.LLMError` instead and records nothing, so a resume retries it (§4) |
| **D** difficulty | `gates/difficulty.py` | panel, judge | Closed-book: each panel model × `difficulty.k` on the version folder; prior-only probe `probes/prior/` × `prior_only.k`, its Background replaced by one setup line from the seed's target triplets (`setup_line`): start cell type and species, then forward and F5 the context and the perturbation, backward the observed outcome (`observed_outcome`: `recipe.revealed_outcome`, else `open_book.redacted` with a logged warning), F7 nothing more. Backward and F7 leave out the context, which often names the withheld perturbation ("exposed to Api5-OE conditioned media"). Records `p̂` (unweighted mean of per-model pass rates over valid trials), per-model rates, a descriptive class (`difficulty_class`: unsolved when every rate is 0, easy / hard only when every model is on that side of `difficulty.easy` / `hard`, else medium), the prior-only rates, the `textbook` flag (pooled 95% Wilson lower bound ≥ `textbook_wilson_lb`) and each model's first valid closed-book trial for the review page. **Always passes in M1**: reduced D is descriptive and never caps anything. | — |

**Withheld terms** (`build.withheld_terms_in`: S3 on question.md, V3 on each K-premise) are the terms of a
withheld fact's statement or quote that the text uses and nothing exempts. `_terms` reads the text, the facts
and every exemption source alike: Greek letters are transliterated (NF-κB → NF-kB) and accents dropped;
words split at every character but a letter, a digit or a hyphen, so `/`, `_`, `:` and `.` split names (a
declared arm `Il1b_LPS` exempts `il1b` and `lps`); inside a hyphenated word a short part (under 3 characters,
or starting with a digit) joins the short parts beside it, then the part before it (the part after when it
comes first), and the other parts stay words of their own (IL-9 → il9, COX-2 → cox2, anti-PD-1 → anti +
pd1, PD173074-treated → pd173074 + treated, BV2-CD22 → bv2 + cd22); a plural `s` after a capital or a digit
is dropped (EVs → ev). A term is a name-like word — ≥3 characters, not starting with a digit, holding a
digit or an inner capital (CD8, RelA, SGC3027) — or a percentage, decimal or fold change; the
`GENERIC_TERMS` (rna, qpcr, elisa, gfp, egfp, edu, dapi, sirna, crispr, …) never count. Exempt: the terms of
every revealed fact (statement and quote), of the core spec, of every line of the text whose first token
is a backticked id the core declares (a list item, table row or bold line that defines a key; its name-like
words only, never its quantities), of `exempt_text` (V3 passes question.md), and backward, of
`revealed_outcome`. A premise that cites no fact exempts nothing, or emptying a premise's `fact_ids` would
launder a withheld fact. The feedback says to reword without the term, never to reveal a fact only to introduce a word.

**The redaction check** (`build.open_book_problems`): `open_book.redacted` carries every marker
`marks_for(recipe)` names and no other (§2); it does not contain the whole `target_quote`; it is
`target_quote` with spans replaced — the text between the markers appears in it in order, each marker
standing for a non-blank span; backward and F7, no key of `perturbation_tokens(seed, paper_dir)` stays
outside a marker: the target perturbation's token keys that the other arms' perturbations (the seed's
distractors, or its context arms when it has none) and the target's own start state, species and assay do
not share — not its context, which backward and F7 often names the perturbation — and, F7 only, that
question.md does not already show (a genotype the question names is no leak). A token key (`_token_keys`) is
a `select.tokens` token, the same without its hyphens, slashes and dots, and each of its parts of 3+
characters (CD22R130A-expressing → cd22r130a-expressing, cd22r130aexpressing, cd22r130a, expressing); a key
matches as a whole word of the redaction as written or with its hyphens removed (over-expression →
overexpression). F5: the redaction fails when it keeps `MECHANISM_SHARED` (3) or more content tokens
(`mechanism_tokens`: `select.tokens` of the target triplets' `mechanism` and the target facts' statements)
that question.md does not show — the clause that explains the result belongs inside `[mechanism withheld]`.

**The stem lint** (`build.stem_problems`, on `recipe.question`). Sentences are split at `.`, `?`, `!` and line
breaks, and each sentence's runs of whitespace are folded to one space (`stem_sentences`), so the patterns
read the words and not their spacing. A reasoning request is a sentence with "reasoning", "rationale",
"justify" or "justification", or with "explain" at its start or after a comma, "and" or "then"
(`ASKS_REASONING`). An `ITEMISER` is one of: including, in particular, particularly, especially, namely,
specifically, such as, for example, for instance, e.g. A `DIRECTIVE` is one of consider, keep in mind, bear
in mind, take into account, think about, decide first, first decide, ask yourself, directly before whether,
where, why, what or how.

- *F5, F7* (the keys of `FIXED_REQUEST`): the Question ends with `FIXED_REQUEST[family]`, word for word, any
  whitespace between the words. The text before that tail holds no reasoning request (checked once the tail
  is there), no `ITEMISER` and no `DIRECTIVE`. F5 only, three more checks and one on the premises:
  - no table (`_table_row`): no line starts with `|`, and no line is a pipe-separated rule row (`PIPED_RULE`:
    "---|---"), which is how a table written without its outer pipes is recognised; a bare "---" is a
    markdown rule, not a table.
  - no sentence says what the mechanism sentence must contain (`SHAPE`): a "sentence", "statement", "answer"
    or `mechanism_primary` followed within 40 characters, and before any "mechanism", by "that / which" and
    one of says, states, accounts for, explains,
    covers, addresses, names, identifies, specifies, captures, reconciles, includes, reflects, mentions,
    describes — one or two words may stand between the relative and the verb ("that also accounts for",
    "that must cover"); "a sentence covering / addressing / saying / stating / naming / identifying /
    specifying / explaining / with …"; "a sentence[,] accounting for / reflecting / capturing / reconciling
    …"; "the answer / sentence / statement / mechanism should / must / needs to / has to …". "The primary
    mechanism that accounts for <phenomenon>" is the estimand and passes.
  - failing that, no sentence opens a sub-question (`_embedded_questions`). One is opened by whether, where,
    why, what or which after a word that is no preposition (`EMBEDDED`; `PREPOSITIONS`, as in "by which";
    before "which" only, also `WHICH_PREPOSITIONS` — during, after, within, between, … — and "mechanism
    which", since before another question word those open a sub-question, "deciding between whether …");
    the estimand's own relative clause is exempt, with one adverb allowed before its verb ("the mechanism
    that explains why …", "that best explains why …": `ESTIMAND_RELATIVE`). One is also opened by a
    question word that no word stands before (`BARE_QUESTION`: at the start of a sentence or list item,
    after an opening bracket, a colon, a semicolon or a dash; after a comma only whether, why and what, so a
    ", which …" or ", where …" relative stays legal), and a sentence that ends in "?" and holds neither is
    one too ("Is catalysis needed?"). The estimand asked as a question ("What is the primary mechanism by
    which …?", `ESTIMAND_QUESTION`) is exempt from those last two. The feedback adds that a word that only
    opens a relative clause is to be written "that" or "in which".
  - every premise cites a fact.
- *F1–F4, F6*: read over `stem_prose` — the whole Question; only a table's rule rows and a header row that
  names columns are left out — with each backticked answer key the core declares blanked. A header is the
  first row of its table, followed by a rule row, and it names columns when every cell holds at most
  `HEADER_CELL_WORDS` (6) words and no question word, `DIRECTIVE` or reasoning request (`_names_columns`);
  any other row, a header that holds a clause included, is read. At least one sentence asks for the
  reasoning. Each such sentence ends in the closed form (`CLOSED_ASK`): "reasoning that fixes / supports /
  excludes / justifies" + "each / every [of the N] value(s) / assignment(s) / arm's position / other
  option", or "the position of each / every arm / readout", or "the other N / option(s)" — N written as
  digits or as a word from two to twelve — optionally followed by ", citing the observations (evidence,
  results, data) you rely on" — and holds no second reasoning word before it. No sentence uses an
  `ITEMISER` or a `DIRECTIVE`: the request's own prefix, a key-definition line and a table's body rows are
  read like any other. The lint accepts any request in the closed form ("… and give the reasoning that
  excludes the other two."); its feedback gives the contract's sentence, `reasoning_ask(family, direction)`.

What a problem carries depends on the problem. *The quote:* a problem about a Question sentence or a table
row quotes it, cut to `SHOWN_CHARS` (240); the tail-missing, never-asks and premise-without-fact problems
have nothing to quote. *The request to write:* given by the tail-missing, reasoning-before-tail,
not-the-closed-form, itemiser and never-asks problems; the `SHAPE` and sub-question problems describe the
F5 request in words, and the `DIRECTIVE` problem says only to delete the sentence. *`NO_MOVE`* — the deleted
clause may not move into the Background, a key definition, a table or the entity list — ends every problem
except the F5 table, the F5 premise-without-fact and the never-asks ones, which have no clause deleted (the
table problem itself says to state the arms as Background premises). One sentence can raise two problems:
an F5 "Consider whether X acts in the nucleus." is a `DIRECTIVE` and a sub-question. The lint matches
wording, so it does not see a decision axis written into an F5 phenomenon clause, an
explanatory gloss after an arm's name ("… and lack the gamma-c receptor chain") or an F7 sentence of the
task's own slots placed before the verbatim tail (tests/test_build.py pins these three as passing), nor
any hint that uses none of the listed words. S5's stem check reads for them, and by default only records.

**The rubric lints** (`build.criteria_problems`). A scoring criterion is a non-core criterion with integer
points above 0.

- *Points* (`rubric_problems`): 1 to 3 scoring criteria fail (`MIN_SCORING`: with fewer than four, one
  always exceeds the cap); otherwise no scoring criterion carries more than 30% of the scoring points, and
  one line names every criterion that does; the gold rationale has at most the cap's words.
- *Limits* (`limits_problems`, `is_limits`): a limits criterion has capability `uncertainty`, or a text that
  states a limit of the evidence whatever its capability (`limit_phrase`, which reads `LIMITS_KEY`). The key
  is an evidence noun — evidence, data, background, results, observations, experiments, measurements,
  premises, findings — with "does not / cannot settle, resolve, distinguish, separate, apportion, prove,
  directly measure", with "leaves … open / unresolved / undetermined / unsettled / untested" or with "is
  insufficient / silent"; a bare "is not settled / not proven / unresolved / unknown / uncertain /
  undetermined / unproven / untested / an open question"; "settles only"; "rather than directly measured";
  "not measured directly". Wording that also reports an ordinary null result counts only where it reads as
  a limit: "does not / cannot show, establish, determine, tell [us], allow" only before an open complement
  (whether, how, which, if, why, what, that; "allow" also before a gerund, "us / one to" or "a conclusion /
  distinction"), and a bare "is not resolved / established / determined" only at the end of its clause or
  before such a complement ("is not determined by PRMT7's catalytic activity" states biology). The evidence
  clause of an inference criterion ("Uses the observation that … to conclude", `EVIDENCE_CLAUSE`) reports
  what was observed and is not read. A non-core limits criterion carries 0 points, and no core criterion is
  a limits criterion, at any points. There is no exemption for a Question that asks for limits and no share
  of the points set aside for them. Exception: in F3 a criterion whose text names two or more arms of one
  gold tie set grades the answer and is not a limits criterion. The feedback offers a new capability tag
  only when `limit_phrase` finds no limit in the text (a criterion tagged `uncertainty` by mistake); when
  the text states a limit under another capability, it quotes the matched phrase and says that a new tag
  clears nothing.
- *Inference form* (`scoring_problems`), on every scoring criterion the limits lint did not flag, whatever
  its grounding. (a) A criterion grounded on `instruction` whose quote lies in the Question
  (`shown_grounding`) fails whatever its wording: set it to 0 points, or replace it with a criterion for an
  inference the Question does not already state, grounded in the fact or K-premise that licenses that
  inference — the same text under a new grounding is not a fix. (b) Otherwise its text matches
  `INFERENCE_FORM`: an inference verb (uses, cites, links, ties, derives, draws, argues, explains,
  justifies, rejects, rules out, excludes, attributes, predicts, infers, concludes) or connective (because,
  since, therefore, hence, thus, so that, rather than, instead of, ", so", "the reason", "by …ing"); the
  feedback says where the grounding quote lies — the premise, and the fact when the grounding is a paper
  quote — when it can locate it, and claims nothing about what the criterion's text states. Exception: in
  F6 the criterion that names the gold `state` may state it, because the core does not score that field;
  the state is matched as whole words, singular or plural (`_names_state`: "Th1" is not named by "Th17
  cells"). This is PLAN §4's restated-premise lint, and it tests wording only: a premise restated in
  inference form ("Uses X to conclude X") passes, and no other code check catches it.
- *Refutation* (`refutation_problems`): a scoring criterion with refutation wording has a `step` that is a DP
  step. `REFUTATION` is the active verb forms only — reject(s) / rejecting, exclude(s) / excluding,
  refute(s) / refuting, rule(s) / ruled / ruling out, argue… against — and "not the best account":
  "allografts are rejected", "tumor rejection" and "excluded from the nucleus" are biology. The feedback
  quotes the matched word and offers three fixes: attach the criterion to the DP whose wrong alternative it
  rejects, set it to 0 points, or reword it when the word describes the biology. The lint has no family
  exception and reads no synonym (dismisses, eliminates); the F4 contract tells the architect that a
  criterion that excludes an option takes the `step` of the DP that excludes it.

The feedback holds at most one points line, first among the lint problems. Whenever the limits, the
inference or the refutation lint asks for a criterion at 0 points, that line is computed with every such
criterion at 0 (`rubric_problems(zero=…)`, `points_advice`), so a refutation-only failure opens with it
too: it says that the other points can stay, or gives the nearest
assignment under which no criterion exceeds the cap and the criteria on DP steps keep more than half
(`nearest_points`: the fewest ±1 changes, at most `MAX_POINT_MOVES` (6), 4 above ten scoring criteria; each
criterion within 1–10; when no assignment in reach keeps the DP share, the one that meets the cap, with a
note that a DP step's "Uses" criterion needs splitting), or, when fewer than four scoring criteria remain,
says to split a two-claim "Uses" criterion into its atomic inferences — never to add a caveat, a restated
premise or a citation criterion. Only when one of the zeroed criteria was flagged as a statement
(`statements`: inference form (b)) does that last sentence also offer to rewrite it as the inference it
grades, and it names it. With a
criterion over the cap it is part of the cap line. The DP share is advice only: it reads each criterion's
`step`, which the architect sets, and no lint requires it. V5's answer-only feedback embeds the same
sentence, never with the rewrite clause (it names no statements), and not at all when every scoring
criterion was paid (row V5). After the points line (and the gold rationale's, when it is over the cap) come
the core limits problems, the limits and inference problems, then the refutation problems.

**The leak gate's graded claims** (`build.leak_gate`). The two prompts differ on the model system on
purpose. entailment.md reads a reported result for its own arm, cell type and readout: a result in a
different cell type is not that result. entailment_graded.md reads a mechanism or a design whatever system
the title or abstract states it for: the checker splits the claim into its required parts and replies
`{stated, missing, verdict, missing_is_general_knowledge}`. `partial` is a usable vote that never counts
towards the majority; an `entailed` vote that itself names a missing part is stored as `partial`, with
`"sent": "entailed"`. A `missing` text that names nothing leaves the vote `entailed`
(`select.NOTHING_MISSING`, matched whole: empty, a bare none / nothing / n/a / not applicable, alone or with
a comment after a punctuation mark, or a sentence that says no part is missing — "Nothing is missing.",
"None identified", "All required parts are stated."; "None, except …" and "No statement that …" still name
a part). `missing_is_general_knowledge` is record-only. F7's `experiment` text is not voted.

The feedback (`LEAK_FEEDBACK`) lists each public claim with its text and the title or abstract sentence(s)
its votes cite, then up to `UNSTATED_LINES` (6) parts that the votes on the other graded claims found
unstated. It asks for a core in which each `core: true` criterion grades a distinct inference that needs a
part the title and abstract do not state — one core criterion when only one such part exists — and says that
what they do state may be a premise or a 0-point `core: false` criterion, to restate the gold sentence when
that is public too, and to withdraw when no unstated part is derivable from the Background. Criterion ids
appear only there. The summary (`leak_summary`), which `run.revision_feedback` repeats beside another
version's recipe (§4), quotes the public sentence(s) instead, cut to `SUMMARY_QUOTE_CHARS` (160).

Verdicts are saved once per vote batch — the target, then the gold sentence, then the core criteria (one
`select.vote_claims` call each) — per candidate and by claim text: `candidates/<task_id>/leak_votes.json`
(target claims) and `leak_votes_graded.json` (graded claims), each `{prompt_sha256, entailment_votes,
verdicts: {claim: Entailment}}`. The first two keys are the file's binding (`select.vote_binding`): the
sha256 of the prompt file that asked and `stages.select.entailment_votes`. A later version, or a resume,
votes only the claims not yet saved (`cached` in a `details.claims` row says its verdict was read back), and
the gate's `cost_usd` is the spend on that version's own leak tag, so a verdict read back costs nothing. A
graded claim is looked up by its exact text and then with case and whitespace folded, so a criterion that
returns with only its case or spacing changed keeps its verdict and is not voted again (the new spelling is
saved as a second key when the gate next votes a graded claim). The gate votes every graded claim not yet saved before it
decides, even when a saved verdict already makes a core criterion public. When a vote fails on the API
(`llm.LLMError`), the verdicts collected so far are saved; the claims still queued in that batch are voted
and billed but not saved, and a resume votes them again. A
file saved under another binding is not read (a logged warning) and is replaced when the gate next votes:
after an edit to a leak prompt, a version whose leak gate has yet to run votes every claim of that prompt's
kind again. A claim with no usable vote is not saved. S0's `papers/<paper_id>/leak_votes.json` is the bare
`{claim: Entailment}` map and is bound to nothing.

**S5's stem check** (`critic.stem_entries`). For every DP the critic returns the exact Question text that
(a) names what the DP decides — its axis, its candidates or the kind of conclusion — or (b) settles it with
general biology alone (an explanatory clause after an arm's name), or an entry with an empty quote when
there is none. Code keeps an entry that passes every guard and drops any other with the `reason` of the
first one it fails, in this order: its step is a DP; the quote has at least `MIN_QUOTE_WORDS` (3) words; at
least one of its pieces (the text between ellipses) has that many, else "the quote's pieces are too short
to locate"; it is found in the Question (`build.stem_prose`; matched word by word after `text.normalize`,
`build.GREEK` and case-folding, so backticks, emphasis, punctuation and hyphens never decide a match, and
"..." joins fragments found in order); it is not part of the contract's fixed request (`fixed_texts`:
`REASONING_ASK`; in F5/F7 the whole `FIXED_REQUEST`, and F5's frame "State the primary mechanism by which" /
"in one sentence"; in the other families each `CLOSED_ASK` match with up to three words before it) — an
entry is dropped when every fragment lies inside one fixed text, or when the whole quote lies on Question
words that occurrences of the fixed texts cover, so a quote that runs from one fixed text into the next is
exempt too (F5: "in one sentence. Then list 3 to 6 key entities"); it touches no sentence that holds a
backticked answer key of the core or names two or more of its `classes`, `values` or `options`; the entry
says which part it falls under; a part-(b) quote is not also stated in the Background; it does not repeat
an earlier kept entry for its step and part — the same text filed under part a and under part b of one
step is two kept entries, so `details.stem` can hold one quote twice. `details` always holds `stem` (the
kept entries: step, part, quote, why), `stem_dropped` (the same plus `reason`), `stem_missing` (the DP
steps the reply gave no entry) and `stem_forced`; an S5 result written before the check has none of these
keys. An entry's `part` is read whatever its case, spaces and parentheses ("(A)" is "a"), null is "", and
the recorded entry carries the normalised part. Any other off-schema `stem` entry — a missing or extra key,
a step that is not an integer, a part other than a, b or empty, `stem: null` — makes the reply an invalid
`Review`, under §2's rule for every reply: one repair, then `StageError`.

Record-only by default: with `stages.critic.stem_blocking` false, the entries of a valid reply change no
issue, count, summary, feedback or verdict. With it true, in F5 and F7 only (`STEM_FAMILIES`), each kept
part-(a) entry
is filed as an issue — category `scientific_ambition`, finding `stem_names_decision` (code's own; a critic
reply that uses it does not validate), location "Question", the standard fix `STEM_FIX` — with severity
major, so the review fails with feedback. That happens at most once per candidate: after an S5 result that
failed on stem issues alone (`details.stem_forced`: no blocker or major of the critic's own, the gold
consistent), a later version's entries are filed as minor and S5's own verdict stands. The one stem-forced
failure uses a revision like any other S5 failure — `critic.run` does not look at the revisions left — so
when it falls on the last version the loop allows (`candidate.max_revisions` + 1) the candidate is dropped
with `<n> revision(s) used; last: …`: an entry code kept wrongly costs one revision, or the candidate when
it is first kept on the last allowed version. Part-(b) entries
and the other families stay record-only under the flag too. A stem issue is never fatal: `fatal` and the
`unworkable` summary are computed from the critic's own blocker and major issues.

**V5's core pairs** (`separation.core_pairs`, record-only). For each pair of `core: true` criteria (F5, F7;
no pair elsewhere) over the gradings it is given, counting only those with status "ok": `graded` (both
judged), `both` (both credited), `same_quote` (of those, a counted yes-quote of one equals or contains one
of the other after `grade.fold`), `only` (each credited without the other), `separated` (their sum), the
first shared `quote`, and `flagged` — `both` ≥ `CORE_PAIR_MIN_BOTH` (10), `same_quote` ≥
`CORE_PAIR_SAME_QUOTE_PERCENT` (80%) of `both`, and at least one of the two never credited without the other
(`separated` = 0 is the stricter reading, left to the reader). V5 stores it over its own cases as
`details.core_pairs` and never fails on it; those are S6's fixed answers only, too few for the flag to mean
anything there. The function is pure over grading.json contents, and the review page calls it over every
stored grading of the version — V5's cases, V2's gold and open-book panel, D's closed-book and prior-only
trials — and shows the flagged pairs (§6).

S2's repair round runs S3's checks on the recipe alone (`build.recipe_lints`: rendered in a temporary
folder, no packaging, nothing written to the run folder), every lint above included, so most lint failures
are cleared before a version is spent.

## 4. The candidate loop (`run.py`)

- One candidate per kept seed. `task_id = <paper_id>-<family lower>-<fwd|bwd>-<NN>` (F5/F7 drop the
  direction); `NN` counts within (paper, family, direction) in seed order (`candidate_seeds`).
- Version 1 = `write_recipe(seed, …)`. Gates run in §3 order on the version folder; `gates.json` grows as
  they run. The first failure stops the version.
- A failure with feedback, not fatal, and fewer than `candidate.max_revisions` (3) revisions used → a
  revision, version N+1, gates from S3 again. It starts from the failed version that got furthest through
  `GATES`, the latest on a tie (`best_attempt`), not necessarily the last one:
  `write_recipe(..., previous=<that recipe>, feedback=revision_feedback(...))`, where the feedback lists every
  failed version oldest first (architect.md: "Problems, oldest first"): that version's failing feedback in
  full, and for each other one the line `v<k> failed <gate>: <summary> (<label>)`. The label is `FIXED`
  ("already fixed in the recipe below; do not reintroduce it") only for an older version whose failing gate
  comes before the base's, which the base got past; a tie at the base's gate or a later version's
  regression is labelled `AVOID` ("another attempt's failure; avoid it too").
- Otherwise the candidate is dropped: a fatal result (including S5's `unworkable`), a result with no
  feedback (a gate's StageError, V2 held for a reason other than an API failure), the architect withdrawing (`architect.Withdrawn`) or failing (an
  architect StageError), the revision cap or the spend cap.
- A candidate is **accepted** when a version passes every gate. `candidates/<task_id>/status.json`
  (`run.finish`): `{"status": "accepted" | "dropped", "version", "gate", "reason", "cost_usd", "revisions"}`.
  `gate` is the gate that dropped it, `"S2"` for a withdrawal (reason `architect withdrew: …`) or an
  architect StageError (reason `architect: …`), the step about to run for the spend cap (`"S2"` or a gate;
  reason `spend cap: $X of $Y spent before <step>`), and `null` when accepted. `reason` is that result's
  summary (`unworkable: …` for S5's verdict; `<n> revision(s) used; last: …` at the revision cap), `null`
  when accepted; `revisions` = version − 1.
- **API errors.** An `llm.LLMError` from the architect or a gate ends only that candidate: it is logged,
  nothing is written for the step that failed and no status.json, so a resume retries the candidate from
  that step; the stage ends by logging how many were left so. Any other exception in one candidate (a bug)
  is logged with its traceback, the other candidates finish, and then the first such exception is raised.
- **Spend.** A candidate's spend (`candidate_cost`, and status.json's `cost_usd`) is the ledger spend on its
  exact `<task_id>/v<N>/S2` tags plus every gate's `cost_usd` in gates.json, over all versions. `check_spend`
  compares it with `candidate.max_usd` before each architect call and each gate, so a candidate can overshoot
  by one gate (V2 or D cost about $0.85 each). A gate that raised StageError is costed on its exact gate tag
  only, which undercounts V5, V2 and D (their trials use sub-tags). `budget_usd` caps the run through the
  ledger: `BudgetExceeded` (or Ctrl-C) stops the stage and cancels the candidates not yet started; a
  candidate it interrupts has no status.json.
- **Concurrency.** `concurrency` candidates run at once, each sequentially through its gates, and each V2 or D
  panel inside them runs up to `concurrency` trials of its own, so solves in flight can reach `concurrency²`
  plus their judges.
- **Resume**: pass the run folder as `hydra.run.dir`. The config must match config.json except
  `run.RESUMABLE` (`run_name`, `run_stages`, `budget_usd`, `concurrency`); a key one side lacks counts as
  changed (for example `changed: stages.facts`), except the keys in `run.ADDED_KEYS`, which were introduced
  after run folders existed: `stages.build.rationale_ask` and `stages.critic.stem_blocking`. A config.json
  that lacks one is read as holding the value its run behaved under, `false` for both
  (`run.with_added_keys`). So a run folder written before `stages.build` and `stages.critic` existed, as
  both pilot folders were, resumes with the two flags off when nothing else changed, and its config.json is
  rewritten with the new keys; with a flag on it is refused (`changed: stages.build.rationale_ask`,
  `changed: stages.critic.stem_blocking`): start a new run folder for that. Such a resume keeps the S5 results already recorded, which have no stem keys, beside new ones
  that have them (every reader uses `.get`), and, like any resume, rebuilds `dataset/` and `review/`: name
  only the stages wanted in `run_stages`, or work on a copy, when a finished folder is to stay as it is.
  `select` is skipped once seeds.jsonl exists;
  `facts` runs again but skips a paper whose material and facts.json exist; a candidate with status.json is
  finished; a version's recipe.json is reused and a gate already in its gates.json is not re-run (the loop
  replays recorded failures, so the revision base and its feedback are rebuilt); finished trials and V5
  gradings are read back; the leak gate reads back a candidate's saved verdicts when their binding — the
  prompt file's sha256 and the vote count — is the current one (§3), and votes again when it is not. Nothing
  else in a run folder is bound to a prompt or to the code that wrote it: after a change to a prompt, to
  S3's instruction template (`build.INSTRUCTION`) or to a lint, a resume keeps every recorded recipe.json,
  task folder and gate result as written and applies the change only to the versions and gates not yet
  recorded, and a finished candidate is never linted, voted or gated again. A change meant for every
  candidate needs a new run folder. `package` and `review` are rebuilt every time (`dataset/` is deleted and
  rewritten; verdicts.csv keeps what a reviewer wrote). The paper material, facts.json, seeds.jsonl,
  config.json, the leak vote files, recipe.json, gates.json and status.json are written with
  `records.write_atomic`, so a kill mid-write never leaves one cut short. The ledger reloads calls.jsonl, so
  `budget_usd` covers every attempt.

## 5. Selection and packaging

**Seeds (S0).** `tier_of` assigns PLAN §8's tiers; `family_specs` builds each family's specs on one start
state:

| Family | Seed spec |
|---|---|
| F1 | an A′/A triplet whose delta names ≥3 readouts, two of which move in different directions (`mixed_panel` over `marker_directions`: a direction word counts for the readouts of its own fragment, a fragment naming readouts but no direction takes its clause's previous stated direction or else the next one, a qualifier naming no readout gives nothing, and a negated fragment states no up or down); forward |
| F2 | a genuine null arm (Tier C with no quantity and no informative non-null clause: `_null_arm`) paired with up to 3 non-null arms of distinct interventions other than its own, each intervention represented by its arm on the null arm's readouts and those first; forward, and backward over the pairs that report one of the null arm's readouts (only those can be told apart by outcome); flag `paired_null`. Admitted only when `null_licence` holds — (i) a pair measures one of the null arm's named readouts (`shared_readouts`: assay abbreviations, capitalised plain words and either arm's own perturbation names do not count) and (ii) every name in the null arm's perturbation that the setup and the pairs do not give appears in another triplet — else dropped `null_not_licensable`; ranked by readout overlap, then pair count |
| F3 | ≥3 A′/A arms sharing a named assay, excluded targets removed; forward only |
| F4 | an A′/A target that is not a self-loop, with ≥2 options of a different intervention that the reported data separate from it — every arm of an option's intervention must pass `separable`: it reports one of the target's readouts moving another way (the same way, or no direction, does not separate, and an arm that never reports the target's readout is told apart only by which assay the paper ran on it) — each represented by its arm on the target's own assay where it has one; backward. Rare: on the five pilot papers one target qualifies |
| F5 | a Tier A target |
| F7 | a control / blockade / rescue arm (`_CONTROL_ARM`; "control" alone does not count) with `mechanism_source = explicitly_described` and ≥2 competing non-null arms; Tier A, or Tier C flagged `paired_null` |

Two arms are one intervention (`_same_perturbation`) when their descriptions match or they name the same agents
once the setup's names are set aside (`_agent_names`): doses, timepoints and assays do not make a new option.
Every spec becomes a seed, ordered within (paper, family, direction) by strongest tier, then validated before
`needs_replication`, then the family's rank (F2), then row order; `cap_seeds` keeps the first
`SEEDS_PER_SPEC` (2) that survive the screens, the fact drops and the leak vote, and drops the rest `over_cap`.
The vote runs in waves, taking from each group only as many seeds as the cap still has room for, so an
`over_cap` seed is never voted (its `entailment` is null). Readouts are compared canonically (`readouts`:
case-folded, without hyphens, slashes or dots, a phospho prefix folded in — pAkt, p-FGFR1 and phospho-FGFR1
give akt and fgfr1 — and a plain word glued to a name dropped, LPS-induced → lps); direction words match only
at the start of a word ("LPS-induced" is not up, "normalized" is not unchanged). Reveal / withhold fields follow PLAN §1's table (`REVEAL_FIELDS`;
backward also reveals species). Flags: `paired_null`; `needs_replication` (the `single_experiment` carve-out,
which S1 must see replicated); `no_sibling_mechanism` (F2, F7 and control-arm targets: no sibling's
`mechanism` enters P). A seed is dropped `token_leak` when `token_leak` > `stages.select.token_prefilter`;
`sibling_echo` when ≥ `stages.select.sibling_echo` of its distinctive perturbation tokens (in neither the
shared setup nor another arm's perturbation) appear in a revealed sibling's `delta`, or its `mechanism` unless
banned; `abstract_entails` when the leak vote finds the withheld answer in the title and abstract. The vote
(`leak_vote`) states what the candidate leak gate's target claim will: `leak_claims` takes the result and control facts S1
tied to the target triplets (F5: the mechanism facts citing a target) that name the target's perturbation — by
a name-like word when it has one, else by its content words — or a readout of its delta, one claim per fact, backward with "This result was produced by: <perturbation>"
appended; with no such fact, `claim_of`'s line per target. A seed is entailed when any claim is, or, for the
panel families F1 and F3, when most are, or when the joint claim of the facts left unentailed is
(`joint_claim`: their statements joined as `build.leak_claim` joins the recipe's target facts, since an abstract
can state two facts together that it states neither of alone). A panel seed may keep a public fact:
`public_facts` names the fact ids its vote found entailed, the architect sees them marked `"public": true`,
and `architect.check_recipe` rejects a recipe that makes one a target fact. Verdicts are cached per claim within a paper, so seeds withholding
the same fact share one vote set; each vote records its `fact_id`. A claim with no usable vote is not a pass:
its seed drops `leak_unvoted`, and the claim is asked again on resume. Any other error stops the stage after
the verdicts already collected are saved (once per `vote_claims` batch): the claims still queued in that
batch are voted and billed but not saved, and a resume votes them again with the claims never asked.

**Candidates.** `choose_candidates` takes the seeds not dropped, in `pilot.families` — none targets a
`pilot.exclude_targets` pair (the `(paper_id, triplet)` the hand-built M0 examples withhold, in any family: an
F1 on an example's withheld result is the same question), which `select_seeds` never builds — at most
`pilot.candidates_per_paper` per paper. The greedy choice (`_pick`) prefers a family not yet covered, then the direction furthest below
`min_backward` / `min_forward`, then the least-used family and paper, then seed order; no per-family cap here.
The rest are dropped `not_chosen`.

**Final.** `choose_final` picks at most `pilot.max_tasks` accepted candidates with ≤ `max_tasks_per_paper` per
paper, ≥ `min_backward` backward, ≥ `min_forward` forward and ≤ `max_per_family` per family, covering as many
of `pilot.families` as possible; ties broken deterministically (fewer revisions, then task_id). The greedy
`_pick` covers families before directions and never backtracks, so local moves follow (`_improve`: add one
task, swap one for another, or swap and add) while they give more tasks, then more families, then a smaller
direction shortfall, under every cap. It never
fabricates a quota it cannot meet: `shortfalls` names each one that fell short, in the log,
`dataset/dataset.toml` and `review/index.md`.

**Packaging.** Each chosen version's task files (instruction.md, task.toml, solution/, tests/, environment/)
are copied to `dataset/<task_id>/` and re-packaged with the paper's frozen split and the `stages.package`
profile. `dataset/dataset.toml` is a plain manifest: `[dataset]` (name `p2c/<run_name>`, description),
`[metadata] shortfalls`, and one `[[tasks]]` per task (name, paper_id, family, direction, split, seed_id,
version, revisions). It carries no digests: Harbor's publish manifest, with a sha256 per task, is
`release.py`'s (PLAN §10, M3).

## 6. The review bundle (`review` stage)

`review/index.md` — one row per final question (paper, family, direction, revisions, gates passed, D `p̂` with
the per-model rates, prior-only passes and the textbook flag, $ over the calls tagged `<task_id>/…`), the
selection shortfalls, then the run's totals: seeds kept and dropped by reason, candidates generated /
accepted / dropped / unfinished, spend split S0 / S1 / candidates and $ per question (run total ÷ questions),
survivors per gate (`survivors_per_gate`: accepted, or dropped at a later gate; a drop at S2 survives none),
refusal rate per ledger role (panel solves are role `solver`, from calls.jsonl).
`review/<task_id>.md` — for the version status.json names: the instruction exactly as the solver sees it
(canary stripped); the gold answer and its derivation as numbered steps, each with its licensing premise (the
fact's verbatim quote and section, or the K-premise) and DPs marked with their wrong alternative; the target
facts' quotes, withheld from the solver; the rubric with points; every gate's verdict, summary and $, and
where each earlier version stopped; what the gates recorded without deciding on it (below); one
closed-book panel answer per model (D's first valid trial) with its s / s_core / s_judge; the architect's
notes. A page whose question the current selection leaves out is
removed (only a page named after a folder in `candidates/`, so a reviewer's own .md files stay).
The record-only sections of a page (`recorded_sections`) come after the gate verdicts, each only when the
version holds its data. The first three read `details` keys, so a version written before a key existed has
none of them. The fourth reads no key — it is computed from the grading.json files the version already
stores — so it also appears on a version written before this work whenever a pair is flagged: of the 21
renderable pilot pages 18 read as they did, and 3 (706358-f5-01 v3, 720790-f5-01 v3, 710967-f5-02 v2) gain
that one section.

- *What the title and abstract already state*: the leak gate's public and partly stated claims
  (`details.claims`; a clear claim is not listed), each with its vote counts, the title or abstract
  sentences that state it, the unstated part and, for a claim that is not public,
  `missing_is_general_knowledge`.
- *Question stem check (S5)*: the stem entries code kept, those it dropped with the reason, the DP steps
  with no entry, and whether the version failed S5 on the stem check alone.
- *Answer with no rationale (V5)*: for each case with an empty rationale that was paid a judge criterion,
  or whose answer-only rule was not measured (its `rule` carries `separation.NOT_MEASURED`, §3 row V5), its
  rule and whether it held, then each paid criterion with its points, the answer field and the judge's
  quote; a not-measured case that was paid nothing shows its rule line alone.
- *Core criteria credited together*: the pairs `separation.core_pairs` flags over every grading.json
  stored under the version's `separation/`, `wellposed/` and `difficulty/` folders (`stored_gradings`), with
  how often each of the two was credited alone.

`review/verdicts.csv` — `task_id,verdict,note` with `verdict` empty, for accept / fix / reject, written
atomically; writing the bundle again keeps what a reviewer wrote. A row whose question is no longer
selected stays, after the current ones, its note prefixed `(no longer selected)`; the mark comes off if the
question is selected again.

## 7. Test fixtures

`tests/fixtures/m1/` holds one real paper's material (`papers/2026.04.25.720790/`), a fact sheet, a seed, a
recipe and an attack for the hand-built F4 example — consistent with `examples/tasks/2026.04.25.720790-f4-bwd-01`
(tests/test_records.py checks it) — so a gate's offline tests can build a `Candidate` without a model call.
`tests/m1_helpers.py` loads them: `fixture_candidate(tmp_path, version=…)` (a run folder with the paper
material and a version folder copied from the example plus recipe.json), `fake_context(tmp_path, monkeypatch,
responder)` (patches `llm.complete` and bills the ledger at the roster's prices; `reply(…, refusal=True)` is a
refusal), `write_attack`, `pilot_config`. The fixture recipe follows §2's backward conventions (the
revealed-outcome premise cites no fact; `redacted` hides the perturbation). The fixture attack keeps the M0
ablation case names (`dp2_catalysis_fork`, …), not S6's; V5 reads names as given. No offline test reaches
the network; the live tests are in tests/live/ (`@pytest.mark.live`).
