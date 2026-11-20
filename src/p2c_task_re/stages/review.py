"""The hand-review bundle: what M1 hands the user (PLAN §11 M1 deliverable; docs/pipeline.md §6).

`write_review(ctx, task_ids)` reads the run folder and writes review/:

    index.md        one row per question — paper, family, direction, revisions, gates, D p̂ per model,
                    prior-only, $ — then the run's totals: the seed funnel, candidates, survivors per gate,
                    spend and $ per question, refusal rate per role
    <task_id>.md    one page per question: the instruction exactly as the solver sees it, the gold and its
                    derivation as numbered steps (each licensing fact's verbatim quote and section, or the
                    K-premise; DPs with their wrong alternative), the withheld target's own evidence, the
                    rubric with points, every gate's verdict, what the gates recorded beyond it (below),
                    and one sampled closed-book panel answer per model with its scores
    verdicts.csv    task_id,verdict,note with the verdict left empty for accept / fix / reject; verdicts and
                    notes already written there are kept when the bundle is written again, those of a
                    question no longer selected after the rest, its note marked "(no longer selected)"

A question page the new selection leaves out is removed, so review/ only ever shows the current selection.

After the gate verdicts a page shows what the gates record without deciding on it (`recorded_sections`),
each section only when the version holds its data. The first three read `details` keys, so a version
written before a key existed lacks them; the fourth is computed from the stored grading.json files, so it
also appears on a version written before this section existed when a pair is flagged:

    What the title and abstract already state   the leak gate's public and partly stated graded claims
                                                (`details.claims`): the located sentences, the unstated
                                                part and the record-only general-knowledge flag
    Question stem check (S5)                    the critic's stem entries code kept, those it dropped with
                                                the reason, and the DP steps with no entry
    Answer with no rationale (V5)               the judge criteria an answer-only case was paid for, with
                                                the answer field and the judge's quote; a case whose rule
                                                was not measured (the grader's status was not "ok")
    Core criteria credited together             `separation.core_pairs` over every stored grading of the
                                                version (`stored_gradings`), the flagged pairs only

Everything is read back from the run folder: candidates/<task_id>/status.json and the version it names
(recipe.json, gates.json, the task folder, D's trial folders), papers/<paper_id>/facts.json, seeds.jsonl and
calls.jsonl. Plain markdown, no HTML, so it reads the same in any viewer.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from p2c_task_re.context import Context
from p2c_task_re.gates import separation
from p2c_task_re.grading.grade import parse_answer
from p2c_task_re.records import FactSheet, GateName, GateResult, Recipe, write_atomic
from p2c_task_re.stages.package import paper_id_of, strip_canary

GATES = get_args(GateName)  # the candidate gates in run order (docs/pipeline.md §3)
INDEX_COLUMNS = [
    "question",
    "paper",
    "family",
    "direction",
    "revisions",
    "gates",
    "D p̂ (per model)",
    "prior-only",
    "$",
]
# Where a version folder keeps the gradings its gates stored (docs/pipeline.md §1): V5's cases, V2's gold and
# open-book panel, D's closed-book and prior-only trials. probes/ holds task folders and no grading.
GRADED_FOLDERS = ("separation", "wellposed", "difficulty")
# The leak gate's claim states a page shows (`build.claim_state`); a "clear" claim is not listed.
LEAK_STATES = {"public": "public", "partial": "partly stated"}
# S5's details keys of the stem check (`critic.stem_entries`); a result written before it has none.
STEM_KEYS = ("stem", "stem_dropped", "stem_missing")


@dataclass
class Question:
    """One final question as the run folder holds it: the version its status.json names."""

    task_id: str
    status: dict[str, Any]
    dir: Path  # candidates/<task_id>/v<N>/
    recipe: Recipe
    gates: list[GateResult]
    facts: FactSheet

    @property
    def paper_id(self) -> str:
        return paper_id_of(self.task_id, self.recipe.family, self.recipe.direction)

    def gate(self, name: str) -> GateResult | None:
        return next((result for result in self.gates if result.gate == name), None)


def write_review(ctx: Context, task_ids: list[str], shortfalls: Sequence[str] = ()) -> Path:
    """Write review/ for `task_ids` (the final selection, in that order); returns the review folder.

    `shortfalls` are the selection quotas the accepted pool could not meet (`select.shortfalls`)."""
    review = ctx.run_dir / "review"
    review.mkdir(parents=True, exist_ok=True)
    calls = read_jsonl(ctx.run_dir / "calls.jsonl")
    questions = [load_question(ctx.run_dir, task_id) for task_id in task_ids]
    for page in review.glob("*.md"):  # a question page of an earlier selection
        if page.stem not in task_ids and (ctx.run_dir / "candidates" / page.stem).is_dir():
            page.unlink()
    for question in questions:
        page = question_page(question, task_cost(calls, question.task_id))
        (review / f"{question.task_id}.md").write_text(page, encoding="utf-8")
    (review / "index.md").write_text(index_page(ctx, questions, calls, shortfalls), encoding="utf-8")
    write_verdicts(review / "verdicts.csv", task_ids)
    return review


def load_question(run_dir: Path, task_id: str) -> Question:
    candidate = run_dir / "candidates" / task_id
    status = json.loads((candidate / "status.json").read_text(encoding="utf-8"))
    version = candidate / f"v{status['version']}"
    recipe = Recipe.model_validate_json((version / "recipe.json").read_text(encoding="utf-8"))
    gates_file = version / "gates.json"
    gates = json.loads(gates_file.read_text(encoding="utf-8")) if gates_file.exists() else []
    paper_id = paper_id_of(task_id, recipe.family, recipe.direction)
    facts = FactSheet.model_validate_json(
        (run_dir / "papers" / paper_id / "facts.json").read_text(encoding="utf-8")
    )
    return Question(
        task_id=task_id,
        status=status,
        dir=version,
        recipe=recipe,
        gates=[GateResult.model_validate(result) for result in gates],
        facts=facts,
    )


# ---------------------------------------------------------------------------------- question page


def question_page(question: Question, cost: float) -> str:
    recipe, status = question.recipe, question.status
    direction = recipe.direction or "direction-neutral"
    version = f"v{status['version']} ({status.get('revisions', 0)} revision(s)), {status['status']}"
    parts = [
        f"# {question.task_id}",
        f"- Paper: {question.paper_id}\n- Family: {recipe.family}, {direction}\n- Version: {version}\n"
        f"- Seed: {recipe.seed_id}\n- Spend: ${cost:.2f}\n- Folder: `{_from_run(question.dir)}`",
        "Record your verdict in `verdicts.csv`: accept, fix or reject, with a note.",
        "## The instruction, as the solver sees it",
        _blockquote(strip_canary((question.dir / "instruction.md").read_text(encoding="utf-8"))),
        "## Gold answer",
        _json_block(recipe.gold_answer),
        _blockquote(recipe.gold_rationale),
        "## Derivation",
        derivation(recipe, question.facts),
        "## Target evidence, withheld from the solver",
        "\n".join(_fact_line(question.facts, fact_id) for fact_id in recipe.target_fact_ids),
        "## Rubric",
        rubric_section(question.dir),
        "## Gate verdicts",
        gates_section(question),
        *recorded_sections(question),
        "## Closed-book panel answers (one sampled trial per model)",
        sampled_answers(question),
        "## Architect's notes",
        recipe.notes.strip() or "(none)",
    ]
    return "\n\n".join(parts) + "\n"


def derivation(recipe: Recipe, facts: FactSheet) -> str:
    """The gold's steps as a numbered list: each claim, what licenses it, and a DP's wrong alternative."""
    k_premises = {k.id: k.text for k in recipe.k_premises}
    lines = []
    for step in recipe.steps:
        lines.append(f"{step.n}. {'**DP** ' if step.is_dp else ''}{step.claim}")
        for name in step.licensed_by:
            if name in k_premises:
                lines.append(f"   - {name} (K-premise, general biology): {k_premises[name]}")
            else:
                lines.append("   " + _fact_line(facts, name))
        if step.is_dp:
            lines.append(f"   - Wrong alternative: {step.wrong_alternative}")
    return "\n".join(lines)


def _fact_line(facts: FactSheet, fact_id: str) -> str:
    try:
        fact = facts.fact(fact_id)
    except KeyError:
        return f"- {fact_id}: not in the fact sheet"
    return f"- {fact_id} ({fact.section}): “{fact.quote.strip()}”"


def rubric_section(version_dir: Path) -> str:
    """The rubric as graded (tests/rubric.json): the core contract, then each criterion with its points."""
    rubric = json.loads((version_dir / "tests" / "rubric.json").read_text(encoding="utf-8"))
    judged = sum(c["points"] for c in rubric["criteria"] if not c.get("core"))
    head = (
        f"Core (`w_core` {rubric['w_core']:.2f}, pass at s ≥ {rubric['tau']:.2f} with s_core ≥ 0.9 and "
        f"s_judge ≥ 0.5): {_core_text(rubric['core'])}. Judge criteria carry {judged} points; 0-point items "
        "are diagnostic only."
    )
    rows = [[c["id"], str(c.get("step") or ""), _points(c), c["text"]] for c in rubric["criteria"]]
    return head + "\n\n" + _table(["id", "step", "points", "criterion"], rows)


def _points(criterion: dict[str, Any]) -> str:
    return f"{criterion['points']} (core)" if criterion.get("core") else str(criterion["points"])


def _core_text(core: dict[str, Any]) -> str:
    kind = core["type"]
    if kind == "choice":
        return "one of " + ", ".join(f"`{option}`" for option in core["options"])
    if kind == "arm_enum":
        critical = ", ".join(f"`{arm}`" for arm in core.get("critical", []))
        return (
            f"each of {', '.join(f'`{arm}`' for arm in core['arms'])} is one of "
            f"{', '.join(core['values'])}; critical: {critical}"
        )
    if kind == "marker_directions":
        critical = ", ".join(f"`{marker}`" for marker in core.get("critical", []))
        return (
            f"each of {', '.join(f'`{marker}`' for marker in core['markers'])} is "
            f"{' / '.join(core['classes'])}; critical: {critical}"
        )
    if kind == "ranking":
        return "a ranking of " + ", ".join(f"`{arm}`" for arm in core["arms"]) + " (tie sets allowed)"
    return "judged: the criteria marked core"


def gates_section(question: Question) -> str:
    rows = [
        [
            result.gate,
            ("pass" if result.passed else "FAIL") + (" (fatal)" if result.fatal else ""),
            result.summary,
            f"${result.cost_usd:.2f}",
        ]
        for result in question.gates
    ]
    table = _table(["gate", "verdict", "summary", "$"], rows) if rows else "No gate results recorded."
    history = revision_history(question)
    return table + ("\n\n" + history if history else "")


def revision_history(question: Question) -> str:
    """Where each earlier version stopped, so the reviewer sees what the revisions fixed."""
    lines = []
    for version in range(1, question.status["version"]):
        gates_file = question.dir.parent / f"v{version}" / "gates.json"
        if not gates_file.exists():
            continue
        results = json.loads(gates_file.read_text(encoding="utf-8"))
        failed = next((r for r in results if not r["passed"]), None)
        if failed:
            lines.append(f"- v{version} stopped at {failed['gate']}: {failed['summary']}")
    return ("Earlier versions:\n" + "\n".join(lines)) if lines else ""


# --------------------------------------------------------- what the gates record without deciding


def recorded_sections(question: Question) -> list[str]:
    """What the gates record beyond their verdict, as headings each followed by its text. A section is
    there only when the version holds its data. The leak, stem and answer-only sections read gates.json
    keys with .get, so a gates.json written before a key existed adds none of them. The core-pairs section
    reads no key: it is computed from the version's stored grading.json files, so it also appears on a
    version written before it existed when a pair is flagged."""
    sections = [
        ("## What the title and abstract already state", leak_section(question)),
        ("## Question stem check (S5)", stem_section(question)),
        ("## Answer with no rationale (V5)", answer_only_section(question)),
        ("## Core criteria credited together", core_pairs_section(question.dir)),
    ]
    return [part for heading, body in sections if body for part in (heading, body)]


def leak_section(question: Question) -> str:
    """The leak gate's claims that are public or partly stated (docs/pipeline.md §3 row leak): the claim,
    how its votes fell, the title or abstract sentences found to state it, the part the votes found
    unstated, and for a claim that is not public whether the vote called that part general knowledge
    (recorded, decides nothing). "" when the result has no `details.claims` or every claim is clear."""
    leak = question.gate("leak")
    details = leak.details if leak else {}
    rows = [row for row in details.get("claims") or [] if row.get("state") in LEAK_STATES]
    if not rows:
        return ""
    lines = [
        f"The leak gate's checker votes on the target and on what the task grades (decision: "
        f"{details.get('decision') or 'not recorded'}). A claim is public when most votes find it stated "
        "in full, partly stated when most find it stated in full or in part. Only a public target or a "
        "public core criterion fails the gate; the rest is recorded.",
        "",
    ]
    for row in rows:
        votes = Counter(str(vote.get("verdict")) for vote in row.get("votes") or [])
        counted = f" ({_counts(votes)})" if votes else ""
        lines.append(
            f"- **{_claim_name(str(row.get('id')))}**, {LEAK_STATES[row['state']]}{counted}: "
            f"{_line(row.get('text'))}"
        )
        lines += [f"  - Stated: “{_line(sentence)}”" for sentence in row.get("stated") or []]
        if _line(row.get("missing")):
            lines.append(f"  - Not stated: {_line(row.get('missing'))}")
        if row["state"] != "public":
            general = {True: "yes", False: "no"}.get(row.get("missing_is_general_knowledge"), "not said")
            lines.append(f"  - The vote calls the unstated part general knowledge: {general} (recorded only)")
    return "\n".join(lines)


def _claim_name(claim_id: str) -> str:
    """A leak claim id (`build.leak_claims`) in words."""
    if claim_id.startswith("core:"):
        return f"core criterion {claim_id.removeprefix('core:')}"
    return {"target": "the target claim", "gold": "the gold sentence"}.get(claim_id, claim_id)


def stem_section(question: Question) -> str:
    """S5's stem check (docs/pipeline.md §3 row S5): the Question text the critic quoted per decision point,
    split by code into the entries kept and those dropped with the guard they failed, and the DP steps the
    reply gave no entry. "" when the S5 result has none of `STEM_KEYS` (written before the check)."""
    s5 = question.gate("S5")
    details = s5.details if s5 else {}
    if not any(key in details for key in STEM_KEYS):
        return ""
    kept, dropped, missing = (details.get(key) or [] for key in STEM_KEYS)
    parts = [
        "Per decision point, the Question text the critic quoted as (a) naming what the step decides or "
        "(b) settling it with general biology alone. Code keeps an entry or drops it with a reason. "
        "Recorded only, unless `stages.critic.stem_blocking` is on."
        + (" This version failed S5 on the stem check alone." if details.get("stem_forced") else ""),
        f"Kept ({len(kept)}):" if kept else "Kept: none.",
        "\n".join(f"- {_stem_entry(entry)}" for entry in kept),
        f"Dropped ({len(dropped)}):" if dropped else "Dropped: none.",
        "\n".join(
            f"- {_stem_entry(entry)}\n  - Dropped: {entry.get('reason') or 'no reason recorded'}"
            for entry in dropped
        ),
        "Decision points with no entry: " + ", ".join(f"step {n}" for n in missing) + "."
        if missing
        else "Every decision point has an entry.",
    ]
    return "\n\n".join(part for part in parts if part)


def _stem_entry(entry: dict[str, Any]) -> str:
    part = f"part {entry['part']}" if entry.get("part") else "no part given"
    why = _line(entry.get("why"))
    return f"step {entry.get('step')}, {part}: “{_line(entry.get('quote'))}”" + (f" — {why}" if why else "")


def answer_only_section(question: Question) -> str:
    """The judge criteria V5's answer-only case was paid for (docs/pipeline.md §3 row V5): a case whose
    rationale is empty can only be credited from its answer fields. Per case, its rule and whether it held,
    then each paid criterion with its points, the answer field and the judge's quote. A case whose rule was
    not measured (`separation.NOT_MEASURED`: the grader's status was not "ok", so nothing was credited) is
    listed with its rule line alone. "" when no case records `answer_only` with `paid` criteria or an
    unmeasured rule (so also for a result written before those keys)."""
    v5 = question.gate("V5")
    cases = [
        case
        for case in (v5.details.get("cases") or [] if v5 else [])
        if case.get("answer_only")
        and (case.get("paid") or separation.NOT_MEASURED in str(case.get("rule") or ""))
    ]
    if not cases:
        return ""
    rubric = json.loads((question.dir / "tests" / "rubric.json").read_text(encoding="utf-8"))
    criteria = {c["id"]: c for c in rubric["criteria"]}
    parts = [
        "An answer with an empty rationale can be credited only from its answer fields. In "
        f"{separation.ANSWER_ONLY_FAMILIES[0]}–{separation.ANSWER_ONLY_FAMILIES[-1]} the core already "
        "scores those fields, so such a case must earn no judge points; F6 and F7 keep the s_judge bar."
    ]
    for case in cases:
        s_judge = case.get("s_judge")
        scored = f"s_judge {s_judge:.2f}; " if isinstance(s_judge, (int, float)) else ""
        parts.append(
            f"`{case.get('name')}` ({case.get('kind')}): {scored}the rule is: {case.get('rule')} "
            f"({'held' if case.get('held') else 'BROKEN'})."
        )
        fields, quotes = case.get("paid_from") or {}, case.get("evidence") or {}
        rows = []
        for criterion_id in case.get("paid") or []:
            criterion = criteria.get(criterion_id, {})
            field, quote = fields.get(criterion_id), quotes.get(criterion_id)
            rows.append(
                [
                    criterion_id,
                    str(criterion.get("points", "")),
                    f"`{field}`" if field else "no single field",
                    f"“{quote}”" if quote else "",
                    criterion.get("text", ""),
                ]
            )
        if rows:
            parts.append(_table(["paid", "points", "answer field", "judge's quote", "criterion"], rows))
    return "\n\n".join(parts)


def stored_gradings(version_dir: Path) -> list[dict[str, Any]]:
    """Every grading.json a version's gates stored, in path order: V5's cases, V2's gold and open-book
    panel, D's closed-book and prior-only trials (`GRADED_FOLDERS`). A file a crash cut short is skipped."""
    gradings = []
    for folder in GRADED_FOLDERS:
        for path in sorted((version_dir / folder).rglob("grading.json")):
            try:
                grading = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(grading, dict):
                gradings.append(grading)
    return gradings


def flagged_core_pairs(gradings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pairs of core criteria `separation.core_pairs` flags over `gradings` as one claim scored twice:
    credited together at least `separation.CORE_PAIR_MIN_BOTH` times, from one quote in at least
    `separation.CORE_PAIR_SAME_QUOTE_PERCENT` % of those, one of the two never credited without the other."""
    return [pair for pair in separation.core_pairs(gradings) if pair["flagged"]]


def core_pairs_section(version_dir: Path) -> str:
    """The flagged core pairs over every stored grading of the version (docs/pipeline.md §3 row V5, record
    only), with how often each of the two was credited alone, so a reader who wants "never separated" in
    both directions can apply it. "" when no pair is flagged: every enum family, and any version with too
    few gradings."""
    gradings = stored_gradings(version_dir)
    pairs = flagged_core_pairs(gradings)
    if not pairs:
        return ""
    usable = sum(grading.get("status") == "ok" for grading in gradings)
    rows = []
    for pair in pairs:
        a, b = pair["pair"]
        share = round(100 * pair["same_quote"] / pair["both"])
        rows.append(
            [
                f"{a}, {b}",
                str(pair["graded"]),
                str(pair["both"]),
                f"{pair['same_quote']} ({share}%)",
                f"{a} {pair['only'][a]} · {b} {pair['only'][b]}",
                f"“{pair['quote']}”" if pair["quote"] else "",
            ]
        )
    head = (
        f"Over the {usable} stored gradings of this version with status ok (V5's cases, V2's gold and "
        "open-book panel, D's closed-book and prior-only trials), these core criteria look like one claim "
        f"scored twice: credited together at least {separation.CORE_PAIR_MIN_BOTH} times, from one quote in "
        f"at least {separation.CORE_PAIR_SAME_QUOTE_PERCENT}% of those, and at least one of the two never "
        "credited without the other. Recorded only: no gate fails on it."
    )
    header = ["pair", "judged both", "credited both", "from one quote", "credited alone", "shared quote"]
    return head + "\n\n" + _table(header, rows)


def sampled_answers(question: Question) -> str:
    """D's sampled closed-book trial of each panel model: its scores, the answer and the rationale."""
    difficulty = question.gate("D")
    samples = difficulty.details.get("samples", {}) if difficulty else {}
    if not samples:
        return "No closed-book trials recorded (D did not run)."
    blocks = []
    for model, relative in samples.items():
        trial = question.dir / relative
        grading = json.loads((trial / "grading.json").read_text(encoding="utf-8"))
        verdict = "pass" if grading["passed"] else "fail"
        blocks.append(
            f"### {model}: s {grading['s']:.2f} · s_core {grading['s_core']:.2f} · "
            f"s_judge {grading['s_judge']:.2f} · {verdict}"
        )
        blocks.append(f"Trial folder: `{_from_run(trial)}`")
        text = (trial / "answer.json").read_text(encoding="utf-8") if (trial / "answer.json").exists() else ""
        parsed = parse_answer(text)
        if parsed is None:
            blocks.append("Not a usable answer; the raw reply:\n\n" + _fenced(text or "(empty)", "text"))
        else:
            blocks.append(_json_block(parsed.answer))
            blocks.append(_blockquote(parsed.rationale or "(no rationale)"))
        credited = [c["id"] for c in grading["criteria"] if c["verdict"] == "yes"]
        missed = [c["id"] for c in grading["criteria"] if c["verdict"] != "yes"]
        blocks.append(
            f"Credited: {', '.join(credited) or 'none'}. Not credited: {', '.join(missed) or 'none'}. "
            f"Grader status: {grading['status']}."
        )
    return "\n\n".join(blocks)


# ------------------------------------------------------------------------------------------ index


def index_page(
    ctx: Context, questions: list[Question], calls: list[dict[str, Any]], shortfalls: Sequence[str] = ()
) -> str:
    rows = [index_row(question, task_cost(calls, question.task_id)) for question in questions]
    parts = [
        f"# Review: {ctx.cfg.run_name}",
        f"{len(questions)} question(s). Open each page, then record accept / fix / reject and a note in "
        "`verdicts.csv`. D is reduced (k per panel model below the usual minimum): its p̂ is indicative and "
        "caps nothing.",
        _table(INDEX_COLUMNS, rows),
    ]
    if shortfalls:
        parts += ["## Selection shortfalls", "\n".join(f"- {note}" for note in shortfalls)]
    parts += [
        "## Run totals",
        run_totals(ctx.run_dir, questions, calls),
    ]
    return "\n\n".join(parts) + "\n"


def index_row(question: Question, cost: float) -> list[str]:
    recipe = question.recipe
    passed = sum(result.passed for result in question.gates)
    failed = [result.gate for result in question.gates if not result.passed]
    gates = f"{passed}/{len(question.gates)} pass" + (f" ({', '.join(failed)} failed)" if failed else "")
    p_hat, prior = "n/a", "n/a"
    if (difficulty := question.gate("D")) is not None:
        details = difficulty.details
        rates = details.get("per_model", {})
        per_model = " · ".join(f"{model} {_rate(stats.get('pass_rate'))}" for model, stats in rates.items())
        p_hat = f"{_rate(details.get('p_hat'))} ({per_model})"
        probe = details.get("prior_only", {})
        prior = f"{probe.get('passes', 0)}/{probe.get('valid', 0)}"
        prior += " textbook" if probe.get("textbook") else ""
    return [
        f"[{question.task_id}]({question.task_id}.md)",
        question.paper_id,
        recipe.family,
        recipe.direction or "neutral",
        str(question.status.get("revisions", 0)),
        gates,
        p_hat,
        prior,
        f"{cost:.2f}",
    ]


def run_totals(run_dir: Path, questions: list[Question], calls: list[dict[str, Any]]) -> str:
    seeds = read_jsonl(run_dir / "seeds.jsonl")
    statuses = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "candidates").glob("*/status.json"))
    ]
    started = sum(1 for path in (run_dir / "candidates").glob("*") if path.is_dir())
    outcome = Counter(status["status"] for status in statuses)
    dropped = Counter(seed.get("reason") or "unknown" for seed in seeds if seed.get("status") == "dropped")
    total = sum(call.get("cost_usd") or 0.0 for call in calls)
    select, facts = _spent(calls, "select/"), _spent(calls, "facts/")

    lines = [
        f"- Seeds: {len(seeds)} written, {sum(seed.get('status') == 'kept' for seed in seeds)} kept for the "
        "candidate loop" + (f"; dropped: {_counts(dropped)}" if dropped else ""),
        f"- Candidates: {started} generated: {outcome['accepted']} accepted, {outcome['dropped']} dropped"
        + (f", {started - len(statuses)} unfinished" if started > len(statuses) else ""),
        f"- Spend: ${total:.2f} over {len(calls)} calls (S0 ${select:.2f}, S1 ${facts:.2f}, candidates "
        f"${total - select - facts:.2f}); "
        + (f"${total / len(questions):.2f} per question" if questions else "no questions"),
    ]
    survivors = survivors_per_gate(statuses)
    survivor_rows = [[gate, f"{count} of {len(statuses)}"] for gate, count in survivors.items()]
    roles = refusals_per_role(calls)
    role_rows = [[role, str(n), str(refused), f"{refused / n:.1%}"] for role, (n, refused) in roles.items()]
    return "\n\n".join(
        [
            "\n".join(lines),
            "Survivors per gate (candidates whose last version got past it):",
            _table(["gate", "survivors"], survivor_rows),
            "Refusals per role (from calls.jsonl; the panel's solves are role `solver`):",
            _table(["role", "calls", "refusals", "rate"], role_rows),
        ]
    )


def survivors_per_gate(statuses: list[dict[str, Any]]) -> dict[str, int]:
    """Per gate, the finished candidates that got past it: every accepted one, and every one dropped at a
    later gate. One dropped outside the gates (the architect, its spend cap) passed none."""
    out = {}
    for position, gate in enumerate(GATES):
        out[gate] = sum(
            status["status"] == "accepted"
            or (status.get("gate") in GATES and GATES.index(status["gate"]) > position)
            for status in statuses
        )
    return out


def refusals_per_role(calls: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """role → (calls, refusals), in first-seen order."""
    out: dict[str, tuple[int, int]] = {}
    for call in calls:
        n, refused = out.get(call["role"], (0, 0))
        out[call["role"]] = (n + 1, refused + bool(call.get("refusal")))
    return out


def task_cost(calls: list[dict[str, Any]], task_id: str) -> float:
    """Every call one candidate made, all versions and gates: tags `<task_id>/…` (docs/pipeline.md §2)."""
    return _spent(calls, f"{task_id}/")


def _spent(calls: list[dict[str, Any]], prefix: str) -> float:
    return sum(call.get("cost_usd") or 0.0 for call in calls if (call.get("tag") or "").startswith(prefix))


# --------------------------------------------------------------------------------------- verdicts


# Marks the note of a row whose question an earlier selection had and the current one does not.
NO_LONGER_SELECTED = "(no longer selected)"


def write_verdicts(path: Path, task_ids: list[str]) -> None:
    """verdicts.csv: one row per question, verdict empty; what a reviewer already wrote is kept. A row of a
    question no longer selected stays, after the current ones, its note marked `NO_LONGER_SELECTED`; the
    mark comes off if the question is selected again."""
    written: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            written = {row["task_id"]: row for row in csv.DictReader(handle)}
    rows = []
    for task_id in task_ids:
        row = written.pop(task_id, {})
        note = row.get("note", "")
        if note.startswith(NO_LONGER_SELECTED):
            note = note.removeprefix(NO_LONGER_SELECTED).lstrip()
        rows.append([task_id, row.get("verdict", ""), note])
    for task_id, row in written.items():
        note = row.get("note", "")
        if not note.startswith(NO_LONGER_SELECTED):
            note = f"{NO_LONGER_SELECTED} {note}".strip()
        rows.append([task_id, row.get("verdict", ""), note])
    text = io.StringIO(newline="")
    csv.writer(text).writerows([["task_id", "verdict", "note"], *rows])
    write_atomic(path, text.getvalue())


# ------------------------------------------------------------------------------------------ helpers


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every readable line of a .jsonl file (none if it is missing); a line cut by a crash is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def _cell(value: str) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _line(value: Any) -> str:
    """A recorded text on one line; "" for a missing or non-text value."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def _blockquote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.strip().splitlines())


def _json_block(value: Any) -> str:
    return _fenced(json.dumps(value, indent=2, ensure_ascii=False), "json")


def _fenced(text: str, info: str) -> str:
    return f"````{info}\n{text.rstrip()}\n````"


def _from_run(path: Path) -> str:
    """A version or trial folder as the reviewer finds it: from the run folder's candidates/ on."""
    parts = path.parts
    return Path(*parts[parts.index("candidates") :]).as_posix() if "candidates" in parts else str(path)


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counter.most_common())


def _rate(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.2f}"
