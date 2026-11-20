"""S5 critic: an expert review of the built task before any panel solves it.

PLAN §2 (the task-design checklist, the GeneBench-Pro finding types), §3 S5; docs/pipeline.md §3 row S5.

One `critic` call (prompts/critic.md, `Context.ask_json` into `Review`) sees what a reviewer needs and the
solver never does: tests/question.md, the rubric (core and criteria), the family's answer contract (the
`## F<n>` section of prompts/architect.md) with the recipe's core spec, the gold with its derivation steps
(licences, DPs and their wrong alternatives) and K-premises, V3's fork-test result for each DP (read from
this version's gates.json), every fact of the paper with its quote and its role in this task (target,
withheld, revealed, unused), the architect's notes, S6's strongest alternative (attack.json), and the
history: for every earlier version, the gate it failed with that gate's summary and feedback (for S5, its
blocker and major issues with the fixes they prescribed). It reviews against LifeSciBench's four
categories — question–rubric consistency, scientific ambition, fact check, formatting — and PLAN §2's
checklist, and returns:

    checklist      pass/fail with evidence for minimal viable prompt, threshold robustness, decision
                   point, literature defensible, controlled evidence
    issues         each with a category, a GeneBench-Pro finding type, a severity (blocker / major /
                   minor), where it is, what is wrong, the fix and, for a major, whether it reverses a fix
                   an earlier review asked for
    gold_vs_facts  "consistent", or "contradicted" with the fact that contradicts the gold
    unworkable     whether some blocker or major has no workable fix: every fix would reveal T (or a fact
                   that gives it away), assert an unsupported clause, remove a DP or break the contract
    stem           the stem check: per DP, the exact Question text that (a) names what the DP decides or
                   (b) settles it with general biology alone, or "" when there is none

Pass: no blocker or major issue, and the gold is consistent with the facts. The feedback lists every issue,
blocker and major first, with its fix. Fatal (no revision): a blocker or major "conflicting evidence in
source", a gold the facts contradict — no revision of the question can change what the paper says — or an
unworkable verdict on a review that has a blocker or major issue (summary "unworkable: <reason>"); an
unworkable verdict with no blocker or major issue changes nothing.

The stem check (`stem_entries`). Code keeps a stem entry only when its step is a DP, its quote has at least
`MIN_QUOTE_WORDS` words with that many in one of its pieces, is found in the Question (`build.stem_prose`;
matched word by word, so backticks, emphasis, punctuation, case and Greek letters do not matter, and an
ellipsis joins fragments found in order), is not made of the contract's fixed request alone (inside one of
its texts, or running from one into the next), does not sit in a sentence that defines an answer key or
lists the allowed values, says which part it falls under, for (b) is not also stated in the Background,
and does not repeat an earlier entry for its step and part. The result always records the kept entries
(`details.stem`), the dropped ones each with its `reason` (`details.stem_dropped`) and the DP steps that
got no entry (`details.stem_missing`); S5 results written before the check have none of these keys, so
every reader uses `.get`. An entry's `part` is read whatever its case, spaces and parentheses ("(A)" is
"a"); any other off-schema entry makes the reply an invalid `Review`, like any other field.

By default that is all: the entries change neither the verdict nor the feedback. With config
`stages.critic.stem_blocking` on, in F5 and F7 only (`STEM_FAMILIES`), each kept part-(a) entry becomes a
major `stem_names_decision` issue with a standard fix (`STEM_FIX`), so it fails the review — at most once
per candidate: after an S5 result that failed on the stem check alone (`details.stem_forced`), a later
version's kept entries are minor issues and S5's own verdict stands. That one failure uses a revision like
any other S5 failure — `run` does not look at the revisions left — so when it falls on the last version the
loop allows (`candidate.max_revisions` + 1) the candidate is dropped. A stem issue is never fatal: fatal
and `unworkable` are computed from the critic's own blocker and major issues only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from p2c_task_re.context import Context, fill, load_prompt
from p2c_task_re.grading import grade
from p2c_task_re.records import Candidate, GateResult, Recipe
from p2c_task_re.stages import build
from p2c_task_re.stages.adversary import read_attack
from p2c_task_re.stages.architect import PROMPT as ARCHITECT_PROMPT
from p2c_task_re.text import normalize

PROMPT = Path(__file__).parent / "prompts" / "critic.md"
SEVERITIES = ("blocker", "major", "minor")
FAILING = ("blocker", "major")

Category = Literal["question_rubric_consistency", "scientific_ambition", "fact_check", "formatting"]
Finding = Literal[
    "underspecified_estimand",
    "underspecified_prompt",
    "alternate_defensible_answer_failing",
    "gold_derivation_error",
    "target_not_recoverable",
    "conflicting_evidence_in_source",
    "contrived_setup",
]
STRICT = ConfigDict(extra="forbid")

# --- the stem check (`stem_entries`, `stem_issue`)
STEM_FINDING = "stem_names_decision"  # code's own finding type; the critic cannot file it (not a `Finding`)
STEM_FAMILIES = frozenset(build.FIXED_REQUEST)  # where a kept entry may fail the review: F5 and F7
STEM_BLOCKING_PART = "a"  # only text that names what a DP decides blocks; (b), a gloss, is recorded
MIN_QUOTE_WORDS = 3
WORD = re.compile(r"[^\W_]+")  # a quote is compared word by word: letters and digits, nothing else
ELLIPSIS = re.compile(r"\[?\s*(?:\.{3,}|…)\s*\]?")  # joins the fragments of a shortened quote
# The F5 Question's frame around its phenomenon (build.FIXED_REQUEST's comment gives the whole shape).
F5_FRAME = ("State the primary mechanism by which", "in one sentence")
REQUEST_LEAD_WORDS = 3  # "and give the", before an enum family's closed request ("reasoning that ...")
ALLOWED_VALUE_KEYS = ("classes", "values", "options")  # the core fields that list what an answer may say
STEM_FIX = (
    "delete that text, or reword it so that it names nothing the decision point decides (not its axis, its "
    "candidates or the kind of conclusion): the Question holds only the estimand and the contract's fixed "
    "request ({request!r}); {no_move}."
)
STEM_HISTORY = "raised by code from the review's stem entries"
STEM_SPENT = "; an earlier version already failed on the stem check, so this one does not block"


class Check(BaseModel):
    model_config = STRICT

    passed: bool
    evidence: str


class Checklist(BaseModel):
    """PLAN §2's principles not enforced by a gate of their own, each logged pass/fail with evidence."""

    model_config = STRICT

    minimal_viable_prompt: Check
    threshold_robustness: Check
    decision_point: Check
    literature_defensible: Check
    controlled_evidence: Check


class Issue(BaseModel):
    model_config = STRICT

    category: Category
    finding: Finding
    severity: Literal["blocker", "major", "minor"]
    location: str
    problem: str
    fix: str
    history: str  # a major: reverses no earlier fix, or which one and why it must; "" otherwise


class GoldCheck(BaseModel):
    model_config = STRICT

    verdict: Literal["consistent", "contradicted"]
    evidence: str


class Unworkable(BaseModel):
    """Whether some blocker or major has no workable fix (prompts/critic.md, "Unworkable")."""

    model_config = STRICT

    verdict: bool
    reason: str


class StemClause(BaseModel):
    """One stem-check entry (prompts/critic.md, "The stem check"): the Question text that hands the solver
    DP `step`, quoted exactly; `quote` is "" when the Question holds none for that step."""

    model_config = STRICT

    step: int
    part: Literal["a", "b", ""]  # a: names what the DP decides; b: settles it with general biology alone
    quote: str
    why: str

    @field_validator("part", mode="before")
    @classmethod
    def _plain_part(cls, value: Any) -> Any:
        """The part as the Literal spells it: null is "", and "A", "(a)" and " a " are "a"."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip().casefold().removeprefix("(").removesuffix(")").strip()
        return value


class Review(BaseModel):
    """The critic's reply."""

    model_config = STRICT

    checklist: Checklist
    issues: list[Issue]
    gold_vs_facts: GoldCheck
    unworkable: Unworkable
    stem: list[StemClause]


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Review one candidate version (docs/pipeline.md §3 row S5)."""
    recipe = cand.recipe
    prompts = load_prompt(PROMPT)
    rubric = json.loads((cand.dir / "tests" / "rubric.json").read_text(encoding="utf-8"))
    attack = read_attack(cand.dir)
    user = fill(
        prompts["user"],
        QUESTION=(cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip(),
        RUBRIC=_json({key: value for key, value in rubric.items() if key != "task_id"}),
        CONTRACT=contract(recipe),
        GOLD=_json({"answer": recipe.gold_answer, "rationale": recipe.gold_rationale}),
        STEPS=_json([step.model_dump() for step in recipe.steps]),
        K_PREMISES=_json([k.model_dump() for k in recipe.k_premises]),
        FORKS=fork_lines(cand.dir),
        FACTS=fact_lines(cand),
        NOTES=recipe.notes.strip() or "(none)",
        ALT=_json(attack.alt_answer | {"derivation": attack.alt_derivation}),
        HISTORY=history(cand),
    )
    tag = f"{cand.tag}/S5"
    review, _ = ctx.ask_json("critic", system=prompts["system"], user=user, model=Review, tag=tag)

    kept, dropped, missing = stem_entries(recipe, review.stem)
    own = [issue.model_dump() for issue in review.issues]
    stem_issues: list[dict[str, Any]] = []
    if ctx.cfg.stages.critic.stem_blocking and recipe.family in STEM_FAMILIES:
        severity = "minor" if stem_forced_before(cand) else "major"
        stem_issues = [
            stem_issue(recipe, entry, severity) for entry in kept if entry["part"] == STEM_BLOCKING_PART
        ]
    # A stable sort: within a severity the critic's own issues come before the stem check's.
    issues = sorted(own + stem_issues, key=lambda issue: SEVERITIES.index(issue["severity"]))
    failing = [issue for issue in issues if issue["severity"] in FAILING]
    # Fatal and unworkable rest on the critic's own blocker and major issues: a stem issue is never fatal.
    own_failing = [issue for issue in own if issue["severity"] in FAILING]
    contradicted = review.gold_vs_facts.verdict == "contradicted"
    conflicting = any(issue["finding"] == "conflicting_evidence_in_source" for issue in own_failing)
    unworkable = review.unworkable.verdict and bool(own_failing)
    counts = ", ".join(f"{sum(i['severity'] == s for i in issues)} {s}" for s in SEVERITIES)
    details = {
        "issues": issues,
        "checklist": review.checklist.model_dump(),
        "gold_vs_facts": review.gold_vs_facts.model_dump(),
        "unworkable": review.unworkable.model_dump(),
        "stem": kept,
        "stem_dropped": dropped,
        "stem_missing": missing,
        "stem_forced": bool(failing) and not own_failing and not contradicted,
    }
    cost = ctx.ledger.spent(tag=tag)
    if not failing and not contradicted:
        return GateResult(
            gate="S5",
            passed=True,
            summary=f"no blocker or major issue ({counts})",
            details=details,
            cost_usd=cost,
        )

    lines = [f"- {issue_line(issue)}" for issue in issues]
    if contradicted:
        lines.insert(
            0, f"- [blocker] the gold is contradicted by the paper's facts: {review.gold_vs_facts.evidence}"
        )
    if unworkable:
        lines.insert(0, f"- [unworkable] no revision from these facts can fix it: {review.unworkable.reason}")
        summary = f"unworkable: {review.unworkable.reason}"
    else:
        first = "the gold is contradicted by the facts" if contradicted else issue_line(failing[0])
        summary = f"{counts}; first: {first}"
    return GateResult(
        gate="S5",
        passed=False,
        summary=summary[:300],
        feedback="S5 critic review (fix blocker and major issues; minor ones are optional):\n"
        + "\n".join(lines),
        fatal=contradicted or conflicting or unworkable,
        details=details,
        cost_usd=cost,
    )


# ----------------------------------------------------------------------------------- the stem check


def stem_entries(
    recipe: Recipe, stem: list[StemClause]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """The critic's stem entries as (kept, dropped, missing) (docs/pipeline.md §3 row S5).

    An entry with an empty quote says the Question holds no such text for that DP and goes nowhere. Every
    other entry is kept, or dropped with the `reason` of the first guard it fails (`_drop_reason`, then the
    repeat guard: the same step, part and words as an entry already kept); `missing` lists the DP steps the
    reply gave no entry at all, so an empty `stem` does not skip the check unseen."""
    question = _Question(recipe)
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()  # (step, part, the quote's words)
    for clause in stem:
        if not clause.quote.strip():
            continue
        words = " ".join(word for fragment in _fragments(clause.quote) for word in fragment)
        key = (clause.step, clause.part, words)
        reason = _drop_reason(question, clause)
        if reason is None and key in seen:
            reason = "it repeats an earlier entry for this step"
        if reason is None:
            seen.add(key)
            kept.append(clause.model_dump())
        else:
            dropped.append(clause.model_dump() | {"reason": reason})
    answered = {clause.step for clause in stem}
    return kept, dropped, [n for n in question.dps if n not in answered]


class _Question:
    """What `_drop_reason` reads of one recipe: the DP steps, the Question's words (all of them, and with
    the sentences that define an answer key or list the allowed values blanked, and with everything but
    the fixed request blanked), the fixed request's texts and the Background's words."""

    def __init__(self, recipe: Recipe) -> None:
        sentences = build.stem_sentences(build.stem_prose(recipe.question, recipe.core))
        self.dps = [step.n for step in recipe.steps if step.is_dp]
        self.words: list[str] = []
        self.open: list[str | None] = []  # None for each word of a sentence that defines the answer
        for sentence in sentences:
            words = _words(sentence)
            self.words += words
            self.open += [None] * len(words) if _defines_answer(sentence, recipe.core) else words
        self.fixed = [_words(text) for text in fixed_texts(recipe, sentences)]
        # None for each word that no occurrence of a fixed text covers
        self.request = _covered(self.words, self.fixed)
        self.background = _words(build.render_background(recipe))


def _drop_reason(question: _Question, clause: StemClause) -> str | None:
    """Why code does not keep a stem entry, or None when it does. The guards, in order: the step is a DP;
    the quote has `MIN_QUOTE_WORDS` words; one of its pieces has that many (single words joined by ellipses
    locate nothing); it is in the Question; it is not part of the fixed request (every fragment inside one
    fixed text, or the whole quote on Question words the fixed texts cover, so a run from one fixed text
    into the next is exempt too); it lies outside every sentence that defines an answer key or lists the
    allowed values; the entry says which part it falls under; a part-(b) quote is not also stated in the
    Background."""
    fragments = _fragments(clause.quote)
    if clause.step not in question.dps:
        return f"step {clause.step} is not a decision point"
    if _word_count(clause.quote) < MIN_QUOTE_WORDS:
        return f"the quote has fewer than {MIN_QUOTE_WORDS} words"
    if max(_word_count(piece) for piece in ELLIPSIS.split(clause.quote)) < MIN_QUOTE_WORDS:
        return "the quote's pieces are too short to locate"
    if not _holds(question.words, fragments):
        return "the quote is not in the Question"
    in_one_text = all(any(_holds(text, [fragment]) for text in question.fixed) for fragment in fragments)
    if in_one_text or _holds(question.request, fragments):
        return "the quote is part of the contract's fixed request"
    if not _holds(question.open, fragments):
        return "the quote sits in a sentence that defines an answer key or lists the allowed values"
    if not clause.part:
        return "the entry does not say which part, a or b, the quote falls under"
    if clause.part == "b" and _holds(question.background, fragments):
        return "a Background premise states it too"
    return None


def fixed_texts(recipe: Recipe, sentences: list[str]) -> list[str]:
    """Every text of the Question that is the contract's fixed request, never a stem finding: the family's
    reasoning request (`build.reasoning_ask`); in F5 and F7 the whole fixed tail (`build.FIXED_REQUEST`) and
    F5's frame around the phenomenon; in the other families each closed request as the Question words it
    (`build.CLOSED_ASK`, with the "and give the" before it)."""
    family = recipe.family
    texts = [build.REASONING_ASK[family], build.reasoning_ask(family, recipe.direction)]
    if family in build.FIXED_REQUEST:
        texts.append(build.FIXED_REQUEST[family])
        return texts + (list(F5_FRAME) if family == "F5" else [])
    for sentence in sentences:
        if closed := build.CLOSED_ASK.search(sentence.rstrip(". ")):
            lead = sentence[: closed.start()].split()[-REQUEST_LEAD_WORDS:]
            texts.append(" ".join([*lead, closed.group(0)]))
    return texts


def _defines_answer(sentence: str, core: dict[str, Any]) -> bool:
    """Does `sentence` hold a backticked answer key of the core, or name two or more of its allowed values?
    Such a sentence has to name arms, options and values, so a quote from it is never kept."""
    ids = {grade.fold(name) for name in build.core_ids(core)}
    if any(grade.fold(name) in ids for name in build.BACKTICKED.findall(sentence)):
        return True
    words = _words(sentence)
    values = {
        " ".join(_words(value))
        for key in ALLOWED_VALUE_KEYS
        if isinstance(core.get(key), list)
        for value in core[key]
        if isinstance(value, str)
    }
    return sum(bool(value) and _holds(words, [value.split()]) for value in values) >= 2


def _words(text: str) -> list[str]:
    """`text` as the words a quote is matched on: normalized (`text.normalize`), Greek letters written in
    Latin (`build.GREEK`: α → a), case-folded, and split at everything that is not a letter or digit — so
    backticks, emphasis marks, punctuation and hyphens never decide a match."""
    return WORD.findall(normalize(text).translate(build.GREEK).casefold())


def _fragments(quote: str) -> list[list[str]]:
    """The quote's fragments, each as words: one, or the pieces an ellipsis separates."""
    return [words for part in ELLIPSIS.split(quote) if (words := _words(part))]


def _word_count(quote: str) -> int:
    """The quote's length as a reader counts it: space-separated words ("T-cell" is one), ellipses apart."""
    return sum(WORD.search(word) is not None for part in ELLIPSIS.split(quote) for word in part.split())


def _covered(words: list[str], texts: list[list[str]]) -> list[str | None]:
    """`words` with None at every position that no occurrence of one of `texts` covers."""
    covered = [False] * len(words)
    for text in texts:
        size = len(text)
        for at in range(len(words) - size + 1 if size else 0):
            if words[at : at + size] == text:
                covered[at : at + size] = [True] * size
    return [word if on else None for word, on in zip(words, covered, strict=True)]


def _holds(words: list[str] | list[str | None], fragments: list[list[str]]) -> bool:
    """Do `fragments` occur in `words`, each as a run of whole words, in order and without overlap?"""
    start = 0
    for fragment in fragments:
        size = len(fragment)
        at = next((i for i in range(start, len(words) - size + 1) if words[i : i + size] == fragment), None)
        if at is None:
            return False
        start = at + size
    return True


def stem_issue(recipe: Recipe, entry: dict[str, Any], severity: str) -> dict[str, Any]:
    """A kept part-(a) entry as an issue (the shape of an `Issue` dump): the same finding, fix and severity
    for every such entry, whatever the critic would have chosen."""
    why = entry["why"].strip() or "it hands the solver that step's axis"
    request = build.FIXED_REQUEST.get(recipe.family) or build.reasoning_ask(recipe.family, recipe.direction)
    return {
        "category": "scientific_ambition",
        "finding": STEM_FINDING,
        "severity": severity,
        "location": "Question",
        "problem": (
            f"the Question text {entry['quote']!r} names what decision point step {entry['step']} decides: "
            + (why if why.endswith((".", "!", "?")) else f"{why}.")
        ),
        "fix": STEM_FIX.format(request=request, no_move=build.NO_MOVE),
        "history": STEM_HISTORY + ("" if severity in FAILING else STEM_SPENT),
    }


def stem_forced_before(cand: Candidate) -> bool:
    """Has an earlier version of this candidate failed S5 on the stem check alone? One such failure is all
    a candidate spends on it."""
    return any(
        result.gate == "S5" and bool(result.details.get("stem_forced"))
        for version in range(1, cand.version)
        for result in read_gates(cand.dir.parent / f"v{version}")
    )


# ------------------------------------------------------------------------------------- material


def contract(recipe: Recipe) -> str:
    """The family's answer contract as the architect was given it, then this recipe's core spec."""
    rules = load_prompt(ARCHITECT_PROMPT)[recipe.family]
    return f"{rules}\n\nThis question's core spec:\n\n```json\n{_json(recipe.core)}\n```"


def fork_lines(version_dir: Path) -> str:
    """One line per DP fork test V3 recorded in this version's gates.json."""
    v3 = next((result for result in read_gates(version_dir) if result.gate == "V3"), None)
    forks = v3.details.get("forks", []) if v3 else []
    if not forks:
        return "(no fork test recorded for this version)"
    return "\n".join(
        f"- step {fork['step']}: the claim was picked in {fork['picks']} of {fork['samples']} samples: "
        + ("passed" if fork["passed"] else "failed")
        for fork in forks
    )


def history(cand: Candidate) -> str:
    """What each earlier version of this candidate failed on, oldest first."""
    blocks = []
    for version in range(1, cand.version):
        failed = [result for result in read_gates(cand.dir.parent / f"v{version}") if not result.passed]
        if failed:
            blocks.append(_history_block(version, failed[-1]))
    if blocks:
        return "\n\n".join(blocks)
    return "(first version)" if cand.version == 1 else "(no gate results recorded for earlier versions)"


def _history_block(version: int, result: GateResult) -> str:
    head = f"## v{version}: failed {result.gate} ({result.summary})"
    if result.gate == "S5":
        failing = [issue for issue in result.details.get("issues", []) if issue["severity"] in FAILING]
        if failing:
            body = "\n".join(f"- {issue_line(issue)}" for issue in failing)
            return f"{head}\nThe blocker and major issues it raised, with the fixes it asked for:\n{body}"
    return f"{head}\n{(result.feedback or '(no feedback)').strip()}"


def read_gates(version_dir: Path) -> list[GateResult]:
    """A version's gates.json, in run order ([] before any gate has run)."""
    path = version_dir / "gates.json"
    if not path.exists():
        return []
    return [GateResult.model_validate(result) for result in json.loads(path.read_text(encoding="utf-8"))]


def fact_lines(cand: Candidate) -> str:
    """One JSON object per fact of the paper, with its role in this task and its verbatim quote."""
    roles = fact_roles(cand.recipe)
    lines = []
    for fact in cand.facts.facts:
        entry = {"fact_id": fact.fact_id, "role": roles.get(fact.fact_id, "unused")}
        entry |= fact.model_dump(include={"kind", "section", "reported", "statement", "quote"})
        lines.append(json.dumps(entry, ensure_ascii=False))
    return "\n".join(lines)


def fact_roles(recipe: Recipe) -> dict[str, str]:
    """fact_id → target | withheld | revealed (facts the recipe does not name are unused)."""
    roles = dict.fromkeys(recipe.revealed_fact_ids(), "revealed")
    roles |= dict.fromkeys(recipe.withheld_fact_ids, "withheld")
    roles |= dict.fromkeys(recipe.target_fact_ids, "target")
    return roles


def issue_line(issue: dict[str, Any]) -> str:
    """One issue as the feedback shows it (an `Issue` dump, or one read back from an earlier gates.json)."""
    return (
        f"[{issue['severity']}] {issue['finding']} ({issue['category']}) at {issue['location']}: "
        f"{issue['problem']} Fix: {issue['fix']}"
    )


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)
