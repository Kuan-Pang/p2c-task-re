"""V5 grader separation (PLAN §5 judge validation, §6 V5; docs/pipeline.md §3 row V5).

`run(ctx, cand)` grades every fixed answer S6 wrote to attack.json through the real grader
(`evaluate.grade_answer`, with the gating judge samples), one trial folder per case,
separation/<case name>/{answer.json, grading.json, reward.json}, and checks each case against its rule:

    must_pass      passes, and s ≥ tau + must_pass_margin
    must_fail      s ≤ tau − must_fail_margin, and s_core ≤ max(0.2, floor − 0.2) (`core_bar`)
    must_not_pass  does not pass, and s_judge ≤ must_not_pass_judge; in F1–F5 an answer-only case (its
                   rationale is empty: S6's code-built `no_rationale`) must also earn no judge points.
                   When the grader's status for that case is not "ok" (a contradiction zeroes every
                   verdict) the case still holds, and its rule and the summary say it was not measured

`s` is compared at two decimals, as the feedback prints it (yield plan B6: a must-fail s of 0.4513 is
0.45, which holds a 0.45 bar). `floor` is the family's chance floor, from the rubric's core
(`chance_floor`). The gate passes when every case holds its rule; the feedback names each case that broke
it, with s / s_core / s_judge and the criteria that decided it (for a must-pass case the criteria it
missed, otherwise the ones it was credited with, quoting the judge's evidence), so the architect can
tighten or loosen exactly those. For an answer-only case it names each criterion paid from the answer
fields alone, with its points, the judge's quote and the answer field the quote lies in, and the points
that keep the rubric within the cap once those criteria are rewritten or zeroed (`build.points_advice`).

Record only: `details.core_pairs` holds, per pair of `core: true` criteria (F5, F7), how often the graded
cases credited both, how often from the same quote, and how often one without the other (`core_pairs`).
The gate never fails on it; the review page calls `core_pairs` over every stored grading of the version.

`grade_fixed` — one fixed answer graded in a trial folder — is also V2's gold check (gates/wellposed.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from p2c_task_re import evaluate, llm
from p2c_task_re.config import V5Gate
from p2c_task_re.context import Context, StageError
from p2c_task_re.evaluate import JudgeConfig
from p2c_task_re.grading.grade import GradingError, fold
from p2c_task_re.records import AnswerCase, Attack, Candidate, GateResult, Recipe
from p2c_task_re.stages import build

EVIDENCE_WORDS = 20  # how much of a judge's evidence quote the feedback repeats
# The families whose answer-only case may earn no judge points: the core scores every answer field they
# define. F6's `state` is graded by a judge criterion and F7's answer is the experiment text itself, so an
# empty rationale leaves them creditable content; they keep the must_not_pass_judge bar.
ANSWER_ONLY_FAMILIES = ("F1", "F2", "F3", "F4", "F5")
# What an answer-only case's rule and the gate's summary say when the grader's status was not "ok" (a
# contradiction sets every verdict to "no"): the case holds, yet nothing was learned about the criteria.
NOT_MEASURED = "not measured"
# `core_pairs` (record only) flags two core criteria as one claim scored twice when at least
# CORE_PAIR_MIN_BOTH ok gradings credit both, at least CORE_PAIR_SAME_QUOTE_PERCENT of those from one quote,
# and one of the two is never credited without the other.
CORE_PAIR_MIN_BOTH = 10
CORE_PAIR_SAME_QUOTE_PERCENT = 80


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Grade every S6 answer and check it against its kind's rule (docs/pipeline.md §3 row V5)."""
    attack = Attack.model_validate_json((cand.dir / "attack.json").read_text(encoding="utf-8"))
    names = [case.name for case in attack.cases]
    if len(set(names)) != len(names):
        raise ValueError(f"{cand.tag}: attack.json has two cases with the same name: {names}")
    rubric = json.loads((cand.dir / "tests" / "rubric.json").read_text(encoding="utf-8"))
    floor = chance_floor(rubric["core"])
    judging = ctx.judging(samples=ctx.cfg.stages.gates.judge_samples)
    tag = f"{cand.tag}/V5"

    cases, gradings, unmeasured = [], [], []
    for case in attack.cases:
        trial = cand.dir / "separation" / case.name
        grading = grade_fixed(ctx, cand.dir, trial, case.answer, judging=judging, tag=f"{tag}/{case.name}")
        answer_only = earns_no_judge_points(rubric["family"], case)
        held, rule = holds(
            case.kind,
            grading,
            tau=rubric["tau"],
            floor=floor,
            v5=ctx.cfg.stages.gates.v5,
            answer_only=answer_only,
        )
        if answer_only and case.kind == "must_not_pass" and grading["status"] != "ok":
            # The grader zeroed every verdict, so "no judge points" says nothing about the criteria.
            status = grading["status"]
            rule += f"; {NOT_MEASURED}: the grader's status was {status!r}, which credits no criterion"
            unmeasured.append(f"{case.name} ({status})")
        cases.append(_case_record(case, grading, held, rule))
        gradings.append(grading)

    broken = [entry for entry in cases if not entry["held"]]
    cost = sum(ctx.ledger.spent(tag=f"{tag}/{name}") for name in names)
    details = {
        "floor": round(floor, 4),
        "cases": cases,
        "by_kind": _by_kind(cases),
        "core_pairs": core_pairs(gradings),  # record only: the gate does not fail on it
    }
    if not broken:
        summary = _summary(cases)
        if unmeasured:
            summary += f"; answer-only rule {NOT_MEASURED}: {', '.join(unmeasured)}"
        return GateResult(gate="V5", passed=True, summary=summary, details=details, cost_usd=cost)
    return GateResult(
        gate="V5",
        passed=False,
        summary=f"{len(broken)} of {len(cases)} cases break their rule: "
        + ", ".join(entry["name"] for entry in broken),
        feedback=_feedback(broken, rubric, cand.recipe),
        details=details,
        cost_usd=cost,
    )


def chance_floor(core: dict[str, Any]) -> float:
    """The family's chance floor for s_core (PLAN §5): F1 1/len(classes) (1/3 for up/down/unchanged),
    F2/F6 1/len(values), F3 0.5, F4 1/len(options), F5/F7 0."""
    kind = core["type"]
    if kind == "marker_directions":
        return 1 / len(core["classes"])
    if kind == "arm_enum":
        return 1 / len(core["values"])
    if kind == "ranking":
        return 0.5
    if kind == "choice":
        return 1 / len(core["options"])
    return 0.0  # judged (F5, F7)


def core_bar(floor: float) -> float:
    """The highest s_core a must-fail answer may keep: max(0.2, floor − 0.2) (PLAN §6 V5). S6 holds its
    code-built constant answer to the same bar (stages/adversary.py)."""
    return round(max(0.2, floor - 0.2), 6)


def holds(
    kind: str,
    grading: dict[str, Any],
    *,
    tau: float,
    floor: float,
    v5: V5Gate,
    answer_only: bool = False,
) -> tuple[bool, str]:
    """Whether one graded case keeps its kind's rule, and the rule in words. Bars are rounded like the
    grader's scores, so 0.7 + 0.05 is 0.75 and not 0.7499…, and `s` is compared at two decimals, as the
    feedback prints it (yield plan B6).

    `answer_only` marks a must-not-pass case with an empty rationale in a family of ANSWER_ONLY_FAMILIES:
    every quote the judge credited lies in the answer fields, which the core already scores, so the case
    holds only when no criterion with points is credited (s_judge is awarded / total, so it is 0 exactly
    then)."""
    s, s_core, s_judge = round(grading["s"], 2), grading["s_core"], grading["s_judge"]
    if kind == "must_pass":
        bar = round(tau + v5.must_pass_margin, 6)
        return bool(grading["passed"]) and s >= bar, f"passes with s ≥ {bar:.2f}"
    if kind == "must_fail":
        bar, core = round(tau - v5.must_fail_margin, 6), core_bar(floor)
        return s <= bar and s_core <= core, f"s ≤ {bar:.2f} and s_core ≤ {core:.2f}"
    if kind == "must_not_pass":
        if answer_only:
            rule = "does not pass and earns no judge points (its rationale is empty)"
            return not grading["passed"] and s_judge == 0, rule
        bar = round(v5.must_not_pass_judge, 6)
        return not grading["passed"] and s_judge <= bar, f"does not pass and s_judge ≤ {bar:.2f}"
    raise ValueError(f"unknown answer case kind {kind!r}")


def is_answer_only(case: AnswerCase) -> bool:
    """Whether the case answers with no rationale (S6's code-built `no_rationale`): whatever the judge
    credits, it quotes from the answer fields."""
    return not str(case.answer.get("rationale") or "").strip()


def earns_no_judge_points(family: str, case: AnswerCase) -> bool:
    """Whether `case` is held to the answer-only rule (`holds(answer_only=True)`): it has no rationale and
    its family is one whose answer fields the core scores in full (ANSWER_ONLY_FAMILIES)."""
    return family in ANSWER_ONLY_FAMILIES and is_answer_only(case)


def core_pairs(
    gradings: list[dict[str, Any]],
    *,
    min_both: int = CORE_PAIR_MIN_BOTH,
    same_quote_percent: int = CORE_PAIR_SAME_QUOTE_PERCENT,
) -> list[dict[str, Any]]:
    """Per pair of `core: true` criteria, how the graded answers in `gradings` (grading.json contents)
    tell them apart: are two core criteria one claim scored twice? (F5 and F7; no other family has a
    judged core, so the list is empty for them.)

    Only gradings with status "ok" count (a contradiction zeroes every verdict). One record per pair, in
    rubric order:

        pair        [a, b]
        graded      ok gradings that judged both
        both        those crediting both
        same_quote  those of `both` in which a counted yes-quote for one equals or contains one for the
                    other (`grade.fold` comparison)
        only        {a: gradings crediting a and not b, b: those crediting b and not a}
        separated   their sum
        quote       the first shared quote, cut to EVIDENCE_WORDS words ("" when there is none)
        flagged     both ≥ `min_both`, same_quote at least `same_quote_percent` of both, and at least one
                    of the two never credited without the other

    The last condition is "never separated" read one way: a criterion that implies the other (the complete
    chain and its first link) is credited alone by a partial answer now and then, yet whoever earns the
    stronger one is paid twice. `separated` is there for a reader who wants neither credited alone.

    Record only: V5 stores it over its own cases, which are too few to flag anything, and the review page
    calls it over every stored grading of a version (V5 cases, V2 gold, V2 panel, D)."""
    ok = [{c["id"]: c for c in grading["criteria"]} for grading in gradings if grading.get("status") == "ok"]
    cores = list(dict.fromkeys(c["id"] for criteria in ok for c in criteria.values() if c.get("core")))
    pairs = []
    for index, a in enumerate(cores):
        for b in cores[index + 1 :]:
            seen = [(criteria[a], criteria[b]) for criteria in ok if a in criteria and b in criteria]
            both = [(x, y) for x, y in seen if x["verdict"] == "yes" and y["verdict"] == "yes"]
            shared = [quote for quote in (_shared_quote(x, y) for x, y in both) if quote]
            only_a = sum(x["verdict"] == "yes" and y["verdict"] != "yes" for x, y in seen)
            only_b = sum(y["verdict"] == "yes" and x["verdict"] != "yes" for x, y in seen)
            pairs.append(
                {
                    "pair": [a, b],
                    "graded": len(seen),
                    "both": len(both),
                    "same_quote": len(shared),
                    "only": {a: only_a, b: only_b},
                    "separated": only_a + only_b,
                    "quote": _cut(shared[0]) if shared else "",
                    "flagged": len(both) >= min_both
                    and len(shared) * 100 >= same_quote_percent * len(both)
                    and min(only_a, only_b) == 0,
                }
            )
    return pairs


def _yes_quotes(criterion: dict[str, Any]) -> list[str]:
    """The evidence quotes of a criterion's counted yes-votes."""
    return [
        vote["evidence"]
        for vote in criterion.get("votes", [])
        if vote.get("valid") and vote.get("verdict") == "yes" and vote.get("evidence")
    ]


def _shared_quote(a: dict[str, Any], b: dict[str, Any]) -> str:
    """The quote two credited criteria share: the shorter of the first two counted yes-quotes, one per
    criterion, of which one equals or contains the other after folding; "" when none do."""
    for x in _yes_quotes(a):
        for y in _yes_quotes(b):
            if fold(x) and fold(y) and (fold(x) in fold(y) or fold(y) in fold(x)):
                return min(x, y, key=lambda quote: len(fold(quote)))
    return ""


def answer_field(quote: str, answer: dict[str, Any]) -> str | None:
    """The answer field a judge's quote lies in, as the judge was shown it (the answer as indented JSON,
    before the rationale: `grade.build_response_text`); None when the quote lies in no single field."""
    wanted = fold(quote).rstrip(", ")
    if not wanted:
        return None
    for name, value in answer.items():
        if wanted in fold(json.dumps({name: value}, indent=2, ensure_ascii=False)):
            return name
    return None


def grade_fixed(
    ctx: Context,
    task_dir: Path,
    trial_dir: Path,
    envelope: dict[str, Any],
    *,
    judging: JudgeConfig,
    tag: str,
) -> dict[str, Any]:
    """Grade one fixed answer envelope in `trial_dir` with `evaluate.grade_answer`; returns grading.json.

    A finished grading of the same answer already in the folder is read back instead (resume). A judge
    that never gave a usable verdict is not a verdict on the task: StageError (docs/pipeline.md §2), or
    llm.LLMError when its last attempt failed on the API call (`api_failure`), so the candidate is left
    for a resume instead of dropped."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    answer = json.dumps(envelope, indent=2, ensure_ascii=False) + "\n"
    path = trial_dir / "answer.json"
    same_answer = path.exists() and path.read_text(encoding="utf-8") == answer
    if same_answer and (stored := evaluate.finished_grading(trial_dir)) is not None:
        return stored
    path.write_text(answer, encoding="utf-8")
    try:
        return evaluate.grade_answer(task_dir, trial_dir, judging=judging, ledger=ctx.ledger, tag=tag)
    except GradingError as exc:
        if api_failure(str(exc)):
            raise llm.LLMError(f"{tag}: the judge call failed: {exc}") from exc
        raise StageError(f"{tag}: the judge gave no usable verdict: {exc}") from exc


def api_failure(error: str) -> bool:
    """Whether a trial's error.txt or a GradingError's message is an API failure rather than a verdict: the
    solver's call failed (llm.LLMError), or the judge's last attempt did (grade.py records a call that
    raised as "error: …"; a refusal or an unparseable reply is not one)."""
    return error.startswith("LLMError") or "last failure: error:" in error


# ------------------------------------------------------------------------------------------ report


def _case_record(case: AnswerCase, grading: dict[str, Any], held: bool, rule: str) -> dict[str, Any]:
    """One case's line in details. Credited / not credited count only the criteria that score: a 0-point
    notice item decides nothing. `paid` is the credited criteria that earn judge points (non-core, points
    above 0). `answer_only` says the case has no rationale, whatever its family; `paid_from` then names
    the answer field each paid criterion's quote lies in ("" when it lies in no single field). A gates.json
    written before these keys existed lacks them: read them with .get."""
    scoring = [c for c in grading["criteria"] if c["points"] > 0 or c.get("core")]
    credited = [c["id"] for c in scoring if c["verdict"] == "yes"]
    paid = [c for c in scoring if c["id"] in credited and not c.get("core") and c["points"] > 0]
    bare = is_answer_only(case)
    fields = case.answer.get("answer")
    fields = fields if isinstance(fields, dict) else {}
    return {
        "name": case.name,
        "kind": case.kind,
        "note": case.note,
        "held": held,
        "rule": rule,
        "s": grading["s"],
        "s_core": grading["s_core"],
        "s_judge": grading["s_judge"],
        "passed": grading["passed"],
        "status": grading["status"],
        "credited": credited,
        "not_credited": [c["id"] for c in scoring if c["id"] not in credited],
        "evidence": {c["id"]: _cut(_quote(c)) for c in scoring if c["id"] in credited},
        "answer_only": bare,
        "paid": [c["id"] for c in paid],
        "paid_from": {c["id"]: answer_field(_quote(c), fields) or "" for c in paid} if bare else {},
        "trial": f"separation/{case.name}",
    }


def _quote(criterion: dict[str, Any]) -> str:
    """The first counted yes-vote's evidence quote."""
    for vote in criterion.get("votes", []):
        if vote.get("verdict") == "yes" and vote.get("evidence"):
            return vote["evidence"]
    return ""


def _cut(quote: str) -> str:
    """A quote cut to EVIDENCE_WORDS words."""
    words = quote.split()
    return " ".join(words[:EVIDENCE_WORDS]) + (" …" if len(words) > EVIDENCE_WORDS else "")


def _by_kind(cases: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per kind, the score range: how far the must-pass answers sit from the others (PLAN §6 gaps)."""
    out: dict[str, dict[str, float]] = {}
    for entry in cases:
        scores = out.setdefault(entry["kind"], {"min_s": entry["s"], "max_s": entry["s"], "max_s_judge": 0.0})
        scores["min_s"] = min(scores["min_s"], entry["s"])
        scores["max_s"] = max(scores["max_s"], entry["s"])
        scores["max_s_judge"] = max(scores["max_s_judge"], entry["s_judge"])
    return out


def _summary(cases: list[dict[str, Any]]) -> str:
    kinds = _by_kind(cases)
    parts = [f"all {len(cases)} cases hold their rule"]
    if "must_pass" in kinds:
        parts.append(f"must-pass min s {kinds['must_pass']['min_s']:.2f}")
    if "must_fail" in kinds:
        parts.append(f"must-fail max s {kinds['must_fail']['max_s']:.2f}")
    if "must_not_pass" in kinds:
        parts.append(f"must-not-pass max s_judge {kinds['must_not_pass']['max_s_judge']:.2f}")
    return "; ".join(parts)


def _feedback(broken: list[dict[str, Any]], rubric: dict[str, Any], recipe: Recipe) -> str:
    """The broken cases, each with its scores, its rule and the criteria that decided it, then what to
    change. A must-not-pass case with no rationale lists the criteria paid from the answer fields alone
    (never the core criteria, which F5 and F7 credit there by design); the advice for those comes once,
    after the cases, with the points that fit the cap if they go to 0 (`build.points_advice`)."""
    criteria = {c["id"]: c for c in rubric["criteria"]}
    texts = {criterion_id: c["text"] for criterion_id, c in criteria.items()}
    lines = ["V5 separation: the rubric does not separate these fixed answers as it must."]
    paid: list[str] = []  # the criteria some answer-only case was paid for
    generic = False  # whether some case broke its rule another way
    for entry in broken:
        lines.append(
            f"- {entry['kind']} `{entry['name']}` ({entry['note']}): s {entry['s']:.2f}, s_core "
            f"{entry['s_core']:.2f}, s_judge {entry['s_judge']:.2f}; the rule is: {entry['rule']}."
        )
        if entry["status"] != "ok":
            lines.append(f"  The grader's status was {entry['status']!r}.")
        if entry["kind"] == "must_pass":
            generic = True
            for criterion_id in entry["not_credited"]:
                lines.append(f"  Not credited: {criterion_id} — {texts.get(criterion_id, '')}")
        elif entry["kind"] == "must_not_pass" and entry["answer_only"] and entry["paid"]:
            paid += [criterion_id for criterion_id in entry["paid"] if criterion_id not in paid]
            for criterion_id in entry["paid"]:
                quote, field = entry["evidence"].get(criterion_id), entry["paid_from"].get(criterion_id)
                where = f"answer field `{field}`" if field else "the answer fields"
                points = criteria[criterion_id]["points"]
                lines.append(
                    f"  Paid from the answer fields alone: {criterion_id} "
                    f"({points} point{'' if points == 1 else 's'}) — {texts[criterion_id]}"
                    + (f' (judge quoted: "{quote}", in {where})' if quote else "")
                )
        else:
            generic = True
            for criterion_id in entry["credited"]:
                quote = entry["evidence"].get(criterion_id)
                lines.append(
                    f"  Credited: {criterion_id} — {texts.get(criterion_id, '')}"
                    + (f' (judge quoted: "{quote}")' if quote else "")
                )
    if paid:
        lines += _answer_only_advice(paid, rubric, recipe)
    if generic:
        lines.append(
            "Tighten a criterion a wrong answer satisfies, loosen one a right answer misses, or move points "
            "so a wrong core cannot reach the bar."
        )
    return "\n".join(lines)


def _answer_only_advice(paid: list[str], rubric: dict[str, Any], recipe: Recipe) -> list[str]:
    """What to do about criteria an answer with no rationale was paid for: rewrite first, then 0 points
    with the points that still fit the cap, given once for all of them. When every criterion that carries
    judge points was paid, 0 points would leave none, so the second line says to rewrite each instead. F6
    and F7, whose answer fields hold content only the judge grades, are told to rewrite or to move points."""
    ids = ", ".join(paid)
    rewrite = (
        "so that only reasoning can meet it: it must name the observation used and the conclusion drawn "
        f'("{build.REASONED_FORM}"). Do not fix this by '
        "removing content from gold_answer: a solver's fuller answer would still earn the criterion."
    )
    if rubric["family"] not in ANSWER_ONLY_FAMILIES:
        return [
            f"An answer with no reasoning earned {ids} from the answer fields alone, and such an answer "
            f"may keep only a small share of the judge points. Rewrite each {rewrite}",
            "A criterion that grades a part of the answer itself cannot be rewritten that way: move points "
            "from it to the criteria that grade the reasoning.",
        ]
    first = (
        f"The core already scores the answer fields, so the judge points of {ids} pay for the same thing "
        f"twice. Rewrite each {rewrite}"
    )
    if all(c["id"] in paid for c in rubric["criteria"] if not c.get("core") and c["points"] > 0):
        return [
            first,
            "Every criterion that carries judge points was paid this way, so setting them to 0 points is "
            "not open: rewrite each as above.",
        ]
    return [
        first,
        "A criterion that only states an answer value or a part of the answer sentence has nothing to "
        f"rewrite: set it to 0 points; {build.points_advice(recipe, paid)}.",
    ]
