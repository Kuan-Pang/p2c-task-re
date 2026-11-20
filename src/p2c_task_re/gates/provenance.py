"""V1 provenance: the gold rests on verbatim Results or figure-legend text (PLAN §6 V1, §1 "reported").

docs/pipeline.md §3 row V1. Deterministic, no model call. For the candidate's recipe:

    every target fact is `reported`, and its quote is found in paper.txt inside a Results or
        figure-legend section — at the fact sheet's own offsets when they still hold the quote, else
        wherever `text.locate_quote` finds it first
    every criterion grounding with source "paper" is found in paper.txt (`text.locate_quote`)

The feedback names each quote that did not locate, or located outside Results and the figure legends.
"""

from __future__ import annotations

from p2c_task_re.context import Context
from p2c_task_re.data.jats import PaperText
from p2c_task_re.records import REPORTED_SECTIONS, Candidate, Fact, GateResult
from p2c_task_re.text import locate_quote, normalize, section_at


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Check the target facts and the rubric's paper quotes against paper.txt (docs/pipeline.md §3 V1)."""
    paper = PaperText.model_validate_json((cand.paper_dir / "paper.json").read_text(encoding="utf-8"))
    known = {fact.fact_id: fact for fact in cand.facts.facts}
    problems: list[str] = []
    targets: list[dict] = []
    groundings: list[dict] = []

    if not cand.recipe.target_fact_ids:
        problems.append("the recipe names no target fact: the gold must rest on a reported fact")
    for fact_id in cand.recipe.target_fact_ids:
        fact = known.get(fact_id)
        if fact is None:
            problems.append(f"target fact {fact_id} is not in the fact sheet")
            continue
        span = fact_span(paper.text, fact)
        section = section_at(paper.sections, span[0]) if span else None
        kind = section.kind if section else None
        targets.append({"fact_id": fact_id, "located": span is not None, "section": kind, "span": span})
        if span is None:
            problems.append(
                f"target fact {fact_id}: its quote is not in the paper text ({_short(fact.quote)}); choose a "
                "target fact whose quote is verbatim Results or figure-legend text"
            )
        elif not fact.reported or kind not in REPORTED_SECTIONS:
            problems.append(
                f"target fact {fact_id}: its quote is in the {kind or 'unsectioned'} text, not Results or a "
                "figure legend, so it cannot be a gold source; choose a reported fact that states the target"
            )

    for criterion in cand.recipe.criteria:
        grounding = criterion.get("grounding")
        if not isinstance(grounding, dict) or grounding.get("source") != "paper":
            continue
        quote = str(grounding.get("quote") or "")
        span = locate_quote(paper.text, quote) if quote.strip() else None
        section = section_at(paper.sections, span[0]) if span else None
        groundings.append(
            {
                "criterion": criterion.get("id"),
                "located": span is not None,
                "section": section.kind if section else None,
            }
        )
        if span is None:
            problems.append(
                f"criterion {criterion.get('id')}: its grounding quote is not in the paper text "
                f"({_short(quote)}); copy it exactly from the quote of the fact it rests on"
            )

    details = {"targets": targets, "groundings": groundings, "problems": problems}
    if not problems:
        return GateResult(
            gate="V1",
            passed=True,
            summary=f"{len(targets)} target fact(s) and {len(groundings)} paper grounding(s) locate in "
            "paper.txt; every target is Results or figure-legend text",
            details=details,
        )
    return GateResult(
        gate="V1",
        passed=False,
        summary=f"{len(problems)} quote(s) failed provenance: {problems[0]}",
        feedback="V1 provenance:\n" + "\n".join(f"- {problem}" for problem in problems),
        details=details,
    )


def fact_span(text: str, fact: Fact) -> tuple[int, int] | None:
    """Where the fact's quote is in paper.txt: its recorded offsets when they still hold the quote (a
    sentence the abstract repeats must not move to the abstract), else the first place it locates."""
    if normalize(text[fact.start : fact.end]) == normalize(fact.quote):
        return fact.start, fact.end
    return locate_quote(text, fact.quote)


def _short(quote: str, limit: int = 160) -> str:
    quote = " ".join(quote.split())
    return repr(quote if len(quote) <= limit else quote[: limit - 1] + "…")
