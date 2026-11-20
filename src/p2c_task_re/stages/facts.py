"""S1 fact verification: one verified fact sheet per pilot paper, before S0 chooses any seed.

PLAN §1 (*P* comes only from the verified fact sheet; "reported" = Results or figure-legend text), §3 (S1
Fact Verifier), §8 (the extraction is candidate facts, the evidence spans are the ground truth);
docs/pipeline.md §1-§2.

The `generator` role reads the paper (title, abstract, Results, figure legends, Methods) together with
the paper's triplets and returns, in one JSON object, the facts it can support with a verbatim quote and
a verdict on every triplet. Code then does the part a model must not be trusted with: it locates every
quote in `paper.txt` with `text.locate_quote`, fills the span, the section and `reported` from the
location, drops a fact whose quote cannot be found (after one repair round), and only then decides a
triplet's `verified` / `replicated`. S0 (stages/select.py, `fact_drop`) then drops the seeds a sheet does
not support.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from p2c_task_re.context import Context, StageError, fill, load_prompt
from p2c_task_re.data.jats import PaperText
from p2c_task_re.records import REPORTED_SECTIONS, Fact, FactSheet, TripletCheck, write_atomic
from p2c_task_re.stages.select import paper_dir, read_paper, write_papers
from p2c_task_re.text import locate_quote, section_at

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).parent / "prompts"
# The fact sheet's own fields the model fills; code owns start, end, section and reported.
_TRIPLET_FIELDS = (
    "index",
    "starting_cell_state",
    "ending_cell_state",
    "species",
    "description_of_perturbation",
    "context",
    "perturbation_modality",
    "cell_assay",
    "delta",
    "mechanism",
    "experiment_confidence",
)


class _FactDraft(BaseModel):
    """One fact as the model writes it, before its quote is located."""

    model_config = ConfigDict(extra="ignore")

    fact_id: str
    kind: Literal["setup", "result", "control", "method", "mechanism"]
    statement: str
    quote: str
    triplets: list[int] = []


class _TripletDraft(BaseModel):
    """The model's verdict on one triplet, before the located facts are counted."""

    model_config = ConfigDict(extra="ignore")

    index: int
    verified: bool
    replicated: bool
    fact_ids: list[str] = []
    note: str = ""


class _SheetDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    facts: list[_FactDraft]
    triplets: list[_TripletDraft]


class _QuoteFix(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fact_id: str
    quote: str | None  # null: the fact cannot be quoted and should be dropped


class _RepairDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    quotes: list[_QuoteFix]


def paper_digest(paper: PaperText, max_chars: int) -> str:
    """The paper as S1 reads it: title, abstract, Results, figure legends, Methods, within `max_chars`.

    Results and the figure legends are always kept whole — they are the only text a gold may come from
    (PLAN §1) — so an over-long paper gives up its Methods first (truncated from the end) and then its
    abstract.
    """
    legends = "\n\n".join(paper.legends())
    blocks = {
        "TITLE": paper.title,
        "ABSTRACT": paper.abstract,
        "RESULTS": paper.results_text(),
        "FIGURE LEGENDS": legends,
        "METHODS": paper.methods_text(),
    }
    kept = {name: blocks[name] for name in ("TITLE", "RESULTS", "FIGURE LEGENDS")}
    spare = max_chars - sum(len(text) + len(name) + 4 for name, text in kept.items())
    for name in ("ABSTRACT", "METHODS"):
        text = blocks[name]
        if not text:
            continue
        if len(text) <= spare:
            kept[name] = text
        elif spare > 2000:  # a partial Methods section is still worth sending
            kept[name] = text[: spare - 20] + "\n[truncated]"
        spare -= len(kept.get(name, ""))
    order = ("TITLE", "ABSTRACT", "RESULTS", "FIGURE LEGENDS", "METHODS")
    return "\n\n".join(f"# {name}\n{kept[name]}" for name in order if kept.get(name))


def verify_paper(ctx: Context, paper_id: str) -> FactSheet:
    """The paper's verified fact sheet, written to `papers/<paper_id>/facts.json`.

    One `generator` call over the paper and its triplets, one repair round for the quotes that did not
    locate, then the triplet verdicts: `verified` needs at least one cited fact reported in Results or a
    figure legend, `replicated` at least two (the second system or assay of PLAN §8's carve-out).
    """
    extraction, paper = read_paper(ctx.run_dir, paper_id)
    prompt = load_prompt(PROMPTS / "facts.md")
    triplets = [{field: getattr(row, field) for field in _TRIPLET_FIELDS} for row in extraction.triplets]
    user = fill(
        prompt["user"],
        PAPER=paper_digest(paper, ctx.cfg.stages.facts.max_chars),
        TRIPLETS=triplets,
    )
    tag = f"facts/{paper_id}"
    draft, _ = ctx.ask_json("generator", system=prompt["system"], user=user, model=_SheetDraft, tag=tag)

    located, unlocated = _locate_all(paper, draft.facts)
    if unlocated:
        repair = fill(
            prompt["repair"],
            PROBLEMS=[{"fact_id": item.fact_id, "quote": item.quote} for item in unlocated],
        )
        try:
            fixes, _ = ctx.ask_json(
                "generator",
                system=prompt["system"],
                user=f"{user}\n\n---\n{repair}",
                model=_RepairDraft,
                tag=tag,
            )
        except StageError as error:  # a refused repair costs the facts, not the run
            log.warning("facts %s: repair round unusable (%s)", paper_id, error)
            fixes = _RepairDraft(quotes=[])
        by_id = {item.fact_id: item for item in unlocated}
        retry = [
            by_id[fix.fact_id].model_copy(update={"quote": fix.quote})
            for fix in fixes.quotes
            if fix.quote and fix.fact_id in by_id
        ]
        repaired, _ = _locate_all(paper, retry)
        located += repaired
        fixed = {fact.fact_id for fact in repaired}
        unlocated = [item for item in unlocated if item.fact_id not in fixed]

    facts = _unique(sorted(located, key=lambda fact: fact.fact_id))  # repairs land back in id order
    sheet = FactSheet(
        paper_id=paper_id,
        facts=facts,
        triplets=[_check(item, facts) for item in draft.triplets],
    )
    write_facts(ctx.run_dir, sheet)
    log.info(
        "facts %s: %d facts (%d reported), %d quotes did not locate, %d/%d triplets verified, %d replicated",
        paper_id,
        len(sheet.facts),
        sum(fact.reported for fact in sheet.facts),
        len(unlocated),
        sum(check.verified for check in sheet.triplets),
        len(extraction.triplets),
        sum(check.replicated for check in sheet.triplets),
    )
    return sheet


def _locate_all(paper: PaperText, drafts: list[_FactDraft]) -> tuple[list[Fact], list[_FactDraft]]:
    """Split drafts into facts whose quote is in paper.txt and drafts whose quote is not."""
    facts, missing = [], []
    for item in drafts:
        span = locate_quote(paper.text, item.quote)
        if span is None:
            missing.append(item)
            continue
        start, end = span
        section = section_at(paper.sections, start)
        facts.append(
            Fact(
                fact_id=item.fact_id,
                kind=item.kind,
                statement=item.statement,
                quote=paper.text[start:end],
                start=start,
                end=end,
                section=section.kind if section else "other",
                reported=bool(section and section.kind in REPORTED_SECTIONS),
                triplets=sorted(set(item.triplets)),
            )
        )
    return facts, missing


def _unique(facts: list[Fact]) -> list[Fact]:
    """One fact per fact_id, in order: a repeated id would make `FactSheet.fact` ambiguous."""
    seen: dict[str, Fact] = {}
    for fact in facts:
        seen.setdefault(fact.fact_id, fact)
    return list(seen.values())


def _check(draft: _TripletDraft, facts: list[Fact]) -> TripletCheck:
    """The triplet's verdict, decided from the facts that survived quote location."""
    cited = [fact for fact in facts if fact.fact_id in set(draft.fact_ids)]
    reported = [fact for fact in cited if fact.reported]
    note = draft.note
    if draft.verified and not reported:
        note = (note + "; " if note else "") + "no cited fact is reported in Results or a legend"
    return TripletCheck(
        index=draft.index,
        verified=draft.verified and bool(reported),
        replicated=draft.replicated and len(reported) >= 2,
        fact_ids=[fact.fact_id for fact in cited],
        note=note,
    )


def facts_path(run_dir: Path, paper_id: str) -> Path:
    return paper_dir(run_dir, paper_id) / "facts.json"


def write_facts(run_dir: Path, sheet: FactSheet) -> Path:
    """facts.json, written atomically: a resume reads it back instead of verifying the paper again."""
    path = facts_path(run_dir, sheet.paper_id)
    write_atomic(path, json.dumps(sheet.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")
    return path


def read_facts(run_dir: Path, paper_id: str) -> FactSheet:
    return FactSheet.model_validate_json(facts_path(run_dir, paper_id).read_text(encoding="utf-8"))


def facts_stage(ctx: Context) -> dict[str, FactSheet]:
    """S1, the first stage: write each `pilot.papers` paper's material (`select.write_papers`), then verify
    it. A paper whose `facts.json` already exists is not verified again. Returns the sheets by paper id.
    """
    if ctx.cfg.pilot is None:
        raise ValueError("the facts stage needs the `pilot` block: run with `+experiment=pilot`")
    papers = ctx.cfg.pilot.papers
    write_papers(ctx, papers)
    sheets: dict[str, FactSheet] = {}
    for paper_id in papers:
        if facts_path(ctx.run_dir, paper_id).exists():
            log.info("facts %s: facts.json exists, keeping it", paper_id)
            sheets[paper_id] = read_facts(ctx.run_dir, paper_id)
        else:
            sheets[paper_id] = verify_paper(ctx, paper_id)
    log.info("facts: %d papers with a fact sheet", len(sheets))
    return sheets


__all__ = [
    "facts_stage",
    "paper_digest",
    "read_facts",
    "verify_paper",
    "write_facts",
]
