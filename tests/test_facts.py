"""Offline tests for S1 (stages/facts.py): what the verifier is sent, quote location and the repair
round, the triplet verdicts code decides (not the model), and the stage over the pilot papers (the seeds a
sheet kills are S0's: tests/test_select.py).

The paper is a tiny synthetic `PaperText` with a Results section, a figure legend and a Methods section,
so `reported` and the sections are checkable. The model's replies are written inline and served through
`m1_helpers.fake_context`, so no test here touches the network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from m1_helpers import fake_context

from p2c_task_re.data.extraction import PaperExtraction, Triplet
from p2c_task_re.data.jats import PaperText, Section
from p2c_task_re.stages import facts, select
from p2c_task_re.stages.facts import facts_stage, paper_digest, read_facts, verify_paper

PAPER_ID = "2026.01.01.000001"
RESULT_SENTENCE = "SGC3027 treatment decreased the CD8+ fraction from 30% to 11% after 72 h."
LEGEND_SENTENCE = "Figure 2G. CD8+ frequency after activation with and without SGC3027."
METHOD_SENTENCE = "T cells were activated with aCD3/CD28 beads for 72 h."


def tiny_paper() -> PaperText:
    """title / abstract / Results / figure legend / Methods, with the spans the sections really have."""
    blocks = [
        ("title", "A title about PRMT7"),
        ("abstract", "Abstract\nPRMT7 restricts CD8+ T cells."),
        ("results", f"Results\n{RESULT_SENTENCE}"),
        ("figure_legend", LEGEND_SENTENCE),
        ("methods", f"Methods\n{METHOD_SENTENCE}"),
    ]
    text, sections, at = "", [], 0
    for kind, body in blocks:
        text += body + "\n\n"
        sections.append(Section(kind=kind, title="", start=at, end=at + len(body)))
        at += len(body) + 2
    return PaperText(text=text, sections=sections)


def extraction(*rows: Triplet) -> PaperExtraction:
    return PaperExtraction(
        doi=f"10.64898/{PAPER_ID}",
        paper_id=PAPER_ID,
        title="A title about PRMT7",
        authors=[],
        journal="",
        url="",
        uuid="uuid",
        corpus="immunology",
        path=Path("extraction.json"),
        cell_states=[],
        triplets=list(rows),
        acronyms=[],
    )


def triplet(index: int, **fields: Any) -> Triplet:
    row = {
        "index": index,
        "starting_cell_state": "Resting CD8+ T cell",
        "ending_cell_state": "Activated CD8+ T cell",
        "species": "Mus musculus",
        "description_of_perturbation": f"Perturbation {index}",
        "context": "in vitro, 72 h",
        "perturbation_modality": "chemical",
        "cell_assay": "flow cytometry",
        "evidence_source": "primary",
        "delta": "Decreased CD8+ from ~30% to ~11%",
        "mechanism": "",
        "mechanism_source": "inferred_from_data",
        "experiment_confidence": "validated",
    }
    return Triplet.model_validate(row | fields)


def replies(tmp_path: Path, monkeypatch, texts: list[str]) -> tuple[Any, list[dict]]:
    """A Context whose generator answers from `texts` (the last one repeats), and the calls made."""
    calls: list[dict] = []

    def responder(role, spec, user, system, schema):
        calls.append({"role": role, "user": user, "system": system})
        return texts[min(len(calls) - 1, len(texts) - 1)]

    return fake_context(tmp_path, monkeypatch, responder), calls


def sheet_reply(facts: list[dict], triplets: list[dict]) -> str:
    return json.dumps({"facts": facts, "triplets": triplets})


def fact(fact_id: str, quote: str, *, kind: str = "result", triplets: list[int] | None = None) -> dict:
    return {
        "fact_id": fact_id,
        "kind": kind,
        "statement": f"Statement {fact_id}.",
        "quote": quote,
        "triplets": triplets or [0],
    }


def check(index: int, *, verified: bool = True, replicated: bool = False, fact_ids: list[str]) -> dict:
    return {
        "index": index,
        "verified": verified,
        "replicated": replicated,
        "fact_ids": fact_ids,
        "note": "",
    }


# ── what the verifier is sent ─────────────────────────────────────────────────────────────────────


def test_the_digest_holds_the_five_blocks_the_verifier_needs() -> None:
    digest = paper_digest(tiny_paper(), 150_000)
    assert digest.count("# ") == 5
    for sentence in (RESULT_SENTENCE, LEGEND_SENTENCE, METHOD_SENTENCE):
        assert sentence in digest


def test_results_and_legends_survive_truncation_while_the_abstract_and_methods_give_way() -> None:
    paper = tiny_paper()
    needed = len(paper.title) + len(paper.results_text()) + len("".join(paper.legends()))

    tight = paper_digest(paper, 1)
    assert RESULT_SENTENCE in tight and LEGEND_SENTENCE in tight  # always kept whole
    assert METHOD_SENTENCE not in tight and paper.abstract not in tight

    middling = paper_digest(paper, needed + len(paper.abstract) + 40)
    assert paper.abstract in middling and METHOD_SENTENCE not in middling
    assert paper_digest(paper, 150_000).count("# ") == 5


def test_the_prompt_carries_the_paper_and_its_triplets(tmp_path: Path, monkeypatch) -> None:
    sheet = sheet_reply([fact("f01", RESULT_SENTENCE)], [check(0, fact_ids=["f01"])])
    ctx, calls = replies(tmp_path, monkeypatch, [sheet])
    select.write_paper_material(ctx.run_dir, extraction(triplet(0)), tiny_paper())
    verify_paper(ctx, PAPER_ID)
    assert len(calls) == 1 and calls[0]["role"] == "generator"
    assert RESULT_SENTENCE in calls[0]["user"]
    assert '"description_of_perturbation": "Perturbation 0"' in calls[0]["user"]
    assert ctx.ledger.spent(tag=f"facts/{PAPER_ID}") > 0  # billed to the paper's tag


# ── quote location, the repair round, and the verdicts ────────────────────────────────────────────


def verify(tmp_path: Path, monkeypatch, texts: list[str], *rows: Triplet):
    """Run S1 over the tiny paper with `rows` as its triplets; returns the sheet, the calls and the ctx."""
    ctx, calls = replies(tmp_path, monkeypatch, texts)
    select.write_paper_material(ctx.run_dir, extraction(*(rows or (triplet(0),))), tiny_paper())
    return verify_paper(ctx, PAPER_ID), calls, ctx


def test_a_located_quote_gets_its_span_section_and_reported_flag(tmp_path: Path, monkeypatch) -> None:
    reply = sheet_reply(
        [
            fact("f01", RESULT_SENTENCE),
            fact("f02", LEGEND_SENTENCE),
            fact("f03", METHOD_SENTENCE, kind="method"),
        ],
        [check(0, fact_ids=["f01", "f02"])],
    )
    sheet, _, _ = verify(tmp_path, monkeypatch, [reply])
    paper = tiny_paper()
    assert [f.section for f in sheet.facts] == ["results", "figure_legend", "methods"]
    assert [f.reported for f in sheet.facts] == [True, True, False]
    for item in sheet.facts:
        assert paper.text[item.start : item.end] == item.quote


def test_a_quote_that_cannot_be_found_is_repaired_once_then_dropped(tmp_path: Path, monkeypatch) -> None:
    first = sheet_reply(
        [fact("f01", "A sentence this paper never wrote."), fact("f02", "Another invention.")],
        [check(0, fact_ids=["f01", "f02"])],
    )
    repair = json.dumps(
        {"quotes": [{"fact_id": "f01", "quote": RESULT_SENTENCE}, {"fact_id": "f02", "quote": None}]}
    )
    sheet, calls, _ = verify(tmp_path, monkeypatch, [first, repair])
    assert len(calls) == 2  # exactly one repair round
    assert [item.fact_id for item in sheet.facts] == ["f01"]
    assert sheet.facts[0].quote == RESULT_SENTENCE
    assert sheet.triplets[0].fact_ids == ["f01"]  # the dropped fact stops being cited


def test_a_quote_is_matched_through_whitespace_and_dash_differences(tmp_path: Path, monkeypatch) -> None:
    rewrapped = RESULT_SENTENCE.replace(" ", "\n", 1).replace("30%", "30%")
    reply = sheet_reply([fact("f01", rewrapped)], [check(0, fact_ids=["f01"])])
    sheet, calls, _ = verify(tmp_path, monkeypatch, [reply])
    assert len(calls) == 1 and sheet.facts[0].quote == RESULT_SENTENCE


def test_a_triplet_is_verified_only_when_a_cited_fact_is_reported(tmp_path: Path, monkeypatch) -> None:
    reply = sheet_reply(
        [fact("f01", METHOD_SENTENCE, kind="method"), fact("f02", RESULT_SENTENCE)],
        [check(0, fact_ids=["f01"]), check(1, fact_ids=["f01", "f02"])],
    )
    sheet, _, _ = verify(tmp_path, monkeypatch, [reply], triplet(0), triplet(1))
    methods_only, with_result = sheet.triplets
    assert not methods_only.verified and "no cited fact is reported" in methods_only.note
    assert with_result.verified


def test_replicated_needs_two_reported_facts_whatever_the_model_claims(tmp_path: Path, monkeypatch) -> None:
    reply = sheet_reply(
        [fact("f01", RESULT_SENTENCE), fact("f02", LEGEND_SENTENCE), fact("f03", METHOD_SENTENCE)],
        [
            check(0, replicated=True, fact_ids=["f01"]),
            check(1, replicated=True, fact_ids=["f01", "f03"]),
            check(2, replicated=True, fact_ids=["f01", "f02"]),
        ],
    )
    sheet, _, _ = verify(tmp_path, monkeypatch, [reply], triplet(0), triplet(1), triplet(2))
    assert [item.replicated for item in sheet.triplets] == [False, False, True]


def test_the_sheet_is_written_and_reads_back(tmp_path: Path, monkeypatch) -> None:
    reply = sheet_reply([fact("f01", RESULT_SENTENCE)], [check(0, fact_ids=["f01"])])
    sheet, _, ctx = verify(tmp_path, monkeypatch, [reply])
    again = read_facts(ctx.run_dir, PAPER_ID)
    assert again == sheet and again.verified(0)
    assert (ctx.run_dir / "papers" / PAPER_ID / "facts.json").exists()


# ── the stage: every pilot paper, before S0 ───────────────────────────────────────────────────────


SHEET = sheet_reply(
    [fact("f01", RESULT_SENTENCE), fact("f02", LEGEND_SENTENCE)],
    [check(0, fact_ids=["f01"]), check(1, verified=False, fact_ids=[])],
)


def stage_context(tmp_path: Path, monkeypatch, texts: list[str]) -> tuple[Any, list[dict]]:
    """A Context whose pilot block names only the tiny paper."""
    ctx, calls = replies(tmp_path, monkeypatch, texts)
    assert ctx.cfg.pilot is not None
    ctx.cfg = ctx.cfg.model_copy(update={"pilot": ctx.cfg.pilot.model_copy(update={"papers": [PAPER_ID]})})
    return ctx, calls


def test_the_stage_verifies_one_sheet_per_paper_and_reuses_an_existing_one(
    tmp_path: Path, monkeypatch
) -> None:
    ctx, calls = stage_context(tmp_path, monkeypatch, [SHEET])
    select.write_paper_material(ctx.run_dir, extraction(triplet(0), triplet(1)), tiny_paper())
    sheets = facts_stage(ctx)
    assert len(calls) == 1 and list(sheets) == [PAPER_ID]
    assert facts_stage(ctx) == sheets  # facts.json exists, so the paper is not verified again
    assert len(calls) == 1


def test_the_stage_writes_the_material_of_a_paper_not_yet_in_the_run_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """S1 is the first stage, so it reads its papers from `pilot.papers` and the corpus,
    not from seeds.jsonl (which S0 writes after it)."""
    ctx, calls = stage_context(tmp_path, monkeypatch, [SHEET])
    loaded: list[list[str]] = []

    def load_papers(cfg, paper_ids):
        loaded.append(list(paper_ids))
        return [(extraction(triplet(0), triplet(1)), tiny_paper())]

    monkeypatch.setattr(select, "load_papers", load_papers)
    assert not select.seeds_path(ctx.run_dir).exists()
    sheets = facts_stage(ctx)

    assert loaded == [[PAPER_ID]] and sheets[PAPER_ID].verified(0) and not sheets[PAPER_ID].verified(1)
    folder = ctx.run_dir / "papers" / PAPER_ID
    files = ["extraction.json", "facts.json", "paper.json", "paper.txt"]
    assert sorted(path.name for path in folder.iterdir()) == files
    facts_stage(ctx)
    assert loaded == [[PAPER_ID]] and len(calls) == 1  # a resume reads neither the corpus nor the model


def test_the_stage_needs_the_pilot_block(tmp_path: Path, monkeypatch) -> None:
    ctx, _ = replies(tmp_path, monkeypatch, [SHEET])
    ctx.cfg = ctx.cfg.model_copy(update={"pilot": None})
    with pytest.raises(ValueError, match="needs the `pilot` block"):
        facts_stage(ctx)


def test_facts_json_is_written_atomically(tmp_path: Path, monkeypatch) -> None:
    """Resume reads facts.json back, so it is replaced whole, never rewritten in place."""
    written: list[str] = []
    monkeypatch.setattr(facts, "write_atomic", lambda path, text: written.append(path.name))
    sheet, _, _ = verify(tmp_path, monkeypatch, [SHEET], triplet(0), triplet(1))
    assert written == ["facts.json"] and sheet.verified(0)


def test_an_unusable_repair_round_keeps_the_run_going(tmp_path: Path, monkeypatch) -> None:
    first = sheet_reply(
        [fact("f01", RESULT_SENTENCE), fact("f02", "An invention.")], [check(0, fact_ids=["f01", "f02"])]
    )
    sheet, calls, _ = verify(tmp_path, monkeypatch, [first, "not JSON at all"])
    assert len(calls) == 3  # the sheet, the repair, and ask_json's own retry of the repair
    assert [item.fact_id for item in sheet.facts] == ["f01"] and sheet.triplets[0].verified
