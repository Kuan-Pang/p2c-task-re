"""Live checks of S0's entailment gate and S1's fact sheet on real pilot papers (PLAN §8, §11 M1).

The gate is sanity-checked against PLAN §8's trial finding — 7 of 10 hand-picked golds sat in the title
or abstract — using pilot paper P3, whose abstract states the Prmt7-deletion result and says nothing
about the catalytic-inhibitor arm. The S1 check runs the smallest pilot paper end to end.

Reads the /lfs corpus and calls both checker models. Costs about $0.30 (6 checker votes plus one fact
sheet, measured on the M1 dev run).
Run: `source ~/.api_keys && uv run pytest -m live tests/live/test_select_facts_live.py -q -s`
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from p2c_task_re.cli import CONFIG_DIR
from p2c_task_re.config import validate
from p2c_task_re.context import Context
from p2c_task_re.data.extraction import load_corpus
from p2c_task_re.data.jats import parse_jats
from p2c_task_re.data.meca import MecaIndex
from p2c_task_re.ledger import Ledger
from p2c_task_re.stages import select
from p2c_task_re.stages.facts import verify_paper

pytestmark = pytest.mark.live

P1 = "2026.02.17.706358"  # Api5-FGF2, 9 triplets: the smallest pilot paper
P3 = "2026.04.25.720790"  # PRMT7 restricts CD8+ expansion
LEAKED = (
    "In Resting CD8+ T cell (Mus musculus), T-cell-specific deletion of Prmt7 (Prmt7FL/FL; CD4-Cre) "
    "combined with aCD3/CD28 activation for 72h produced: CD8+ expansion 44.7% to 67.1%, increased "
    "CD25 and CD69, increased secreted IFNg."
)
WITHHELD = (
    "In Resting CD8+ T cell (Mus musculus), this result — SGC3027 did not promote CD8+ expansion; "
    "instead decreased CD8+ from ~30% to ~11% — was produced by the PRMT7 catalytic inhibitor SGC3027 "
    "(10 µM) with aCD3/CD28 activation."
)


@pytest.fixture(scope="module")
def cfg():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return validate(compose(config_name="pipeline", overrides=["+experiment=pilot"]))


@pytest.fixture(scope="module")
def papers(cfg):
    """The pilot papers' extraction and text, straight from /lfs."""
    index = MecaIndex(cfg.data.meca_root)
    corpus = load_corpus(cfg.data.extraction_dirs, cfg.data.corpus_priority, index)
    return {
        paper_id: (corpus[paper_id], parse_jats(index.open_jats(corpus[paper_id].uuid).xml))
        for paper_id in (P1, P3)
    }


@pytest.fixture
def ctx(cfg, tmp_path: Path) -> Context:
    return Context(cfg=cfg, run_dir=tmp_path, ledger=Ledger(tmp_path / "calls.jsonl"))


def test_the_gate_catches_a_result_the_abstract_states(ctx, papers) -> None:
    _, paper = papers[P3]
    verdict = select.entailment(ctx, LEAKED, paper.title, paper.abstract, tag=f"select/{P3}")
    print(f"\nleaked gold: entailed={verdict.entailed} votes={verdict.votes}")
    assert verdict.entailed, "the abstract's first result sentence is the Prmt7-deletion expansion"


def test_the_gate_passes_a_result_the_abstract_withholds(ctx, papers) -> None:
    _, paper = papers[P3]
    verdict = select.entailment(ctx, WITHHELD, paper.title, paper.abstract, tag=f"select/{P3}")
    print(f"\nwithheld gold: entailed={verdict.entailed} votes={verdict.votes}")
    assert not verdict.entailed, "neither SGC3027 nor any catalytic-inhibitor arm is in the abstract"


def test_the_fact_sheet_locates_its_quotes_and_verifies_the_papers_own_triplets(ctx, papers) -> None:
    extraction, paper = papers[P1]
    select.write_paper_material(ctx.run_dir, extraction, paper)
    sheet = verify_paper(ctx, P1)
    print(
        f"\n{P1}: {len(sheet.facts)} facts, {sum(f.reported for f in sheet.facts)} reported, "
        f"{sum(c.verified for c in sheet.triplets)}/{len(extraction.triplets)} triplets verified, "
        f"${ctx.ledger.spent(tag=f'facts/{P1}'):.3f}"
    )
    assert sheet.facts and sheet.triplets
    for fact in sheet.facts:  # every surviving quote is verbatim paper.txt at its own span
        assert paper.text[fact.start : fact.end] == fact.quote
        assert fact.reported == (fact.section in ("results", "figure_legend"))
    assert any(fact.reported for fact in sheet.facts)
    assert any(check.verified for check in sheet.triplets)
    assert sum(check.verified for check in sheet.triplets) <= len(extraction.triplets)
