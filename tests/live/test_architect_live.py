"""Live S2 + S3 + leak gate on the fixture seed (P3's F4 seed), with the real generator and checkers.

One recipe (≈$0.3–0.6 with the default roster, more with the repair round) and three entailment votes.
The recipe must be one the architect's own checks accept, honour the seed, and render into a task folder
grade.py accepts; the lints left after S2's repair round (`build.recipe_lints`) and the leak verdict are
printed for a reader to judge, not asserted, since they judge the model. A withdrawal is printed and skips.

Run: `source ~/.api_keys && uv run pytest -m live tests/live/test_architect_live.py -q -s`
"""

import os
import shutil

import pytest
from m1_helpers import (
    PAPER_ID,
    TASK_ID,
    fixture_candidate,
    fixture_facts,
    fixture_seed,
    pilot_config,
    write_paper_dir,
)

from p2c_task_re.context import Context
from p2c_task_re.grading import grade
from p2c_task_re.ledger import Ledger
from p2c_task_re.stages import architect, build

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("OPENAI_API_KEY")),
        reason="needs ANTHROPIC_API_KEY and OPENAI_API_KEY",
    ),
]


def test_architect_writes_a_recipe_that_builds(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(build, "_manifest", lambda path: {PAPER_ID: "train"})
    cfg = pilot_config()
    ledger = Ledger(tmp_path / "run" / "calls.jsonl", budget_usd=2.0)
    ctx = Context(cfg=cfg, run_dir=tmp_path / "run", ledger=ledger)
    seed = fixture_seed()

    paper_dir = write_paper_dir(tmp_path)
    try:
        recipe = architect.write_recipe(ctx, seed, fixture_facts(), paper_dir, task_id=TASK_ID, version=1)
    except architect.Withdrawn as exc:
        pytest.skip(f"{exc} (spent ${ledger.spent():.3f})")
    lints = build.recipe_lints(ctx, recipe, fixture_facts(), seed, paper_dir)

    assert (recipe.family, recipe.direction, recipe.task_id) == ("F4", "backward", TASK_ID)
    assert recipe.gold_answer["choice"] in recipe.core["options"]
    assert len(recipe.core["options"]) == 1 + len(seed.distractors)
    assert any(step.is_dp for step in recipe.steps)

    cand = fixture_candidate(tmp_path)
    shutil.rmtree(cand.dir)
    cand.dir.mkdir()
    cand = cand.model_copy(update={"recipe": recipe})
    result = build.run(ctx, cand)
    assert grade.check_tests_dir(cand.dir / "tests") == []
    leak = build.leak_gate(ctx, cand)

    print("\n" + (cand.dir / "tests" / "question.md").read_text(encoding="utf-8"))
    print("gold:", recipe.gold_answer, "\n", recipe.gold_rationale)
    for step in recipe.steps:
        print(f"step {step.n} {'DP' if step.is_dp else '  '} {step.claim}  <- {step.licensed_by}")
    print("criteria:", [(c["id"], c["points"]) for c in recipe.criteria])
    print("revealed_outcome:", recipe.revealed_outcome, "\nredacted:", recipe.open_book.redacted)
    print("lints left after the repair round:", lints or "none")
    print("S3:", result.summary, result.feedback or "")
    print("leak:", leak.summary, leak.details["claim"])
    print(f"spent ${ledger.spent():.3f} (S2 ${ledger.spent(tag=f'{TASK_ID}/v1/S2'):.3f})")
