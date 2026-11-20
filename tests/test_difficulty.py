"""D, the difficulty panel, and the prior-only probe (gates/difficulty.py; docs/pipeline.md §3 row D).

The prior-only probe is the task folder with the same tests/ and a Background cut to one setup line from
the seed's target triplet, which never names the withheld half: backward and F7 show no `context`, and the
backward outcome is the recipe's revealed outcome (review finding 4). The counting — p̂ as the unweighted
mean of per-model pass rates over valid trials, the class, the pooled Wilson bound behind `textbook`, the
sampled trial per model — is checked on scripted trial results (evaluate.evaluate replaced), and once end to
end through the real runner with a fake solver and a scripted judge. D always passes in M1.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from grade_helpers import ScriptedJudge
from m1_helpers import fake_context, fixture_candidate

from p2c_task_re import evaluate
from p2c_task_re.gates import difficulty
from p2c_task_re.grading import grade as g
from p2c_task_re.records import Candidate

GPT, SONNET = "gpt-6.1-sol", "claude-sonnet-5-5"  # the pilot panel
START, CONTEXT = "Resting CD8+ T cell (Mus musculus)", "Prmt7FL/FL C57BL/6J mice, spleen, in vitro"  # t12
PERTURBATION_T10 = "Prmt7 genetic deletion (Prmt7FL/FL; CD4-Cre) combined with αCD3/CD28 activation for 72h"

# (trial folder name, model, sample, attempt) -> grading.json content, or None for an invalid trial
Script = Callable[[str, str, int, int], dict[str, Any] | None]


def no_model(role, spec, user, system, schema):
    raise AssertionError("evaluate is replaced: no model call")


def grading(passed: bool, s_core: float | None = None) -> dict[str, Any]:
    s_core = (1.0 if passed else 0.0) if s_core is None else s_core
    s_judge = 1.0 if passed else 0.0
    return {
        "passed": passed,
        "s": round(0.6 * s_core + 0.4 * s_judge, 6),
        "s_core": s_core,
        "s_judge": s_judge,
        "status": "ok",
        "core_detail": [],
        "criteria": [],
    }


def scripted_evaluate(monkeypatch: pytest.MonkeyPatch, script: Script) -> list[dict[str, Any]]:
    """Replace evaluate.evaluate: each call writes the trials `script` gives, in evaluate's layout, and
    resumes the finished ones as evaluate does. Returns the log of calls."""
    calls: list[dict[str, Any]] = []

    def fake(task_dirs, agents, out_dir, *, k, judging, ledger, concurrency):
        calls.append({"tasks": [Path(t).name for t in task_dirs], "k": k, "samples": judging.samples})
        attempt = sum(call["tasks"] == calls[-1]["tasks"] for call in calls)
        for task in task_dirs:
            for agent in agents:
                for n in range(1, k + 1):
                    trial = Path(out_dir) / Path(task).name / agent.model / f"{n:02d}"
                    trial.mkdir(parents=True, exist_ok=True)
                    if evaluate.finished_grading(trial) is not None:
                        continue
                    result = script(Path(task).name, agent.model, n, attempt)
                    if result is None:
                        (trial / "error.txt").write_text("LLMError: transient\n", encoding="utf-8")
                        continue
                    (trial / "error.txt").unlink(missing_ok=True)
                    (trial / "grading.json").write_text(json.dumps(result), encoding="utf-8")
                    (trial / "reward.json").write_text("{}", encoding="utf-8")
        return {"rows": []}

    monkeypatch.setattr(evaluate, "evaluate", fake)
    return calls


@pytest.fixture
def cand(tmp_path) -> Candidate:
    return fixture_candidate(tmp_path)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    return fake_context(tmp_path, monkeypatch, no_model)


def sections(markdown: str) -> dict[str, str]:
    """`# Heading` → body, for the sections of an instruction."""
    parts = re.split(r"^# (.+)$", markdown, flags=re.MULTILINE)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2], strict=True)}


# --------------------------------------------------------------------------------- the prior probe


REVEALED = (
    "**The observed outcome.** In one of these three experiments, the CD8+ fraction after 72 h was about\n"
    "11%, against about 30% in that experiment's matched control culture."
)


def test_the_backward_setup_line_shows_the_revealed_outcome_and_no_context(cand) -> None:
    recipe = cand.recipe.model_copy(update={"revealed_outcome": REVEALED})
    line = difficulty.setup_line(cand.model_copy(update={"recipe": recipe}))

    assert "\n" not in line
    start, outcome = line.split(" Observed outcome: ")
    assert start == f"Setup: start cell type {START}; species Mus musculus."
    assert outcome == " ".join(REVEALED.split())
    assert CONTEXT not in line and "Prmt7FL" not in line
    assert "SGC3027" not in line and "Perturbation:" not in line


def test_a_backward_recipe_without_a_revealed_outcome_falls_back_to_the_redaction(cand, caplog) -> None:
    cand = cand.model_copy(update={"recipe": cand.recipe.model_copy(update={"revealed_outcome": None})})
    with caplog.at_level(logging.WARNING, logger="p2c_task_re.gates.difficulty"):
        line = difficulty.setup_line(cand)  # a recipe written before revealed_outcome existed

    assert line.split(" Observed outcome: ")[1] == cand.recipe.open_book.redacted
    assert "[perturbation withheld] CD8+ T cells" in line
    assert "has no revealed_outcome" in caplog.text


def test_a_forward_setup_line_shows_the_context_and_the_perturbation(cand) -> None:
    recipe = cand.recipe.model_copy(update={"family": "F2", "direction": "forward"})
    seed = cand.seed.model_copy(update={"family": "F2", "direction": "forward", "target": [10]})
    line = difficulty.setup_line(cand.model_copy(update={"recipe": recipe, "seed": seed}))

    assert "; context Prmt7FL/FL and Prmt7 cKO C57" in line  # row 10's context
    assert line.endswith(f"Perturbation: {PERTURBATION_T10}.")
    assert "Observed outcome" not in line


def test_an_f7_setup_line_does_not_name_the_decisive_experiment(cand) -> None:
    recipe = cand.recipe.model_copy(update={"family": "F7", "direction": None})
    line = difficulty.setup_line(cand.model_copy(update={"recipe": recipe}))

    assert line == f"Setup: start cell type {START}; species Mus musculus."
    assert "SGC3027" not in line and "Prmt7FL" not in line


# The pilot seeds whose target `context` named the withheld half (review finding 4), on the fixture's target
# row 12 and distractor rows 10 and 18: (family, direction, target row, distractor rows, tokens that must
# not reach the probe). 706358-f4-bwd-s02's gold option is the conditioned-medium arm.
MCF10A = {"starting_cell_state": "Non-tumorigenic breast epithelial cell", "species": "Homo sapiens"}
LEAKS = {
    "706358-f4-bwd-s02": (
        "F4",
        "backward",
        MCF10A
        | {
            "context": "Human MCF10A breast epithelial cells exposed to Api5-OE conditioned media for 72 h",
            "description_of_perturbation": "Culture of MCF10A cells in conditioned media from Api5-OE cells",
            "delta": "Increased phosphorylation of FGFR1 Y653/654 in recipient cells.",
        },
        [
            MCF10A | {"context": "Human MCF10A vs MCF10CA1a breast epithelial cell lines, monolayer and 3D"},
            MCF10A | {"context": "Human MCF10A breast epithelial cells, 3D Matrigel spheroid culture"},
        ],
        ["conditioned", "Api5-OE", "secretion", "Y653"],
    ),
    "728506-f7-s02": (
        "F7",
        None,
        {
            "starting_cell_state": "Resting neutrophil (Mus musculus)",
            "species": "Mus musculus",
            "context": "NSG-me4J/me4J mice, flow-sorted bone marrow and footpad neutrophils, ex vivo",
            "description_of_perturbation": "Il2rg (γc) deletion (NSG-me4J/me4J), ex vivo LPS restimulation",
        },
        [],
        ["NSG", "me4J", "Il2rg"],
    ),
    "710967-f2-bwd-s01": (
        "F2",
        "backward",
        {
            "starting_cell_state": "Microglia (Mus musculus)",
            "species": "Mus musculus",
            "context": "BV2 microglial cell line (BV2-CD22 vs BV2-miR9T), in vitro",
            "description_of_perturbation": "CD22 overexpression combined with LPS stimulation",
        },
        [
            {"context": "R6/2 transgenic HD mice and WT littermates, striatum, in vivo"},
            {"context": "Neonatal primary mouse microglia (CD22+/+ vs CD22-/-), in vitro"},
        ],
        ["BV2-CD22", "miR9T", "overexpression"],
    ),
}


@pytest.mark.parametrize("seed", sorted(LEAKS))
def test_the_prior_probe_never_names_the_withheld_half(cand, ctx, monkeypatch, seed) -> None:
    family, direction, target, distractors, tokens = LEAKS[seed]
    extraction = json.loads((cand.paper_dir / "extraction.json").read_text(encoding="utf-8"))
    rows = {row["index"]: row for row in extraction["triplets"]}
    for index, fields in zip([12, 10, 18], [target, *distractors], strict=False):
        rows[index].update(fields)
    (cand.paper_dir / "extraction.json").write_text(json.dumps(extraction), encoding="utf-8")
    redacted = (  # 706358-f4-bwd-01's redaction keeps a clause that points at the gold option
        "Cells grown in [perturbation withheld] showed increased phosphorylation of FGFR1 Y653/654, "
        "indicating that Api5 OE increases FGF2, leading to its elevated secretion."
    )
    recipe = cand.recipe.model_copy(
        update={
            "family": family,
            "direction": direction,
            "revealed_outcome": None if direction is None else REVEALED,
            "open_book": cand.recipe.open_book.model_copy(update={"redacted": redacted}),
        }
    )
    scripted_evaluate(monkeypatch, lambda task, model, n, attempt: grading(False))
    difficulty.run(ctx, cand.model_copy(update={"recipe": recipe}))

    probed = (cand.dir / "probes" / "prior" / "instruction.md").read_text(encoding="utf-8")
    assert sections(probed)["Background"].startswith(
        f"Setup: start cell type {target['starting_cell_state']};"
    )
    for token in tokens:
        assert token.casefold() not in probed.casefold(), token


def test_the_prior_probe_keeps_the_question_and_tests_and_drops_the_premises(cand, ctx, monkeypatch) -> None:
    scripted_evaluate(monkeypatch, lambda task, model, n, attempt: grading(False))
    difficulty.run(ctx, cand)

    probe = cand.dir / "probes" / "prior"
    task = (cand.dir / "instruction.md").read_text(encoding="utf-8")
    probed = (probe / "instruction.md").read_text(encoding="utf-8")
    assert probed.splitlines()[0] == task.splitlines()[0]  # the canary line
    assert sections(probed)["Background"] == difficulty.setup_line(cand)
    assert sections(probed)["Question"] == sections(task)["Question"]
    assert sections(probed)["Answer format"] == sections(task)["Answer format"]
    assert "PRMT7 is a protein arginine methyltransferase" not in probed
    for path in sorted((cand.dir / "tests").iterdir()):
        assert (probe / "tests" / path.name).read_bytes() == path.read_bytes()
    assert os.access(probe / "solution" / "solve.sh", os.X_OK)


def test_an_instruction_without_its_sections_is_a_bug() -> None:
    with pytest.raises(ValueError, match="no `# Background` section"):
        difficulty.replace_background("# Question\n\nWhich?\n", "Setup: x.")


# -------------------------------------------------------------------------------------- counting


def test_p_hat_is_the_unweighted_mean_of_per_model_pass_rates(cand, ctx, monkeypatch) -> None:
    closed = {GPT: [True, False, False], SONNET: [None, True, False]}  # sonnet 01 stays invalid
    prior = {GPT: [True, True, False], SONNET: [True, False, True]}

    def script(task, model, n, attempt):
        outcome = (closed if task == "v1" else prior)[model][n - 1]
        return None if outcome is None else grading(outcome)

    calls = scripted_evaluate(monkeypatch, script)
    result = difficulty.run(ctx, cand)

    assert result.gate == "D" and result.passed and result.feedback is None
    details = result.details
    assert details["per_model"][GPT]["pass_rate"] == pytest.approx(1 / 3, abs=1e-4)
    # sonnet's rate is over its 2 valid trials, not 3
    assert details["per_model"][SONNET] == {
        "n": 3,
        "valid": 2,
        "refusals": 0,
        "passes": 1,
        "pass_rate": 0.5,
        "mean_s": 0.5,
    }
    assert details["p_hat"] == pytest.approx((1 / 3 + 1 / 2) / 2, abs=1e-4)
    assert details["class"] == "medium"
    assert (details["prior_only"]["passes"], details["prior_only"]["valid"]) == (4, 6)
    assert details["prior_only"]["textbook"]  # 4 of 6: Wilson lb 0.30 >= 0.25
    assert details["samples"] == {
        GPT: "difficulty/closed_book/v1/gpt-6.1-sol/01",
        SONNET: "difficulty/closed_book/v1/claude-sonnet-5-5/02",  # its first valid trial
    }
    # the invalid trial was retried once, the prior-only run needed no retry; gating judge samples
    assert [call["tasks"] for call in calls] == [["v1"], ["v1"], ["prior"]]
    assert {call["k"] for call in calls} == {3} and {call["samples"] for call in calls} == {1}
    assert "p̂ 0.42" in result.summary and "textbook" in result.summary


def test_a_transient_failure_retried_once_counts_as_valid(cand, ctx, monkeypatch) -> None:
    def script(task, model, n, attempt):
        return None if (task, model, n, attempt) == ("v1", GPT, 2, 1) else grading(True)

    calls = scripted_evaluate(monkeypatch, script)
    result = difficulty.run(ctx, cand)
    assert result.details["per_model"][GPT]["valid"] == 3
    assert len(calls) == 3


def test_an_unsolved_task_still_passes_d_in_m1(cand, ctx, monkeypatch) -> None:
    scripted_evaluate(monkeypatch, lambda task, model, n, attempt: grading(False))
    result = difficulty.run(ctx, cand)

    assert result.passed
    assert (result.details["p_hat"], result.details["class"]) == (0.0, "unsolved")
    assert not result.details["prior_only"]["textbook"]


def test_no_valid_trial_at_all_is_recorded_not_raised(cand, ctx, monkeypatch) -> None:
    scripted_evaluate(monkeypatch, lambda task, model, n, attempt: None)
    result = difficulty.run(ctx, cand)

    assert result.passed and result.details["p_hat"] is None and result.details["samples"] == {}
    assert result.summary.startswith("no valid closed-book trial")


@pytest.mark.parametrize(
    ("rates", "label"),
    [
        ([0.0, 0.0], "unsolved"),
        ([0.8, 1.0], "easy"),
        ([0.5, 1.0], "medium"),  # split: one model easy, the other not
        ([0.0, 0.2], "hard"),
        ([0.0, 0.4], "medium"),
    ],
)
def test_a_class_holds_only_when_every_model_falls_on_its_side(rates, label) -> None:
    assert difficulty.difficulty_class(rates, easy=0.75, hard=0.25) == label


@pytest.mark.parametrize(
    ("passes", "n", "textbook"), [(6, 12, True), (5, 12, False), (4, 6, True), (3, 6, False), (0, 0, False)]
)
def test_the_textbook_bound_is_the_95_percent_wilson_lower_bound(passes, n, textbook) -> None:
    assert (difficulty.wilson_lower(passes, n) >= 0.25) is textbook


def test_wilson_lower_bound_values() -> None:
    assert difficulty.wilson_lower(6, 12) == pytest.approx(0.2538, abs=1e-4)
    assert difficulty.wilson_lower(0, 6) == 0.0
    assert difficulty.wilson_lower(6, 6) == pytest.approx(0.6097, abs=1e-4)


# ------------------------------------------------------------------------------------- end to end


class Metered:
    """One judge as `grade.make_judge` would build it: reports usage under the model it was built for."""

    def __init__(self, inner: Any, model: str, on_usage: Any) -> None:
        self.inner, self.name, self.on_usage = inner, model, on_usage

    def complete(self, system: str, user: str) -> str | None:
        if self.on_usage is not None:
            self.on_usage(self.name, 1000, 40, False)
        return self.inner.complete(system, user)


def test_d_through_the_real_runner_tags_every_call_under_the_gate(cand, tmp_path, monkeypatch) -> None:
    gold = json.loads((cand.dir / "tests" / "gold.json").read_text(encoding="utf-8"))
    right = json.dumps({"answer": gold["answer"], "rationale": gold["rationale"]})
    wrong = json.dumps({"answer": {"choice": "ms54_protac"}, "rationale": "The degrader is the arm."})
    prompts: list[str] = []

    def solver(role, spec, user, system, schema):
        assert role == "solver"
        prompts.append(user)
        closed_book = "PRMT7 is a protein arginine methyltransferase" in user
        return right if (closed_book and spec.model == SONNET) else wrong

    ctx = fake_context(tmp_path, monkeypatch, solver)
    judge = ScriptedJudge(defaultdict(lambda: "yes"))
    monkeypatch.setattr(g, "make_judge", lambda model, effort, on_usage: Metered(judge, model, on_usage))
    result = difficulty.run(ctx, cand)

    details = result.details
    assert (details["per_model"][SONNET]["pass_rate"], details["per_model"][GPT]["pass_rate"]) == (1.0, 0.0)
    assert details["p_hat"] == 0.5 and details["class"] == "medium"
    assert (details["prior_only"]["passes"], details["prior_only"]["valid"]) == (0, 6)
    assert len(prompts) == 12 and sum("Setup: start cell type" in prompt for prompt in prompts) == 6
    assert all(not prompt.startswith("<!--") for prompt in prompts)  # the canary is stripped
    sample = cand.dir / details["samples"][SONNET]
    assert json.loads((sample / "grading.json").read_text(encoding="utf-8"))["passed"]

    tags = [json.loads(line)["tag"] for line in ctx.ledger.path.read_text(encoding="utf-8").splitlines()]
    assert all(tag.startswith(f"{cand.tag}/D/v1/") or tag.startswith(f"{cand.tag}/D/prior/") for tag in tags)
    assert f"{cand.tag}/D/prior/{GPT}/03" in tags
    assert result.cost_usd == pytest.approx(ctx.ledger.spent()) and result.cost_usd > 0
