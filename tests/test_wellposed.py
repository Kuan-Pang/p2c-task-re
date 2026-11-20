"""V2 well-posedness (gates/wellposed.py; docs/pipeline.md §3 row V2).

The open-book probe is the task folder with the same tests/ and an `# Evidence` section holding the
revealed premise facts' verbatim quotes and the redacted target span. The pass rule — s_core = 1.0 on
enough valid trials in all and per model, enough valid trials per model, and the gold's s_judge ≥ 0.9 on
3 judge samples — is checked on scripted trial results (evaluate.evaluate replaced), and once end to end
through the real runner with a fake solver and a scripted judge. A panel failure names the suspect: the core
field or core criterion the misses most often got wrong while the gold got it right.
"""

from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from grade_helpers import ScriptedJudge
from m1_helpers import fake_context, fixture_candidate, pilot_config, reply

from p2c_task_re import evaluate, llm
from p2c_task_re.gates import wellposed
from p2c_task_re.grading import grade as g
from p2c_task_re.records import Candidate

GPT, SONNET = "gpt-6.1-sol", "claude-sonnet-5-5"  # the pilot panel
PRMT7_INTRO = "PRMT7 is a protein arginine methyltransferase"


def no_model(role, spec, user, system, schema):
    raise AssertionError("evaluate is replaced: no solver call")


class Metered:
    """One judge as `grade.make_judge` would build it: reports usage under the model it was built for."""

    def __init__(self, inner: Any, model: str, on_usage: Any) -> None:
        self.inner, self.name, self.on_usage = inner, model, on_usage

    def complete(self, system: str, user: str) -> str | None:
        if self.on_usage is not None:
            self.on_usage(self.name, 1000, 40, False)
        return self.inner.complete(system, user)


def install_judge(monkeypatch: pytest.MonkeyPatch, verdicts: dict[str, str] | None = None) -> ScriptedJudge:
    """The grader's judges answer from `verdicts` (default: every criterion credited)."""
    judge = ScriptedJudge(verdicts or defaultdict(lambda: "yes"))
    monkeypatch.setattr(g, "make_judge", lambda model, effort, on_usage: Metered(judge, model, on_usage))
    return judge


def trial(choice: str) -> dict[str, Any]:
    """grading.json of an F4 trial that chose `choice` (the gold is sgc3027)."""
    correct = choice == "sgc3027"
    return {
        "passed": correct,
        "s": 1.0 if correct else 0.4,
        "s_core": 1.0 if correct else 0.0,
        "s_judge": 1.0,
        "status": "ok",
        "core_detail": [
            {"field": "choice", "gold": "sgc3027", "answer": choice, "correct": correct, "critical": True}
        ],
        "criteria": [],
    }


# What evaluate writes to error.txt when the judge refused every sample: not an API failure.
JUDGE_REFUSED = "GradingError: criterion d1 collected 0 of 1 valid judge votes; last failure: refusal"


def scripted_evaluate(
    monkeypatch: pytest.MonkeyPatch,
    hits: dict[str, int],
    *,
    invalid: dict[str, int] | None = None,
    error: str = JUDGE_REFUSED,
) -> list[int]:
    """Replace evaluate.evaluate: per model, the first `hits[model]` samples choose the gold and the rest
    choose ms54_protac; the last `invalid[model]` samples stay invalid, with `error` in error.txt, however
    often they are retried. Returns the k of each call."""
    invalid = invalid or {}
    calls: list[int] = []

    def fake(task_dirs, agents, out_dir, *, k, judging, ledger, concurrency):
        calls.append(k)
        for task in task_dirs:
            for agent in agents:
                for n in range(1, k + 1):
                    folder = Path(out_dir) / Path(task).name / agent.model / f"{n:02d}"
                    folder.mkdir(parents=True, exist_ok=True)
                    if n > k - invalid.get(agent.model, 0):
                        (folder / "error.txt").write_text(error + "\n", encoding="utf-8")
                        continue
                    choice = "sgc3027" if n <= hits[agent.model] else "ms54_protac"
                    envelope = {"answer": {"choice": choice}, "rationale": f"The arm is {choice} because."}
                    (folder / "answer.json").write_text(json.dumps(envelope), encoding="utf-8")
                    (folder / "grading.json").write_text(json.dumps(trial(choice)), encoding="utf-8")
                    (folder / "reward.json").write_text("{}", encoding="utf-8")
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


# --------------------------------------------------------------------------------- the open book


def test_the_open_book_probe_adds_the_evidence_and_keeps_everything_else(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    scripted_evaluate(monkeypatch, {GPT: 5, SONNET: 5})
    wellposed.run(ctx, cand)

    probe = cand.dir / "probes" / "openbook"
    task = (cand.dir / "instruction.md").read_text(encoding="utf-8")
    probed = (probe / "instruction.md").read_text(encoding="utf-8")
    assert list(sections(probed)) == ["Background", "Evidence", "Question", "Answer format"]
    for name in ("Background", "Question", "Answer format"):
        assert sections(probed)[name] == sections(task)[name]
    assert probed.splitlines()[0] == task.splitlines()[0]  # the canary line

    evidence = sections(probed)["Evidence"]
    revealed = [fact_id for premise in cand.recipe.premises for fact_id in premise.fact_ids]
    positions = [evidence.index(f"> {cand.facts.fact(fact_id).quote}") for fact_id in dict.fromkeys(revealed)]
    assert positions == sorted(positions)  # in premise order, each once
    assert evidence.rstrip().endswith(f"> {cand.recipe.open_book.redacted}")
    for fact_id in cand.recipe.withheld_fact_ids:
        assert cand.facts.fact(fact_id).quote not in evidence
    for path in sorted((cand.dir / "tests").iterdir()):
        assert (probe / "tests" / path.name).read_bytes() == path.read_bytes()


# ------------------------------------------------------------------------------------- the rule


def test_eight_of_ten_with_three_per_model_passes(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    calls = scripted_evaluate(monkeypatch, {GPT: 3, SONNET: 5})
    result = wellposed.run(ctx, cand)

    assert result.gate == "V2" and result.passed and result.feedback is None
    assert (result.details["hits"], result.details["valid"]) == (8, 10)
    assert result.details["per_model"][GPT] == {"n": 5, "valid": 5, "refusals": 0, "hits": 3}
    assert result.details["gold"]["s_judge"] == 1.0
    assert calls == [5]  # samples_per_model, and no retry
    assert result.summary.startswith("open-book core recovered on 8/10 valid trials")


def test_seven_of_ten_is_underspecified_with_the_wrong_answers_summarised(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    scripted_evaluate(monkeypatch, {GPT: 2, SONNET: 5})
    result = wellposed.run(ctx, cand)

    assert not result.passed and not result.fatal
    assert result.feedback.startswith("V2 underspecified")
    assert "- choice: ms54_protac (gold sgc3027) — 3 trial(s)" in result.feedback
    assert 'e.g. "The arm is ms54_protac because."' in result.feedback
    assert result.details["wrong_answers"] == [
        {
            "wrong": "choice: ms54_protac (gold sgc3027)",
            "trials": 3,
            "models": {GPT: 3},
            "excerpt": "The arm is ms54_protac because.",
        }
    ]
    assert result.details["suspect"] == {"field": "choice", "missed": 3, "misses": 3, "models": {GPT: 3}}
    assert (
        f"Suspect: core field `choice` was wrong in 3 of the 3 trials that missed the core ({GPT} 3), "
        "while the gold has it right." in result.feedback
    )


def test_a_model_below_its_per_model_floor_fails_even_when_the_total_holds(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    ctx.cfg = ctx.cfg.model_copy(deep=True)  # pilot_config() is shared between tests
    ctx.cfg.stages.gates.v2.pass_total = 6
    scripted_evaluate(monkeypatch, {GPT: 2, SONNET: 5})
    result = wellposed.run(ctx, cand)

    assert result.details["hits"] == 7 and not result.passed


def test_too_few_valid_trials_after_one_retry_holds_without_feedback(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    v2 = ctx.cfg.stages.gates.v2
    short = v2.samples_per_model - v2.min_valid_per_model + 1  # one valid trial too few
    calls = scripted_evaluate(monkeypatch, {GPT: 3, SONNET: 5}, invalid={GPT: short})
    result = wellposed.run(ctx, cand)

    assert not result.passed and result.feedback is None  # not a task defect: no revision is spent
    assert result.details["held"] == [GPT]
    assert result.summary.startswith(f"held: fewer than {v2.min_valid_per_model} valid trials for {GPT}")
    assert calls == [5, 5]  # retried once


@pytest.mark.parametrize(
    "error",
    [
        "LLMError: openai gpt-6.1-sol call for role 'panel' failed: APIConnectionError: outage",
        "GradingError: criterion d2 collected 0 of 1 valid judge votes; last failure: error: "
        "APIConnectionError: outage",
    ],
)
def test_an_api_failure_that_holds_v2_leaves_the_candidate_to_resume(cand, ctx, monkeypatch, error) -> None:
    """An outage is not a verdict on the task, so V2 raises LLMError instead of holding
    (run_candidate then writes no status.json and a resume retries V2)."""
    install_judge(monkeypatch)
    v2 = ctx.cfg.stages.gates.v2
    short = v2.samples_per_model - v2.min_valid_per_model + 1
    calls = scripted_evaluate(monkeypatch, {GPT: 3, SONNET: 5}, invalid={GPT: short}, error=error)
    with pytest.raises(llm.LLMError, match="failed on the API call"):
        wellposed.run(ctx, cand)
    assert calls == [5, 5]  # the panel's own retry still ran first


def test_an_api_failure_on_a_model_that_is_not_held_does_not_stop_the_gate(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch)
    scripted_evaluate(monkeypatch, {GPT: 5, SONNET: 5}, invalid={GPT: 1}, error="LLMError: outage")
    assert wellposed.run(ctx, cand).passed  # 4 valid gpt trials still meet min_valid_per_model


def test_a_gold_its_own_rubric_does_not_credit_fails_before_the_panel_runs(cand, ctx, monkeypatch) -> None:
    verdicts = defaultdict(lambda: "yes", d2="no", d4="no")
    judge = install_judge(monkeypatch, verdicts)
    calls = scripted_evaluate(monkeypatch, {GPT: 5, SONNET: 5})
    result = wellposed.run(ctx, cand)

    assert not result.passed and calls == []
    assert result.details["gold"]["s_judge"] == pytest.approx(6 / 14, abs=1e-4)
    assert result.details["gold"]["not_credited"] == ["d2", "d4"]
    assert "- d2 — Uses that modality difference" in result.feedback
    # graded with the full 3 judge samples: 7 criteria and the consistency check, 3 times each
    assert len(judge.calls) == 8 * 3
    gold = json.loads((cand.dir / "tests" / "gold.json").read_text(encoding="utf-8"))
    graded = json.loads((cand.dir / "wellposed" / "gold" / "answer.json").read_text(encoding="utf-8"))
    assert graded == {"answer": gold["answer"], "rationale": gold["rationale"]}


# ------------------------------------------------------------------------------------- the suspect


def judged(missed: set[str], *, valid: bool = True) -> dict[str, Any]:
    """grading.json of an F5 trial whose judged core missed the criteria in `missed` (of k1, k2, k3)."""
    detail = [
        {
            "field": c,
            "gold": "satisfied",
            "answer": "no" if c in missed else "satisfied",
            "correct": c not in missed,
        }
        for c in ("k1", "k2", "k3")
    ]
    if not valid:
        detail = [{"field": "<answer>", "gold": None, "answer": None, "correct": False}]
    return {"s_core": 1 - len(missed) / 3 if valid else 0.0, "status": "ok", "core_detail": detail}


def write_trials(root: Path, gradings: dict[str, list[dict[str, Any]]]) -> dict[str, list[Path]]:
    folders: dict[str, list[Path]] = {}
    for model, results in gradings.items():
        for n, result in enumerate(results, 1):
            folder = root / model / f"{n:02d}"
            folder.mkdir(parents=True)
            (folder / "grading.json").write_text(json.dumps(result), encoding="utf-8")
            (folder / "reward.json").write_text("{}", encoding="utf-8")
            folders.setdefault(model, []).append(folder)
    return folders


def test_a_judged_core_criterion_the_panel_keeps_missing_is_the_suspect(cand, tmp_path) -> None:
    gold = judged({"k3"})  # the gold itself misses k3, so k3 cannot be the suspect
    right = judged(set())
    folders = write_trials(  # 706358-f5-01 v4: every open-book miss was k2 (gpt 3, sonnet 1)
        tmp_path / "openbook",
        {GPT: [judged({"k2", "k3"})] * 3 + [right] * 2, SONNET: [judged({"k2"})] + [right] * 4},
    )
    found = wellposed.suspect(gold, folders)
    assert found == {"field": "k2", "missed": 4, "misses": 4, "models": {GPT: 3, SONNET: 1}}

    criteria = [{"id": "k2", "text": "States that FGF2 signalling is causally required.", "core": True}]
    recipe = cand.recipe.model_copy(update={"family": "F5", "core": {"type": "judged"}, "criteria": criteria})
    per_model = {model: wellposed.core_stats(paths) for model, paths in folders.items()}
    details = {"wrong_answers": wellposed.wrong_answers(folders), "suspect": found}
    feedback = wellposed._panel_feedback(
        cand.model_copy(update={"recipe": recipe}), per_model, details, pilot_config().stages.gates.v2
    )
    assert (
        "Suspect: core criterion k2 — States that FGF2 signalling is causally required. — was not satisfied "
        f"in 4 of the 4 trials that missed the core ({GPT} 3, {SONNET} 1), while the gold satisfies it."
    ) in feedback
    assert "likely asks for more than the revealed evidence licenses" in feedback
    assert "The premises do not pin down the gold" not in feedback


def test_without_a_suspect_the_feedback_blames_the_premises(cand, tmp_path) -> None:
    folders = write_trials(tmp_path / "openbook", {GPT: [judged(set(), valid=False)] * 2})
    assert wellposed.suspect(judged(set()), folders) is None  # an unusable answer names no criterion
    details = {"wrong_answers": wellposed.wrong_answers(folders), "suspect": None}
    per_model = {GPT: wellposed.core_stats(folders[GPT])}
    feedback = wellposed._panel_feedback(cand, per_model, details, pilot_config().stages.gates.v2)
    assert "Suspect" not in feedback and "The premises do not pin down the gold" in feedback


# ------------------------------------------------------------------------------------- end to end


def test_v2_through_the_real_runner_tags_every_call_under_the_gate(cand, tmp_path, monkeypatch) -> None:
    gold = json.loads((cand.dir / "tests" / "gold.json").read_text(encoding="utf-8"))
    right = json.dumps({"answer": gold["answer"], "rationale": gold["rationale"]})
    prompts: list[str] = []
    refused: list[str] = []
    lock = threading.Lock()

    def solver(role, spec, user, system, schema):
        with lock:  # trials run concurrently
            prompts.append(user)
            refuse = spec.model == GPT and not refused  # GPT refuses once
            if refuse:
                refused.append(spec.model)
        return reply("I can't help with that.", refusal=True) if refuse else right

    ctx = fake_context(tmp_path, monkeypatch, solver)
    install_judge(monkeypatch)
    result = wellposed.run(ctx, cand)

    assert result.passed, result.summary
    assert result.details["per_model"][GPT] == {"n": 5, "valid": 5, "refusals": 1, "hits": 4}
    assert result.details["per_model"][SONNET]["hits"] == 5
    assert result.details["wrong_answers"][0]["wrong"].startswith("no usable answer")
    assert len(prompts) == 10 and all("# Evidence" in prompt and PRMT7_INTRO in prompt for prompt in prompts)

    tags = [json.loads(line)["tag"] for line in ctx.ledger.path.read_text(encoding="utf-8").splitlines()]
    assert f"{cand.tag}/V2/gold" in tags and f"{cand.tag}/V2/openbook/{SONNET}/05" in tags
    assert all(tag == f"{cand.tag}/V2/gold" or tag.startswith(f"{cand.tag}/V2/openbook/") for tag in tags)
    assert result.cost_usd == pytest.approx(ctx.ledger.spent()) and result.cost_usd > 0
    assert (cand.dir / "wellposed" / "openbook" / GPT / "01").is_dir()
