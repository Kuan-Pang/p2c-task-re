"""Live V1, V3, S6, S5 and V4 on the hand-built F4 example (the M1 fixture candidate), with the real roster.

One adversary and one critic call (Sonnet), 27 V3 votes and 3 V4 votes over GPT and Sonnet: about $1–2.
The example was verified by hand against the paper, so a gate that fails it is printed for a reader to
judge — a gate bug, a prompt problem or a real defect in the example — not asserted away. What is asserted:
every gate runs in docs/pipeline.md §3 order to a well-formed result within budget, V1 (deterministic)
passes, and S6 leaves an attack that S5 and V4 can read. The results are also written to the version
folder's gates.json, as the candidate loop would.

Run: `source ~/.api_keys && uv run pytest -m live tests/live/test_gates_a_live.py -q -s`
"""

import json
import os

import pytest
from m1_helpers import fixture_candidate, pilot_config

from p2c_task_re.context import Context
from p2c_task_re.gates import derivability, provenance, uniqueness
from p2c_task_re.ledger import Ledger
from p2c_task_re.records import GateResult
from p2c_task_re.stages import adversary, critic

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("OPENAI_API_KEY")),
        reason="needs ANTHROPIC_API_KEY and OPENAI_API_KEY",
    ),
]

GATES = (("V1", provenance), ("V3", derivability), ("S6", adversary), ("S5", critic), ("V4", uniqueness))


def test_gates_on_the_hand_built_f4_example(tmp_path) -> None:
    cand = fixture_candidate(tmp_path)
    ledger = Ledger(tmp_path / "run" / "calls.jsonl", budget_usd=3.0)
    ctx = Context(cfg=pilot_config(), run_dir=tmp_path / "run", ledger=ledger)

    results: list[GateResult] = []
    for name, module in GATES:
        result = module.run(ctx, cand)
        results.append(result)
        (cand.dir / "gates.json").write_text(
            json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False) + "\n"
        )
        print(f"\n===== {name}: {'PASS' if result.passed else 'FAIL'}{' (fatal)' if result.fatal else ''}")
        print(f"summary: {result.summary}\ncost: ${result.cost_usd:.4f}")
        if result.feedback:
            print(f"feedback:\n{result.feedback}")
        assert result.gate == name

    v1, v3, s6, s5, v4 = results
    print("\n===== V3 votes")
    for k in v3.details["k_premises"]:
        print(
            f"{k['id']}: leaked {k['leaked_terms']}; "
            + "; ".join(f"{v['model']} {v['verdict']}" for v in k["votes"])
        )
        for vote in k["votes"]:
            print(f"    {vote['model']}: {vote['reason']}")
    for fork in v3.details["forks"]:
        print(f"step {fork['step']}: claim picked {fork['picks']}/{fork['samples']}")
        for vote in fork["votes"]:
            shown = f"{vote['model']} (claim as {vote['claim_shown_as']})"
            print(f"    {shown} -> {vote['picked']}: {vote['reason']}")
    attack = adversary.read_attack(cand.dir)
    print("\n===== S6 alternative")
    print(json.dumps(attack.alt_answer, indent=2, ensure_ascii=False))
    print(attack.alt_derivation)
    print("cases:", ", ".join(f"{case.kind}:{case.name}" for case in attack.cases))
    print("\n===== S5 checklist and issues")
    print(json.dumps(s5.details["checklist"], indent=2, ensure_ascii=False))
    for issue in s5.details["issues"]:
        print(f"- [{issue['severity']}] {issue['finding']} ({issue['category']}) at {issue['location']}")
        print(f"    problem: {issue['problem']}\n    fix: {issue['fix']}")
    print(f"gold vs facts: {s5.details['gold_vs_facts']}")
    print("\n===== V4 votes")
    for vote in v4.details["votes"]:
        print(f"{vote['model']} (gold as {vote['gold_shown_as']}) -> {vote['preferred']}: {vote['reason']}")
    calls = ledger.path.read_text(encoding="utf-8").splitlines()
    print(f"\n===== total ${ledger.spent():.4f} over {len(calls)} calls")

    assert v1.passed, v1.feedback
    assert s6.passed and (cand.dir / "answers" / "must_not_pass__no_rationale.json").exists()
    assert {case.name for case in attack.cases} >= set(adversary.required_cases(cand.recipe))
    assert len(v3.details["forks"]) == 3 and all(f["samples"] == 6 for f in v3.details["forks"])
    assert len(v4.details["votes"]) in (3, 4)  # 4 with the tie-break vote
    assert ledger.spent() < 3.0
