"""V2 well-posedness (PLAN §6 V2; docs/pipeline.md §3 row V2).

Is the target recoverable when the solver has the evidence itself? `run(ctx, cand)`:

1. Gold check. The gold envelope (tests/gold.json, what solution/solve.sh writes) graded in
   wellposed/gold/ with the full `stages.grading.judge_samples` (3), not the gating 1: it must reach
   s_judge ≥ 0.9, or the rubric does not credit its own gold. Cheapest first, so a failure here stops V2.
2. Open-book probe probes/openbook/: the task folder with the same tests/, its instruction.md gaining an
   `# Evidence` section before the question — the verbatim quotes of the facts the premises reveal, in
   premise order, then open_book.redacted, the target's own evidence with its withheld half redacted.
   Each `panel` model × `v2.samples_per_model` through `evaluate` (gates/difficulty.run_panel), into
   wellposed/openbook/<model>/<NN>/.

Pass: s_core = 1.0 on ≥ `pass_total` valid trials and on ≥ `pass_per_model` per model, with
≥ `min_valid_per_model` valid trials per model, and the gold check holds. Scoring s_core rather than s keeps
judge criteria from being made echo-satisfiable; for F5/F7 s_core is the judged core, so V2 there means
"every required entity recovered open-book". V2 does not test ambiguity; V4 does.

On a panel failure the feedback names the suspect (`suspect`): the core field or core criterion the trials
that missed the core most often got wrong while the gold got it right, with counts. When the panel misses
one judged core criterion and nothing else, the criterion more likely claims more than the evidence
licenses than the premises fall short (yield plan C3: 706358-f5-01 v4's four misses were all `k2`).

Too few valid trials after the retry is not a verdict on the task (PLAN §3: hold, never pass by default):
the result fails with no feedback, so no revision is spent on it. When an API failure left a held model's
trials invalid (`separation.api_failure`: the solver's or the judge's call failed), V2 raises llm.LLMError
instead and records nothing, so the candidate is left for a resume to retry rather than dropped.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from p2c_task_re import evaluate, llm
from p2c_task_re.config import V2Gate
from p2c_task_re.context import Context
from p2c_task_re.gates import difficulty
from p2c_task_re.gates.separation import api_failure, grade_fixed
from p2c_task_re.grading.grade import parse_answer
from p2c_task_re.records import Candidate, GateResult

GOLD_S_JUDGE = 0.9  # PLAN §6 V2: the gold rationale's s_judge on 3 judge repeats
EXCERPT_WORDS = 40  # how much of a wrong answer's rationale the feedback quotes


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Gold check, then the open-book panel (docs/pipeline.md §3 row V2)."""
    v2 = ctx.cfg.stages.gates.v2
    tag = f"{cand.tag}/V2"
    gold = gold_check(ctx, cand, tag=f"{tag}/gold")
    details: dict[str, Any] = {"gold": _gold_record(gold)}
    if gold["s_judge"] < GOLD_S_JUDGE:
        return GateResult(
            gate="V2",
            passed=False,
            summary=f"the gold scores s_judge {gold['s_judge']:.2f} < {GOLD_S_JUDGE} on its own rubric",
            feedback=_gold_feedback(gold, cand),
            details=details,
            cost_usd=ctx.ledger.spent(tag=f"{tag}/gold"),
        )

    instruction = difficulty.add_section(difficulty.read_instruction(cand.dir), "Evidence", evidence(cand))
    probe = difficulty.write_probe(cand, "openbook", instruction)
    folders = difficulty.run_panel(ctx, probe, cand.dir / "wellposed", k=v2.samples_per_model, tag=tag)
    per_model = {model: core_stats(paths) for model, paths in folders.items()}
    total = sum(stats["hits"] for stats in per_model.values())
    valid = sum(stats["valid"] for stats in per_model.values())
    held = [model for model, stats in per_model.items() if stats["valid"] < v2.min_valid_per_model]
    if failures := api_failures(path for model in held for path in folders[model]):
        raise llm.LLMError(f"{tag}: {len(failures)} panel trial(s) failed on the API call: {failures[0]}")
    passed = (
        not held
        and total >= v2.pass_total
        and all(stats["hits"] >= v2.pass_per_model for stats in per_model.values())
    )
    counts = ", ".join(f"{model} {stats['hits']}/{stats['valid']}" for model, stats in per_model.items())
    summary = (
        f"open-book core recovered on {total}/{valid} valid trials ({counts}); "
        f"gold s_judge {gold['s_judge']:.2f}"
    )
    details.update(
        per_model=per_model,
        hits=total,
        valid=valid,
        wrong_answers=wrong_answers(folders),
        suspect=suspect(gold, folders),
        probe="probes/openbook",
        trials="wellposed/openbook",
    )
    cost = ctx.ledger.spent(tag=f"{tag}/gold") + difficulty.panel_cost(ctx, tag, folders)
    if held:
        details["held"] = held
        return GateResult(
            gate="V2",
            passed=False,
            summary=f"held: fewer than {v2.min_valid_per_model} valid trials for {', '.join(held)} after one "
            f"retry; {summary}",
            details=details,
            cost_usd=cost,
        )
    return GateResult(
        gate="V2",
        passed=passed,
        summary=summary,
        feedback=None if passed else _panel_feedback(cand, per_model, details, v2),
        details=details,
        cost_usd=cost,
    )


def gold_check(ctx: Context, cand: Candidate, *, tag: str) -> dict[str, Any]:
    """tests/gold.json's envelope graded with the full judge samples; returns grading.json."""
    gold = json.loads((cand.dir / "tests" / "gold.json").read_text(encoding="utf-8"))
    envelope = {"answer": gold["answer"], "rationale": gold["rationale"]}
    trial = cand.dir / "wellposed" / "gold"
    return grade_fixed(ctx, cand.dir, trial, envelope, judging=ctx.judging(), tag=tag)


def evidence(cand: Candidate) -> str:
    """The `# Evidence` body: each revealed premise fact's verbatim quote, then the redacted target span."""
    seen: list[str] = []
    for premise in cand.recipe.premises:
        seen += [fact_id for fact_id in premise.fact_ids if fact_id not in seen]
    quotes = "\n\n".join(_quote(cand.facts.fact(fact_id).quote) for fact_id in seen)
    return (
        "The source passages the Background was written from, verbatim:\n\n"
        f"{quotes}\n\n"
        "The passage that reports the result in question, with the withheld part redacted:\n\n"
        f"{_quote(cand.recipe.open_book.redacted)}"
    )


def api_failures(paths: Iterable[Path]) -> list[str]:
    """The error.txt of each trial an API failure left invalid (`api_failure`)."""
    errors = [path / "error.txt" for path in paths if evaluate.finished_grading(path) is None]
    texts = [error.read_text(encoding="utf-8").strip() for error in errors if error.exists()]
    return [text for text in texts if api_failure(text)]


def core_stats(paths: list[Path]) -> dict[str, Any]:
    """One model's open-book trials: valid, refused, and `hits` — valid trials with s_core = 1.0."""
    gradings = [evaluate.finished_grading(path) for path in paths]
    valid = [grading for grading in gradings if grading is not None]
    return {
        "n": len(paths),
        "valid": len(valid),
        "refusals": sum(difficulty.refused(path) for path in paths),
        "hits": sum(float(grading["s_core"]) >= 1.0 for grading in valid),
    }


def wrong_answers(folders: dict[str, list[Path]]) -> list[dict[str, Any]]:
    """The valid trials that missed the core, grouped by what they got wrong, most frequent first; each
    group keeps one rationale excerpt."""
    groups: Counter[str] = Counter()
    excerpts: dict[str, str] = {}
    models: dict[str, Counter[str]] = {}
    for model, paths in folders.items():
        for path in paths:
            grading = evaluate.finished_grading(path)
            if grading is None or float(grading["s_core"]) >= 1.0:
                continue
            label = _what_was_wrong(grading)
            groups[label] += 1
            models.setdefault(label, Counter())[model] += 1
            excerpts.setdefault(label, _rationale_excerpt(path))
    return [
        {"wrong": label, "trials": count, "models": dict(models[label]), "excerpt": excerpts[label]}
        for label, count in groups.most_common()
    ]


def suspect(gold: dict[str, Any], folders: dict[str, list[Path]]) -> dict[str, Any] | None:
    """The core field (F1-F4, F6) or core criterion (F5, F7) that the valid trials missing the core most
    often got wrong while the gold got it right: `{"field", "missed", "misses", "models"}`, or None when no
    miss names one (every miss an unusable answer, say). A tie goes to the field met first."""
    gold_right = {entry["field"] for entry in gold.get("core_detail", []) if entry.get("correct")}
    missed: Counter[str] = Counter()
    models: dict[str, Counter[str]] = {}
    misses = 0
    for model, paths in folders.items():
        for path in paths:
            grading = evaluate.finished_grading(path)
            if grading is None or float(grading["s_core"]) >= 1.0:
                continue
            misses += 1
            for entry in grading.get("core_detail", []):
                if not entry.get("correct") and entry["field"] in gold_right:
                    missed[entry["field"]] += 1
                    models.setdefault(entry["field"], Counter())[model] += 1
    if not missed:
        return None
    field, count = missed.most_common(1)[0]
    return {"field": field, "missed": count, "misses": misses, "models": dict(models[field])}


def _what_was_wrong(grading: dict[str, Any]) -> str:
    """The core fields a trial got wrong, as `field: answer (gold …)`, or why it scored no core at all."""
    wrong = [
        f"{entry['field']}: {entry['answer']} (gold {entry['gold']})"
        for entry in grading.get("core_detail", [])
        if not entry.get("correct")
    ]
    if wrong:
        return "; ".join(wrong)
    if grading["status"] == "invalid_answer":
        return "no usable answer (a refusal, or not one JSON object)"
    return f"no core credit ({grading['status']})"


def _rationale_excerpt(trial_dir: Path) -> str:
    answer = trial_dir / "answer.json"
    parsed = parse_answer(answer.read_text(encoding="utf-8")) if answer.exists() else None
    if parsed is None:
        return ""
    words = parsed.rationale.split()
    return " ".join(words[:EXCERPT_WORDS]) + (" …" if len(words) > EXCERPT_WORDS else "")


def _gold_record(gold: dict[str, Any]) -> dict[str, Any]:
    return {
        "s": gold["s"],
        "s_core": gold["s_core"],
        "s_judge": gold["s_judge"],
        "not_credited": [c["id"] for c in gold["criteria"] if c["points"] > 0 and c["verdict"] != "yes"],
        "trial": "wellposed/gold",
    }


def _gold_feedback(gold: dict[str, Any], cand: Candidate) -> str:
    texts = {c["id"]: c["text"] for c in cand.recipe.criteria}
    missed = _gold_record(gold)["not_credited"]
    lines = [
        f"V2 gold check: the gold rationale scores s_judge {gold['s_judge']:.2f} on its own rubric "
        f"(3 judge samples; it must reach {GOLD_S_JUDGE}). The judge did not credit:"
    ]
    lines += [f"- {criterion_id} — {texts.get(criterion_id, '')}" for criterion_id in missed]
    lines.append("Make the gold rationale state each of these explicitly, or reword the criterion it misses.")
    return "\n".join(lines)


def _panel_feedback(
    cand: Candidate, per_model: dict[str, dict[str, Any]], details: dict[str, Any], v2: V2Gate
) -> str:
    counts = ", ".join(f"{model} {stats['hits']}/{stats['valid']}" for model, stats in per_model.items())
    hits = sum(stats["hits"] for stats in per_model.values())
    lines = [
        "V2 underspecified: even shown the source passages of every premise and the target's own evidence "
        f"with the answer redacted, the panel recovered the core on {hits} valid trials ({counts}); it "
        f"must on {v2.pass_total} in all and {v2.pass_per_model} per model. "
        "What the panel answered instead:"
    ]
    for group in details["wrong_answers"]:
        lines.append(f"- {group['wrong']} — {group['trials']} trial(s)")
        if group["excerpt"]:
            lines.append(f'  e.g. "{group["excerpt"]}"')
    found = details["suspect"]
    if found is None:
        lines.append(
            "The premises do not pin down the gold: add or sharpen the premise that excludes these answers, "
            "or re-key the gold if the evidence supports one of them."
        )
        return "\n".join(lines)

    by_model = ", ".join(f"{model} {n}" for model, n in found["models"].items())
    tally = f"in {found['missed']} of the {found['misses']} trials that missed the core ({by_model})"
    if cand.recipe.core.get("type") == "judged":
        texts = {c["id"]: c["text"] for c in cand.recipe.criteria}
        lines.append(
            f"Suspect: core criterion {found['field']} — {texts.get(found['field'], '')} — was not "
            f"satisfied {tally}, while the gold satisfies it. If the panel otherwise recovered the gold, "
            "the criterion likely asks for more than the revealed evidence licenses: narrow it to what the "
            "evidence shows, or move the unlicensed part to a criterion that is not core. Otherwise add or "
            "sharpen the premise that settles it."
        )
    else:
        lines.append(
            f"Suspect: core field `{found['field']}` was wrong {tally}, while the gold has it right. The "
            "premises do not pin it down: add or sharpen the premise that settles it, or re-key the gold if "
            "the evidence supports the panel's value."
        )
    return "\n".join(lines)


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.strip().splitlines())
