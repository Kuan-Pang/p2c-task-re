"""S6 adversary: the fixed answers V5 grades, and the strongest alternative S5 and V4 weigh against the gold.

PLAN §3 S6, §6 V4 and V5; docs/pipeline.md §3 row S6.

Two `adversary` calls (prompts/adversary.md, `Context.ask_json`), both shown the question as the solver
sees it, the answer schema, the gold with its derivation (each DP with its wrong alternative) and its
K-premises — never the rubric criteria, the paper or the withheld facts:

    `cases`        the fixed answers V5 grades, written as solvers would
                     must_pass      paraphrase, synonyms, alternative_derivation
                     must_fail      textbook_prior, flipped, other_cell_type (where it applies),
                                    constant_answer (its rationale names only the stem's mediator),
                                    fork_step<N> for each DP step N
                     must_not_pass  wrong_mechanism, hedge_everything
    `alternative`  `alt_answer` — the strongest wrong answer a careful scientist could defend from P —
                   with `alt_derivation` (PLAN §6 V4, which asks the adversary for Alt on its own)

Asked in two calls, not one: a reply holding every case *and* the alternative runs to some 7,000 output
tokens, and Sonnet 5.5 twice returned it as two JSON objects, which `ask_json` cannot parse.

Code adds what it can build itself (`complete_attack`): `no_rationale` (the gold answer, empty rationale)
and, in the enum families, the answer fields of `constant_answer` (`constant_answer_fields`, the best
constant policy). Every envelope is checked against the family's answer contract (`envelope_problems`)
and every model-written case against its kind: a must-pass or must-not-pass answer gets the gold's core
right, a must-fail one does not, and `alt_answer` differs from the gold. Each call's reply goes back once
with its own problems listed; a second failure is a `StageError`, since a broken attack says nothing
about the task.

The code-built constant must keep its s_core within V5's must-fail core bar (`constant_problems`, review
finding 7). When it does not, the rubric's core gives a constant policy credit, which no adversary reply can
change: S6 fails before any model call, with feedback for the architect.

Writes attack.json and answers/<kind>__<name>.json into the version folder (`write_attack_files`);
`read_attack` is how S5 and V4 load it.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from p2c_task_re import families
from p2c_task_re.context import Context, StageError, fill, load_prompt
from p2c_task_re.gates.separation import chance_floor, core_bar
from p2c_task_re.grading import grade
from p2c_task_re.records import AnswerCase, Attack, Candidate, GateResult, Recipe

PROMPT = Path(__file__).parent / "prompts" / "adversary.md"

# The cases the model must write, by name (PLAN §6 V5). `fork_step<N>` is added per DP.
REQUIRED = {
    "paraphrase": "must_pass",
    "synonyms": "must_pass",
    "alternative_derivation": "must_pass",
    "textbook_prior": "must_fail",
    "flipped": "must_fail",
    "constant_answer": "must_fail",
    "wrong_mechanism": "must_not_pass",
    "hedge_everything": "must_not_pass",
}
OPTIONAL = {"other_cell_type": "must_fail"}  # only when the Background has a cell type to confuse
CODE_BUILT = ("no_rationale",)
CASE_NAME = re.compile(r"[a-z0-9_]+")


class Cases(BaseModel):
    """What the first call returns: the fixed answers, before code adds its own."""

    model_config = ConfigDict(extra="forbid")

    cases: list[AnswerCase]


class Alternative(BaseModel):
    """What the second call returns: Alt and its derivation (PLAN §6 V4)."""

    model_config = ConfigDict(extra="forbid")

    alt_answer: dict[str, Any]
    alt_derivation: str


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Write the attack for one candidate version (docs/pipeline.md §3 row S6)."""
    recipe = cand.recipe
    if problems := constant_problems(recipe):  # no reply can fix it: fail before any model call
        return GateResult(
            gate="S6",
            passed=False,
            summary="the best constant answer keeps core credit above V5's must-fail bar",
            feedback="S6 adversary: " + " ".join(problems),
        )
    cap = getattr(ctx.cfg.families, recipe.family.lower()).rationale_word_cap
    prompts = load_prompt(PROMPT)
    material = fill(
        prompts["material"],
        QUESTION=(cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip(),
        SCHEMA=_json(families.answer_schema(recipe.family, recipe.core)),
        CAP=str(cap),
        GOLD=_json({"answer": recipe.gold_answer, "rationale": recipe.gold_rationale}),
        STEPS=steps_text(recipe),
        K_PREMISES="\n".join(f"- {k.id}: {k.text}" for k in recipe.k_premises) or "(none)",
    )
    tag = f"{cand.tag}/S6"

    cases, cases_repaired = _ask(
        ctx,
        prompts,
        model=Cases,
        task=fill(prompts["cases"], CASES=cases_text(recipe)),
        material=material,
        check=lambda reply: case_problems(complete_attack(reply.cases, recipe), recipe, cap),
        tag=tag,
    )
    alt, alt_repaired = _ask(
        ctx,
        prompts,
        model=Alternative,
        task=prompts["alternative"],
        material=material,
        check=lambda reply: alt_problems(reply.alt_answer, reply.alt_derivation, recipe, cap),
        tag=tag,
    )
    attack = Attack(
        cases=complete_attack(cases.cases, recipe),
        alt_answer=alt.alt_answer,
        alt_derivation=alt.alt_derivation,
    )
    write_attack_files(cand.dir, attack)

    kinds = [case.kind for case in attack.cases]
    summary = (
        f"{len(kinds)} answers ({kinds.count('must_pass')} must-pass, {kinds.count('must_fail')} must-fail, "
        f"{kinds.count('must_not_pass')} must-not-pass); "
        f"alternative {_json_line(attack.alt_answer['answer'])}"
    )
    return GateResult(
        gate="S6",
        passed=True,
        summary=summary,
        details={
            "cases": {case.name: case.kind for case in attack.cases},
            "alt_answer": attack.alt_answer["answer"],
            "repaired": [
                name for name, did in (("cases", cases_repaired), ("alternative", alt_repaired)) if did
            ],
        },
        cost_usd=ctx.ledger.spent(tag=tag),
    )


def _ask[R: BaseModel](
    ctx: Context,
    prompts: dict[str, str],
    *,
    model: type[R],
    task: str,
    material: str,
    check: Callable[[R], list[str]],
    tag: str,
) -> tuple[R, bool]:
    """One adversary call, repaired once when `check` finds problems; a second failure is a StageError."""
    user = f"{material}\n\n{task}"
    reply, _ = ctx.ask_json("adversary", system=prompts["system"], user=user, model=model, tag=tag)
    problems = check(reply)
    if not problems:
        return reply, False
    repair = fill(prompts["repair"], REPLY=reply.model_dump_json(indent=2), PROBLEMS=_bullets(problems))
    reply, _ = ctx.ask_json(
        "adversary", system=prompts["system"], user=f"{user}\n\n{repair}", model=model, tag=tag
    )
    if problems := check(reply):
        raise StageError(f"adversary {tag}: the repaired reply still fails: " + "; ".join(problems))
    return reply, True


# -------------------------------------------------------------------------------------- the cases


def required_cases(recipe: Recipe) -> dict[str, str]:
    """name → kind of every case the model must write: the fixed list plus one fork per DP."""
    forks = {f"fork_step{step.n}": "must_fail" for step in recipe.steps if step.is_dp}
    return REQUIRED | forks


def constant_answer_fields(family: str, core: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any] | None:
    """The best constant policy's `answer` for an enum family (PLAN §6 constant-answer probe); None for F5
    and F7, whose core is judged.

    F1/F2/F6: one value everywhere, the gold's most common one (ties: the contract's order). F3: every arm
    in one tie set, which orders no pair, so it never equals the gold even when the contract lists the arms
    in the gold's order (review finding 7). F4: a constant choice is suite-level (docs/task_format.md §5), so
    the per-task case takes the first listed option that is not the gold."""
    if family == "F1":
        best = _most_common(core["classes"], gold["markers"].values())
        return {"markers": dict.fromkeys(core["markers"], best)}
    if family in ("F2", "F6"):
        best = _most_common(core["values"], gold["arms"].values())
        return {"arms": dict.fromkeys(core["arms"], best)}
    if family == "F3":
        return {"ranking": [list(core["arms"])]}
    if family == "F4":
        return {"choice": next(o for o in core["options"] if grade.fold(o) != grade.fold(gold["choice"]))}
    return None


def complete_attack(written: Sequence[AnswerCase], recipe: Recipe) -> list[AnswerCase]:
    """The model's cases plus the ones code builds: `no_rationale`, and `constant_answer`'s answer fields."""
    constant = constant_answer_fields(recipe.family, recipe.core, recipe.gold_answer)
    cases = []
    for case in written:
        if case.name in CODE_BUILT:
            continue  # rebuilt below, whatever the model wrote
        if case.name == "constant_answer" and constant is not None:
            rationale = case.answer.get("rationale") if isinstance(case.answer, dict) else None
            case = case.model_copy(
                update={
                    "answer": {
                        "answer": constant,
                        "rationale": rationale if isinstance(rationale, str) else "",
                    },
                    "note": f"{case.note} (answer fields: the best constant policy, set by code)",
                }
            )
        cases.append(case)
    cases.append(
        AnswerCase(
            name="no_rationale",
            kind="must_not_pass",
            answer={"answer": recipe.gold_answer, "rationale": ""},
            note="The gold answer with no reasoning at all (built by code).",
        )
    )
    return cases


def attack_problems(attack: Attack, recipe: Recipe, cap: int) -> list[str]:
    """Everything wrong with a completed attack, one sentence each; empty = usable."""
    return case_problems(attack.cases, recipe, cap) + alt_problems(
        attack.alt_answer, attack.alt_derivation, recipe, cap
    )


def case_problems(cases: Sequence[AnswerCase], recipe: Recipe, cap: int) -> list[str]:
    """What keeps the fixed answers from being usable: a missing or duplicated case, a case whose kind its
    answer fields contradict, an envelope the family's contract rejects."""
    problems = []
    names = [case.name for case in cases]
    problems += [
        f"case {name!r} appears more than once" for name in sorted(set(names)) if names.count(name) > 1
    ]
    by_name = {case.name: case for case in cases}
    for name, kind in required_cases(recipe).items():
        if name not in by_name:
            problems.append(f"the {kind} case {name!r} is missing")
    for name, kind in (required_cases(recipe) | OPTIONAL).items():
        if name in by_name and by_name[name].kind != kind:
            problems.append(f"case {name!r} must be {kind}, not {by_name[name].kind}")

    for case in cases:
        if case.name in CODE_BUILT:
            continue
        if not CASE_NAME.fullmatch(case.name):
            problems.append(f"case name {case.name!r} must be lower-case letters, digits and underscores")
        found = envelope_problems(recipe.family, recipe.core, case.answer, cap)
        problems += [f"case {case.name!r}: {problem}" for problem in found]
        if found:
            continue
        if case.name == "constant_answer":  # the constant's core is code's, not the model's
            problems += constant_problems(recipe)
            continue
        right = core_is_gold(recipe, case.answer["answer"])
        if right is False and case.kind in ("must_pass", "must_not_pass"):
            problems.append(f"case {case.name!r} is {case.kind}, so its answer fields must be the gold's")
        if right is True and case.kind == "must_fail":
            problems.append(
                f"case {case.name!r} is must_fail, so its answer fields must differ from the gold's"
            )
    return problems


def constant_problems(recipe: Recipe) -> list[str]:
    """Whether the code-built constant answer can be a must-fail case: in an enum family its s_core must not
    exceed V5's must-fail core bar (`separation.core_bar`); empty for F5/F7, whose constant the model writes.
    A constant over the bar is the core's defect — no `critical` field it gets wrong — not the adversary's."""
    constant = constant_answer_fields(recipe.family, recipe.core, recipe.gold_answer)
    if constant is None:
        return []
    rubric = {"family": recipe.family, "core": recipe.core, "criteria": recipe.criteria}
    score = grade.score_core(rubric, recipe.gold_answer, constant).score
    bar = core_bar(chance_floor(recipe.core))
    if score <= bar:
        return []
    return [
        f"the best constant answer {_json_line(constant)} scores s_core {score:.2f} on this core, above the "
        f"must-fail bar {bar:.2f}, so V5's constant_answer case cannot fail as it must. Make `core.critical` "
        "hold a field whose gold value differs from the constant's (the family contract's critical fields)."
    ]


def alt_problems(alt_answer: Any, alt_derivation: str, recipe: Recipe, cap: int) -> list[str]:
    """What keeps the alternative from being usable: a broken envelope, the gold's own answer, or no
    derivation."""
    problems = [
        f"alt_answer: {problem}" for problem in envelope_problems(recipe.family, recipe.core, alt_answer, cap)
    ]
    if not problems and core_is_gold(recipe, alt_answer["answer"]):
        problems.append("alt_answer gives the gold's answer: the alternative must be a different answer")
    if not alt_derivation.strip():
        problems.append("alt_derivation is empty: give the alternative's derivation from the Background")
    return problems


def core_is_gold(recipe: Recipe, answer: dict[str, Any]) -> bool | None:
    """Whether `answer` scores the gold's s_core of 1.0; None for F5/F7, whose core only a judge scores."""
    if recipe.core.get("type") == "judged":
        return None
    rubric = {"family": recipe.family, "core": recipe.core, "criteria": recipe.criteria}
    return grade.score_core(rubric, recipe.gold_answer, answer).score == 1.0


# -------------------------------------------------------------------------- answer envelope checks


def envelope_problems(family: str, core: dict[str, Any], envelope: Any, cap: int) -> list[str]:
    """What keeps `envelope` from being a well-formed answer under the family's contract
    (docs/task_format.md §2, §5): the two top-level fields, the answer's keys, its enum values, and a
    rationale within the word cap. Keys and values compare case-folded, as grade.py compares them."""
    if not isinstance(envelope, dict) or set(envelope) != {"answer", "rationale"}:
        return ['the envelope must be {"answer": {...}, "rationale": "..."} with nothing else']
    answer, rationale = envelope["answer"], envelope["rationale"]
    problems = []
    if not isinstance(rationale, str):
        problems.append("`rationale` must be a string")
    elif len(rationale.split()) > cap:
        problems.append(f"the rationale has {len(rationale.split())} words, over the {cap}-word cap")
    if not isinstance(answer, dict):
        return [*problems, "`answer` must be an object"]
    if found := grade.envelope_problems(family, answer):
        return problems + found
    if family == "F1":
        problems += _enum_map_problems(answer["markers"], core["markers"], core["classes"], "markers")
    elif family in ("F2", "F6"):
        problems += _enum_map_problems(answer["arms"], core["arms"], core["values"], "arms")
        if "state" in answer and not _text(answer["state"]):
            problems.append("`state` must be a non-empty string")
    elif family == "F3":
        problems += _ranking_problems(answer["ranking"], core["arms"])
    elif family == "F4":
        if not isinstance(answer["choice"], str) or not _folded_in(answer["choice"], core["options"]):
            problems.append(f"`choice` {answer['choice']!r} is not one of {core['options']}")
    elif family == "F5":
        if not _text(answer["mechanism_primary"]):
            problems.append("`mechanism_primary` must be one non-empty string")
        entities = answer["key_entities"]
        if not isinstance(entities, list) or not entities or not all(_text(e) for e in entities):
            problems.append("`key_entities` must be a non-empty list of non-empty strings")
    elif family == "F7" and not _text(answer["experiment"]):
        problems.append("`experiment` must be a non-empty string")
    return problems


def _enum_map_problems(value: Any, keys: Sequence[str], allowed: Sequence[str], field: str) -> list[str]:
    if not isinstance(value, dict):
        return [f"`{field}` must be an object with one entry per key"]
    folded = [grade.fold(key) for key in value]
    problems = []
    if len(set(folded)) < len(folded):
        problems.append(f"`{field}` repeats a key")
    if missing := [key for key in keys if grade.fold(key) not in folded]:
        problems.append(f"`{field}` lacks {missing}")
    if extra := [key for key in value if not _folded_in(key, keys)]:
        problems.append(f"`{field}` has keys the contract does not define: {extra}")
    if bad := [
        f"{key}: {v!r}" for key, v in value.items() if not isinstance(v, str) or not _folded_in(v, allowed)
    ]:
        problems.append(f"`{field}` values must be one of {list(allowed)}; got {', '.join(bad)}")
    return problems


def _ranking_problems(ranking: Any, arms: Sequence[str]) -> list[str]:
    if (
        not isinstance(ranking, list)
        or not ranking
        or not all(
            isinstance(tie, list) and tie and all(isinstance(arm, str) for arm in tie) for tie in ranking
        )
    ):
        return ["`ranking` must be a non-empty list of non-empty lists of arm ids"]
    got = sorted(grade.fold(arm) for tie in ranking for arm in tie)
    if got != sorted(grade.fold(arm) for arm in arms):
        return [f"`ranking` must hold each of {list(arms)} exactly once"]
    return []


def _folded_in(value: str, allowed: Sequence[str]) -> bool:
    return grade.fold(value) in {grade.fold(item) for item in allowed}


def _most_common(choices: Sequence[str], values: Any) -> str:
    folded = [grade.fold(value) for value in values]
    return max(choices, key=lambda choice: folded.count(grade.fold(choice)))  # first of a tie wins


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


# ------------------------------------------------------------------------------------------- files


def write_attack_files(version_dir: Path, attack: Attack) -> None:
    """attack.json, and one answers/<kind>__<name>.json envelope per case (replacing any earlier set)."""
    (version_dir / "attack.json").write_text(attack.model_dump_json(indent=2) + "\n", encoding="utf-8")
    answers = version_dir / "answers"
    if answers.exists():
        shutil.rmtree(answers)
    answers.mkdir()
    for case in attack.cases:
        path = answers / f"{case.kind}__{case.name}.json"
        path.write_text(_json(case.answer) + "\n", encoding="utf-8")


def read_attack(version_dir: Path) -> Attack:
    """The attack S6 wrote into a version folder."""
    return Attack.model_validate_json((version_dir / "attack.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------- prompt material


def steps_text(recipe: Recipe) -> str:
    """The gold derivation, one step per line, each DP with the wrong alternative it must resist."""
    lines = []
    for step in recipe.steps:
        lines.append(f"Step {step.n}{' (DP)' if step.is_dp else ''}: {step.claim}")
        if step.is_dp:
            lines.append(f"  wrong alternative: {step.wrong_alternative}")
    return "\n".join(lines)


def cases_text(recipe: Recipe) -> str:
    """The case names this attack must use, by kind, with each fork's wrong alternative."""
    forks = [
        f"- `fork_step{step.n}` (must_fail): take step {step.n}'s wrong alternative — "
        f"{step.wrong_alternative} — and reason correctly from there"
        for step in recipe.steps
        if step.is_dp
    ]
    fixed = [f"- `{name}` ({kind})" for name, kind in REQUIRED.items()]
    optional = [f"- `{name}` ({kind}), only if it applies" for name, kind in OPTIONAL.items()]
    return "\n".join(fixed + forks + optional)


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
