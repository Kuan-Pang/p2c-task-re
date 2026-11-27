"""Build the definitions-only variant of a finished dataset: premises hidden, definitions kept.

    uv run python scripts/keep_definitions.py <sources.json> <out_dir> <work_dir> [--only id,id]
        [--budget USD] [--rounds N] [--force]

sources.json maps each task id to {"task": <dataset task folder>, "candidate": <run>/candidates/<id>/v<N>}
(the file `hide_premises.py` reads). Each output folder is the task folder as shipped (same rubric and gold)
with the body of `# Background` cut down to what the contract below keeps, and tests/question.md rewritten to
the new instruction.md without its canary line, so the judge reads the question the solver gets and not the
premises the cut removed (a repackaged rewardkit or oracle source is refused: its baked judge prompts would
keep them). Nothing is written into the source folders. Unlike `hide_premises.py`, which swaps the whole
Background for one line and so loses the definitions of the options a question asks about, this keeps every
definition.

The contract. The Background is cut to the minimum a solver needs to know what is being asked.
  kept     the system and conditions of the asked-about experiment; the definition of every intervention,
           option, arm, marker and hypothesis the Question or Answer format names; for a backward question,
           the observed outcome of every arm (the data the question asks about); the referent of anything
           the Question points at
  dropped  the paper's other experiments (results, design and readouts alike), mechanism and
           interpretation, general-knowledge premises

How. The shipped Background is cut into units (sentences and list items) that rejoin to it exactly. A tagger
model marks each unit keep / drop / rewrite; a rewrite may only cut a unit down or repair a reference, and may
use only the unit's own words plus a short list of function words, so nothing new can enter. Then three
checks: mechanical (provenance of every kept word, every answer id described, sections other than the
Background byte-identical), an audit by a second model that sees the shipped Background and the tagger's
actions, and a blind reading by that second model of the new instruction alone. Anything they object to goes
back to the tagger, up to --rounds times; what is still open is listed per task in manifest.json.

Writes <out_dir>/<task>/..., <out_dir>/manifest.json, and in <work_dir>: calls.jsonl (the spend ledger),
<task>.json (every round's model answers, stamped with CONTRACT_VERSION; a finished task is redone only with
--force or after that stamp is bumped) and review.md (shipped
Background, kept Background and open issues per task, for a human reading).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from p2c_task_re.gates.difficulty import _background, replace_background
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import LLMError, RoleSpec, complete
from p2c_task_re.run import TASK_FILES
from p2c_task_re.stages.package import strip_canary

PRICE = {"input": 2.0, "output": 10.0}
TAGGER = RoleSpec(provider="anthropic", model="claude-sonnet-5-5", price_per_mtok=PRICE)
CHECKER = RoleSpec(provider="openai", model="gpt-6.1-sol", price_per_mtok=PRICE)
ROUNDS = 3
# Words a rewrite may add to a unit's own: enough to turn a clause into a sentence, not to state a fact.
_ADDABLE = (
    "a an the is are was were be been in of to with and or that which by for as at on from each one this "
    "these those it its their here below following given used applied called named denotes means refers "
    "either both two three four five six measured assessed scored"
)
WORD = re.compile(r"[A-Za-z0-9]+")
# A sentence ends at . ! ? followed by space and a capital, a digit, a bracket, a bold mark or a code mark.
SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bFig\.)(?<!\bal\.)[ \t]+(?=[A-Z0-9(\[*`])"
)

CONTRACT = """\
You are preparing the "definitions-only" copy of a benchmark question about a perturbation-biology
experiment. The question has a Background, a Question and an Answer format. In this copy the Background is
cut to the minimum a solver needs in order to know WHAT IS BEING ASKED. It must keep every definition the
Question depends on and lose every premise that helps to answer it.

The test for each sentence: would the Question or the Answer format be unclear, ambiguous or undefined
without it? If not, drop it.

KEEP
- the system and conditions of the experiment the Question asks about: cells or model, species, genotype or
  construct, comparator or control, timing, and how the readouts the Question names were measured;
- the definition of every intervention, option, arm, marker, group and hypothesis that the Question or the
  Answer format names, including what every id and abbreviation stands for, and of any term a kept sentence
  itself uses;
- a reagent's identity (what it is, its established class), as opposed to what this study found it does;
- the expansion of an abbreviation or label that the Question or a kept sentence uses, wherever the
  Background gives it (cut that sentence down to the expansion if it also states a result);
- {direction_rule}
- the referent of anything the Question points at: if the Question refers to a thing or a statement that
  only the Background describes, keep the sentence that describes it;
- an intervention, arm, group or comparator that the Question depends on but that the Background names only
  inside result sentences: cut one such sentence down to the statement of what was done.

DROP
- the paper's other experiments, whole: their results and also their design and readouts. A sentence about a
  supporting experiment is dropped, not rewritten into "X was measured in Y";
- mechanism and interpretation: why something happens, what it implies, what it shows;
- general-knowledge premises: what a gene, protein, pathway, drug class or cell type typically does.

A kept sentence says what something IS, what was DONE, or what was MEASURED in the asked-about experiment.
It never says what HAPPENED or WHY, apart from the outcomes named above.

REWRITE only when a needed definition sits inside a sentence that also states a result, or when a kept
sentence points at something that is being dropped ("as above", "these results"). A rewrite may only cut the
sentence down or repair a reference: use the sentence's own words, plus plain function words. Never add a
fact, a number or a name that the sentence does not contain. A rewrite must still be a complete sentence
(or a complete list item): add "is", "are", "was" or "were" where the cut leaves no verb. If what would
remain adds nothing the Question does not already say, drop the unit instead."""

DIRECTION_RULE = {
    "backward arm_enum": "this is a MATCHING question (it asks which intervention produced each outcome): "
    "keep the observed outcome of every arm, in full, with its id; those outcomes are the data of the "
    "question. Keep the definition of every intervention and no result about any intervention;",
    "backward choice": "this question gives ONE observed outcome and asks which of several candidate "
    "perturbations produced it: keep that one observed outcome in full, and the definition of every "
    "candidate (what was done, to what, against which comparator). Keep no result reported for any "
    "candidate: those results are the premises;",
    "forward": "this is a FORWARD question (it asks what an intervention does): keep the description of the "
    "intervention and its comparator. Keep no result at all;",
    "none": "this question asks for a mechanism or an experiment: keep the statement of each hypothesis or "
    "of the thing to be explained only as far as the Question itself refers to it. Keep no other result;",
}

TAG_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["units"],
    "properties": {
        "units": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["i", "action", "text", "why"],
                "properties": {
                    "i": {"type": "integer"},
                    "action": {"type": "string", "enum": ["keep", "drop", "rewrite"]},
                    "text": {"type": "string"},
                    "why": {"type": "string"},
                },
            },
        }
    },
}
AUDIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["objections"],
    "properties": {
        "objections": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["i", "should_be", "problem"],
                "properties": {
                    "i": {"type": "integer"},
                    "should_be": {"type": "string", "enum": ["keep", "drop", "rewrite"]},
                    "problem": {"type": "string"},
                },
            },
        }
    },
}
BLIND_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["well_posed", "undefined", "dangling", "states_results"],
    "properties": {
        "well_posed": {"type": "string", "enum": ["yes", "partly", "no"]},
        "undefined": {"type": "array", "items": {"type": "string"}},
        "dangling": {"type": "array", "items": {"type": "string"}},
        "states_results": {"type": "array", "items": {"type": "string"}},
    },
}


def split_units(body: str) -> list[dict]:
    """Cut a Background body into units with their separators; joining text + sep gives the body back."""
    units: list[dict] = []
    for line in re.split(r"(\n+)", body):
        if not line:
            continue
        if line.startswith("\n"):
            if units:
                units[-1]["sep"] += line
            continue
        pieces = SENTENCE_END.split(line) if not re.match(r"\s*([-*]|\d+\.)\s", line) else [line]
        gaps = [m.group(0) for m in SENTENCE_END.finditer(line)] if len(pieces) > 1 else []
        for k, piece in enumerate(pieces):
            units.append({"text": piece, "sep": gaps[k] if k < len(gaps) else ""})
    assert "".join(u["text"] + u["sep"] for u in units) == body, "units do not rejoin to the Background"
    return units


def words(text: str) -> list[str]:
    """Lower-cased alphanumeric runs with a crude stem, so "cause" and "causes" count as one word."""
    return [re.sub(r"(ing|ed|es|s|e)$", "", w.lower()) or w.lower() for w in WORD.findall(text)]


FUNCTION_WORDS = set(words(_ADDABLE))


def assemble(units: list[dict], actions: dict[int, dict]) -> str:
    """The kept Background: kept and rewritten units in order, with the shipped separators."""
    out = []
    for i, unit in enumerate(units):
        act = actions.get(i, {"action": "drop"})
        if act["action"] == "drop":
            # a dropped unit still ends its paragraph, so the next kept unit does not run into the last one
            if out and "\n" in unit["sep"] and not out[-1].endswith("\n"):
                out.append(unit["sep"])
            continue
        out.append(
            (act["text"].strip() if act["action"] == "rewrite" else unit["text"]) + (unit["sep"] or " ")
        )
    text = re.sub(r"[ \t]+\n", "\n", "".join(out))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def answer_ids(recipe: dict) -> list[str]:
    core = recipe["core"]
    return [str(v) for key in ("values", "arms", "options", "markers") for v in core.get(key) or []]


DASHES = "\u2014\u2013-"


def described(ident: str, text: str) -> bool:
    """Whether `text` says what the id is: the id followed by a description, or a description then (id)."""
    e = re.escape(ident)
    after = e + r"`?\*{0,2}\s*[:(" + DASHES + "]"
    return bool(re.search(after, text) or re.search(r"\(\s*`?" + e + r"`?\s*\)", text))


def mechanical(units, actions, recipe, kept: str, question: str, shipped_body: str) -> list[str]:
    """Problems a program can see: rewrite provenance, an id whose description was lost, an empty result."""
    problems = []
    for i, act in actions.items():
        if act["action"] != "rewrite":
            continue
        own = set(words(units[i]["text"]))
        new = [w for w in words(act["text"]) if w not in own and w not in FUNCTION_WORDS]
        if new:
            problems.append(f"unit {i}: the rewrite adds words the unit does not contain: {sorted(set(new))}")
        if not act["text"].strip():
            problems.append(f"unit {i}: empty rewrite; use drop")
    for ident in answer_ids(recipe):
        if described(ident, shipped_body) and not described(ident, kept + "\n" + question):
            problems.append(
                f"the shipped Background describes the answer id `{ident}`; the kept one does not"
            )
    if not kept:
        problems.append("nothing was kept")
    return problems


def numbered(units: list[dict]) -> str:
    return "\n".join(f"[{i}] {u['text']}" for i, u in enumerate(units))


def ask(spec, prompt, schema, ledger, role, tag) -> dict:
    """One schema'd call; a refusal or an unparsable answer raises: it is recorded, not worked around."""
    done = complete(spec, prompt, role=role, schema=schema, ledger=ledger, tag=tag)
    if done.refusal:
        raise LLMError(f"{spec.model} refused ({done.refusal_category}) for {tag}")
    if done.parsed is None:
        raise LLMError(f"{spec.model} returned no JSON for {tag} (stop: {done.stop_reason})")
    return done.parsed


# Stamped on every build record. Bump it whenever CONTRACT, DIRECTION_RULE or a prompt in build_one changes:
# records made under another stamp are redone, so one dataset never mixes two wordings of the contract.
CONTRACT_VERSION = "3de602d07e15"


def refuse_repackaged(task: Path) -> None:
    """A rewardkit or oracle task holds judge prompts with the uncut question set in; only question.md is
    rewritten here, so its judge would still see the premises. Give the stages.package dataset instead."""
    if baked := sorted(str(p) for p in (task / "tests").glob("*/judge_prompt.md")):
        raise SystemExit(f"{task} is a repackaged task (it has {baked[0]}); give the stages.package dataset")


def build_one(task_id: str, source: dict, work: Path, ledger: Ledger, rounds: int) -> dict:
    refuse_repackaged(Path(source["task"]))
    cache = work / f"{task_id}.json"
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("script_version") == CONTRACT_VERSION:
            return cached
    shipped = (Path(source["task"]) / "instruction.md").read_text(encoding="utf-8")
    recipe = json.loads((Path(source["candidate"]) / "recipe.json").read_text(encoding="utf-8"))
    body = _background(shipped).group("body").strip()
    rest = shipped[_background(shipped).end() :]  # the Question and the Answer format, as shipped
    question = rest.split("# Answer format")[0]
    units = split_units(body)
    direction = recipe.get("direction") or "none"
    kind = f"{direction} {recipe['core']['type']}" if direction == "backward" else direction
    contract = CONTRACT.format(direction_rule=DIRECTION_RULE[kind])
    record = {
        "task_id": task_id,
        "script_version": CONTRACT_VERSION,
        "family": recipe["family"],
        "direction": direction,
        "units": units,
        "rounds": [],
    }
    feedback = ""
    actions: dict[int, dict] = {}
    for n in range(1, rounds + 1):
        prompt = (
            f"{contract}\n\nThe rest of the question, which is NOT changed:\n\n{rest.strip()}\n\n"
            f"The Background, cut into numbered units:\n\n{numbered(units)}\n\n"
            "Give an action for EVERY unit, by its number: keep (verbatim), drop, or rewrite (put the new "
            "sentence in `text`; leave `text` empty otherwise). Put a few words of reason in `why`. A list "
            "header is kept only if items under it are kept." + feedback
        )
        try:
            tagged = ask(TAGGER, prompt, TAG_SCHEMA, ledger, "definitions_tagger", task_id)
        except LLMError as exc:
            record["error"] = str(exc)
            break
        actions = {u["i"]: u for u in tagged["units"] if 0 <= u["i"] < len(units)}
        for i, act in actions.items():
            if act["action"] == "rewrite" and act["text"].strip() == units[i]["text"].strip():
                act["action"] = "keep"
            if act["action"] != "rewrite":
                act["text"] = ""
        kept = assemble(units, actions)
        problems = mechanical(units, actions, recipe, kept, question, body)
        problems += [f"unit {i}: no action given" for i in range(len(units)) if i not in actions]
        new_instruction = replace_background(shipped, kept)
        listing = "\n".join(
            f"[{i}] {actions.get(i, {}).get('action', 'drop').upper()}: {u['text']}"
            + (
                f"\n     rewritten as: {actions[i]['text']}"
                if actions.get(i, {}).get("action") == "rewrite"
                else ""
            )
            for i, u in enumerate(units)
        )
        try:
            audit = ask(
                CHECKER,
                f"{contract}\n\nAnother editor applied this contract to the Background below. Check the "
                "work. "
                f"The rest of the question, which is not changed:\n\n{rest.strip()}\n\nEach Background unit "
                f"with the action taken:\n\n{listing}\n\nList every unit whose action breaks the contract: "
                "(1) a kept or rewritten unit that states a result, a mechanism or general knowledge; (2) a "
                "kept or rewritten unit that the Question does not need, because it only describes a "
                "supporting experiment, its design or its readouts; (3) a dropped unit without which an id, "
                "option, arm, marker, condition or hypothesis of the Question or Answer format is left "
                "undefined, or (for a backward question) an asked-about outcome is missing; (4) a rewrite "
                "that changes meaning, adds something or is left as a fragment with no verb. Do not "
                "ask for a supporting experiment's design or "
                "readouts to be kept. Say what the action should be and why, in one sentence. Return an "
                "empty list if the work is right. Do not object for the sake of objecting.",
                AUDIT_SCHEMA,
                ledger,
                "definitions_audit",
                task_id,
            )
            blind = ask(
                CHECKER,
                "Below is a benchmark question exactly as a solver will receive it. Its Background was cut "
                "down on purpose to definitions only: it is meant to say what everything is, what was done "
                "and what was measured, and to give no supporting results or mechanism (a question that asks "
                "which intervention produced an outcome does state the outcomes it asks about). Do not "
                "answer "
                "the question. Read it as a solver would and report:\n- undefined: every id, option, arm, "
                "marker, abbreviation, condition or hypothesis that the Question or Answer format uses and "
                "that the text never says the meaning of (one string each, quoting it). Standard names of "
                "genes, proteins, cell lines, reagents and assays that a specialist knows are not undefined; "
                "study-specific ids, labels, groups and conditions are;\n- dangling: every "
                'phrase that points at something the text does not contain ("the three interventions above" '
                'with no list, "based on the observations" with none given);\n- states_results: every '
                "sentence of the Background that states a result, a mechanism or general knowledge other "
                "than "
                "the outcomes the question asks about;\n- well_posed: yes if a solver can tell what is being "
                "asked and what every option, arm, marker and condition means without guessing; partly if "
                "something is missing but the task can still be done; no otherwise. The absence of "
                "supporting "
                f"evidence is intended and is not a defect.\n\n-----\n{new_instruction}",
                BLIND_SCHEMA,
                ledger,
                "definitions_blind",
                task_id,
            )
        except LLMError as exc:
            record["error"] = str(exc)
            break
        issues = (
            problems
            + [f"unit {o['i']} should be {o['should_be']}: {o['problem']}" for o in audit["objections"]]
            + [f"undefined in the result: {x}" for x in blind["undefined"]]
            + [f"dangling reference in the result: {x}" for x in blind["dangling"]]
            + [f"the result still states a result or mechanism: {x}" for x in blind["states_results"]]
        )
        record["rounds"].append(
            {
                "n": n,
                "actions": [actions[i] for i in sorted(actions)],
                "kept": kept,
                "mechanical": problems,
                "audit": audit["objections"],
                "blind": blind,
                "issues": issues,
            }
        )
        if not issues:
            break
        feedback = (
            "\n\nYour previous attempt was checked and these points were raised. Fix each one that is right; "
            "where a point asks for something the contract forbids (for example to bring back a result), or "
            "where a term can only be defined by text the Background never contained, leave it and say so in "
            "`why`.\n- " + "\n- ".join(issues)
        )
    cache.parent.mkdir(parents=True, exist_ok=True)
    if "error" not in record:  # a failed task is retried on the next run
        cache.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def main(argv: list[str]) -> None:
    opts = {"--only": None, "--budget": "25", "--rounds": str(ROUNDS)}
    for flag in list(opts):
        if flag in argv:
            at = argv.index(flag)
            opts[flag] = argv[at + 1]
            argv = argv[:at] + argv[at + 2 :]
    force = "--force" in argv
    argv = [a for a in argv if a != "--force"]
    sources = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out, work = Path(argv[1]), Path(argv[2])
    if opts["--only"]:
        sources = {k: v for k, v in sources.items() if k in opts["--only"].split(",")}
    work.mkdir(parents=True, exist_ok=True)
    if force:
        for task_id in sources:
            (work / f"{task_id}.json").unlink(missing_ok=True)
    ledger = Ledger(work / "calls.jsonl", budget_usd=float(opts["--budget"]))
    with ThreadPoolExecutor(8) as pool:
        records = list(
            pool.map(
                lambda kv: build_one(kv[0], kv[1], work, ledger, int(opts["--rounds"])),
                sorted(sources.items()),
            )
        )

    manifest, review = [], ["# Definitions-only Backgrounds: what was kept, per question", ""]
    for record in records:
        task_id, source = record["task_id"], sources[record["task_id"]]
        if "error" in record or not record["rounds"]:
            manifest.append({"task_id": task_id, "status": "failed", "error": record.get("error")})
            review += [f"## {task_id}", "", f"FAILED: {record.get('error')}", ""]
            continue
        # a round that fails a mechanical check never beats one that passes; then fewest open issues, latest
        last = min(record["rounds"], key=lambda r: (bool(r["mechanical"]), len(r["issues"]), -r["n"]))
        task, target = Path(source["task"]), out / task_id
        refuse_repackaged(task)
        shipped = (task / "instruction.md").read_text(encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        for entry in TASK_FILES:
            if (task / entry).is_dir():
                shutil.copytree(task / entry, target / entry, ignore=shutil.ignore_patterns("__pycache__"))
            elif (task / entry).exists():
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(task / entry, target / entry)
        new = replace_background(shipped, last["kept"])
        assert new[_background(new).end() :] == shipped[_background(shipped).end() :], task_id
        assert new[: _background(new).start("body")] == shipped[: _background(shipped).start("body")], task_id
        (target / "instruction.md").write_text(new, encoding="utf-8")
        (target / "tests" / "question.md").write_text(strip_canary(new), encoding="utf-8")
        body = _background(shipped).group("body").strip()
        counts = {a: sum(x["action"] == a for x in last["actions"]) for a in ("keep", "drop", "rewrite")}
        manifest.append(
            {
                "task_id": task_id,
                "task": str(task),
                "candidate": source["candidate"],
                "family": record["family"],
                "direction": record["direction"],
                "status": "clean" if not last["issues"] else "open_issues",
                "script_version": record["script_version"],
                "rounds": len(record["rounds"]),
                "round_used": last["n"],
                "units": counts,
                "shipped_background_words": len(body.split()),
                "kept_background_words": len(last["kept"].split()),
                "well_posed": last["blind"]["well_posed"],
                "open_issues": last["issues"],
            }
        )
        review += [
            f"## {task_id}",
            "",
            f"{record['family']} {record['direction']} · {len(body.split())} words shipped, "
            f"{len(last['kept'].split())} kept · blind reading: well-posed {last['blind']['well_posed']} · "
            f"{len(record['rounds'])} round(s)",
            "",
            "### Kept",
            "",
            last["kept"],
            "",
            "### Dropped or rewritten",
            "",
        ]
        for act in last["actions"]:
            if act["action"] == "drop":
                review.append(f"- DROPPED: {record['units'][act['i']]['text']}")
            elif act["action"] == "rewrite":
                review.append(f"- REWRITTEN: {record['units'][act['i']]['text']}\n  - as: {act['text']}")
        review += ["", "### Open issues", ""] + ([f"- {x}" for x in last["issues"]] or ["None."]) + [""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (work / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    status = [m["status"] for m in manifest]
    print(
        f"{len(manifest)} tasks -> {out}: "
        + ", ".join(f"{s} {status.count(s)}" for s in sorted(set(status)))
        + f"; spend ${ledger.spent():.2f}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
