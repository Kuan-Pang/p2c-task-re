"""Four example questions for the page's first part, with the expected answer and two answers as written.

    uv run python scripts/results_page/build_examples.py <examples.json>      (run from the repo root)

Reads the first benchmark's responses (outputs/review/m1_bench17/responses.jsonl) and the shipped tasks
(outputs/datasets/m1_bench). For each pick: the Background and Question as the model received them (minus
the canary comment line), the expected answer, how the 17 models did, and the answers of the two models in
SHOW, an open-weights model and the strongest closed one, side by side.
"""

import json
import re
import sys
from pathlib import Path

from build_data import FAM, NAMES, REPORT, outcome

DATASET = Path("outputs/datasets/m1_bench")
PICKS = [
    ("2026.02.17.706358-f1-fwd-01", "Eight markers after an FGFR1 inhibitor"),
    ("2024.04.21.590479-f2-bwd-01", "Four outcomes, four interventions"),
    ("2026.03.30.715436-f4-bwd-01", "Which perturbation produced this?"),
    ("2026.02.20.706425-f7-01", "The experiment that would decide it"),
]
SHOW = ["qwen__qwen3.8-27b", "claude-opus-5"]


def sections(task: str) -> tuple[str, str, str, str]:
    """Background, Question, the Answer format's prose and its JSON schema, from the task's instruction."""
    text = (DATASET / task / "instruction.md").read_text()
    text = re.sub(r"<!-- p2c-canary [^>]*-->\s*", "", text).strip()

    def grab(head: str, following: str) -> str:
        return re.search(rf"^# {head}\n(.*?)(?=^# {following}\b|\Z)", text, re.S | re.M).group(1).strip()

    schema = re.search(r"```json\n(.*?)```", text, re.S).group(1).strip()
    fmt = grab("Answer format", "ZZZ").split("```")[0].strip()
    return grab("Background", "Question"), grab("Question", "Answer format"), fmt, schema


def answer_of(r: dict) -> dict:
    text = (r["response"] or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except Exception:
        return {}


def main(out_path: str) -> None:
    rows = [json.loads(line) for line in (REPORT / "responses.jsonl").read_text().splitlines()]
    trials = [r for r in rows if r["model"] not in ("oracle", "nop")]
    out = []
    for task, blurb in PICKS:
        mine = [r for r in trials if r["task"] == task]
        background, question, fmt, schema = sections(task)
        gold = json.loads((DATASET / task / "tests" / "gold.json").read_text())
        rubric = json.loads((DATASET / task / "tests" / "rubric.json").read_text())
        shown = []
        for model in SHOW:
            r = next(x for x in mine if x["model"] == model)
            answer = answer_of(r)
            rationale = str(answer.get("rationale", "")) or (r["response"] or "")
            shown.append(
                {
                    "model": NAMES[model][0],
                    "o": outcome(r),
                    "s": round(r["s"], 2),
                    "core": round(r["s_core"], 2),
                    "judge": round(r["s_judge"], 2),
                    "answer": answer.get("answer"),
                    "rationale": rationale,
                    "words": len(rationale.split()),
                }
            )
        out.append(
            {
                "id": task,
                "fam": FAM[mine[0]["family"]],
                "blurb": blurb,
                "background": background,
                "question": question,
                "format": fmt,
                "schema": schema,
                "gold": gold["answer"],
                "gold_rationale": gold["rationale"],
                "n_criteria": sum(1 for c in rubric["criteria"] if c["points"]),
                "core_share": rubric["w_core"],
                "tau": rubric["tau"],
                "passed_by": sum(outcome(r) == "P" for r in mine),
                "counts": {k: sum(outcome(r) == k for r in mine) for k in "PJWRCM"},
                "shown": shown,
                "bg_words": len(background.split()),
            }
        )
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    for e in out:
        print(
            f"{e['id']:30s} {e['fam']:4s} {e['passed_by']:2d}/17 bg {e['bg_words']:4d}w crit {e['n_criteria']}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
