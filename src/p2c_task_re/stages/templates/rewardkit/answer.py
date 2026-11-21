"""The core answer: a rewardkit criterion written by p2c_task_re.stages.rewardkit.

`core_answer` scores the answer fields against tests/gold.json with the task's own copy of the grader
(tests/grade.py, `score_core`; docs/task_format.md §5), so the core score is the same number the in-process
grader gives. An answer that does not parse scores 0.
"""

import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TESTS))

import grade  # noqa: E402, I001  the task's own copy of the grader: answer parsing and core scoring
from rewardkit import criterion  # noqa: E402

RUBRIC = json.loads((TESTS / "rubric.json").read_text(encoding="utf-8"))
GOLD = json.loads((TESTS / "gold.json").read_text(encoding="utf-8"))
ANSWER = Path("output") / "answer.json"


@criterion(description="The answer fields match the reference answer (the task's core score, 0 to 1)")
def core_answer(workspace: Path) -> dict:
    try:
        path = Path(workspace) / ANSWER
        text = path.read_text(encoding="utf-8") if path.is_file() else None
        parsed = grade.parse_answer(text)
        if parsed is None:
            return {"score": 0.0, "reasoning": "no usable answer: no file, or not the JSON envelope"}
        core = grade.score_core(RUBRIC, GOLD["answer"], parsed.answer, {})
        lines = []
        for entry in core.detail:
            mark = "right" if entry.get("correct") else "wrong"
            note = f" ({entry['note']})" if entry.get("note") else ""
            critical = ", critical" if entry.get("critical") else ""
            lines.append(
                f"{entry.get('field')}: answer {json.dumps(entry.get('answer'), ensure_ascii=False)}, "
                f"reference {json.dumps(entry.get('gold'), ensure_ascii=False)}: {mark}{critical}{note}"
            )
        return {"score": float(core.score), "reasoning": "\n".join(lines)}
    except Exception as exc:  # a criterion that raises aborts the whole rewardkit run
        return {"score": 0.0, "reasoning": f"error: {exc!r}"}
