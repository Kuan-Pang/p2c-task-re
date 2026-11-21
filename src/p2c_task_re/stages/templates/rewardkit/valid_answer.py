"""Whether the answer keeps to the format: rewardkit criteria written by p2c_task_re.stages.rewardkit.

Not part of the reward (reward.toml gives this component weight 0). It reports, per trial, whether the
solver's file parses as the answer envelope the instruction asks for and whether its text stays inside the
word cap. test.sh scores an answer that does not parse 0 before rewardkit runs (finalize.py gate), so in a
trial rewardkit graded, `valid_answer = 0` means the answer ran over the cap.
"""

import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import grade  # noqa: E402, I001  the task's own copy of the grader: answer parsing
from rewardkit import criterion  # noqa: E402

RUBRIC = json.loads((TESTS / "rubric.json").read_text(encoding="utf-8"))
ANSWER = Path("output") / "answer.json"


def _parsed(workspace: Path):
    path = Path(workspace) / ANSWER
    if not path.is_file():
        return None, "no answer file"
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return None, "the answer file is empty"
    parsed = grade.parse_answer(text)
    if parsed is None:
        return None, "the file is not one JSON object with an `answer` object"
    return parsed, f"parsed ({parsed.answer_format} JSON)"


@criterion(description="The answer file is one JSON object holding an `answer` object (strict JSON)")
def answer_parses(workspace: Path) -> dict:
    try:
        parsed, note = _parsed(workspace)
        return {"score": 1.0 if parsed is not None else 0.0, "reasoning": note}
    except Exception as exc:  # a criterion that raises aborts the whole rewardkit run
        return {"score": 0.0, "reasoning": f"error: {exc!r}"}


@criterion(description="The rationale, and the answer's own text, each stay within the task's word cap")
def within_word_cap(workspace: Path) -> dict:
    try:
        parsed, note = _parsed(workspace)
        if parsed is None:
            return {"score": 0.0, "reasoning": note}
        cap, words = RUBRIC["rationale_word_cap"], len(parsed.rationale.split())
        _, answer_cut = grade.truncate_answer(parsed.answer, cap)  # the grader's own rule for the answer
        over = words > cap or answer_cut
        note = f"rationale {words} words, cap {cap}"
        if answer_cut:
            note += "; the answer's own text is over the cap"
        return {"score": 0.0 if over else 1.0, "reasoning": note}
    except Exception as exc:
        return {"score": 0.0, "reasoning": f"error: {exc!r}"}

