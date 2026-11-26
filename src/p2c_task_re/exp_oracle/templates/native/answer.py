"""The choice: a rewardkit criterion written by p2c_task_re.exp_oracle.native_tasks.

`core_answer` reads output/answer.json (the JSON envelope `{"answer": {"choice": ...}, "rationale": ...}`,
bare or in a fenced block, or the last JSON object in the text that holds an `answer` object) and scores
1.0 when its `choice` is the reference choice of tests/gold.json, else 0.0. Self-contained: it needs
nothing but rewardkit and the standard library.
"""

import json
import re
from pathlib import Path

from rewardkit import criterion

TESTS = Path(__file__).resolve().parent.parent
GOLD = json.loads((TESTS / "gold.json").read_text(encoding="utf-8"))
ANSWER = Path("output") / "answer.json"
_FENCE = re.compile(r"```[A-Za-z]*[ \t]*\n(.*?)```", re.DOTALL)


def _envelope(value):
    return value if isinstance(value, dict) and isinstance(value.get("answer"), dict) else None


def parse_envelope(text):
    """The answer envelope in `text`: the whole text as JSON, else the last fenced block that is one, else
    the last JSON object in the text that holds an `answer` object. None when there is none."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        found = _envelope(json.loads(text))
    except ValueError:
        found = None
    if found is not None:
        return found
    for block in reversed(_FENCE.findall(text)):
        try:
            found = _envelope(json.loads(block.strip()))
        except ValueError:
            continue
        if found is not None:
            return found
    decoder = json.JSONDecoder()
    last = None
    for place in [m.start() for m in re.finditer(r"\{", text)]:
        try:
            value, _ = decoder.raw_decode(text, place)
        except ValueError:
            continue
        if _envelope(value) is not None:
            last = value
    return last


@criterion(description="The choice is the reference choice (1 or 0)")
def core_answer(workspace: Path) -> dict:
    try:
        path = Path(workspace) / ANSWER
        text = path.read_text(encoding="utf-8") if path.is_file() else None
        envelope = parse_envelope(text)
        if envelope is None:
            return {"score": 0.0, "reasoning": "no usable answer: no file, or no JSON envelope with `answer`"}
        choice = envelope["answer"].get("choice")
        gold = GOLD["answer"]["choice"]
        given = choice.strip() if isinstance(choice, str) else choice
        right = given == gold
        mark = "right" if right else "wrong"
        reasoning = f"choice: answer {json.dumps(choice)}, reference {json.dumps(gold)}: {mark}"
        return {"score": 1.0 if right else 0.0, "reasoning": reasoning}
    except Exception as exc:  # a criterion that raises aborts the whole rewardkit run
        return {"score": 0.0, "reasoning": f"error: {exc!r}"}
