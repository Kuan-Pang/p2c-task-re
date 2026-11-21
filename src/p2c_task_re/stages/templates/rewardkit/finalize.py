"""The two code steps around rewardkit in test.sh, written by p2c_task_re.stages.rewardkit.

    python3 finalize.py gate   <tests dir> <verifier dir> <answer file>     before rewardkit
    python3 finalize.py finish <tests dir> <verifier dir> <answer file>     after it

`gate` keeps the grader's rule that an unusable answer scores 0 and costs no judge call
(docs/task_format.md §6): when the answer file is missing, is not the JSON envelope, or (F5) names no
primary mechanism, it writes reward.json with every key 0 and a reward-details.json saying why, and exits
10; test.sh then stops. Otherwise it exits 0 and rewardkit grades the answer.

`finish` checks what rewardkit wrote. A judge vote that failed is not a grade: rewardkit drops such votes,
and scores the criterion 0 when all of them failed, so if any vote of any criterion is missing this removes
reward.json and exits 3 (Harbor then records the trial as having no reward, and it can be run again). It
also zeroes a judged core when the answer carries fields its family does not define, as `score_core` does
for the other families (reward-details.json gets a warning saying so), and it adds `passed`: 1 when the
reward reaches the rubric's `tau`, the core is at least 0.9 and the rationale at least 0.5, else 0.

rewardkit imports every .py under tests/ when it looks for criteria; this file registers none.
"""

import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import grade  # noqa: E402  the task's own copy of the grader: answer parsing and the answer contract

CORE_FLOOR, RATIONALE_FLOOR = 0.9, 0.5
GRADED_HERE = 10  # gate's exit code when it wrote the reward itself
JUDGE_FAILED = 3
KEYS = ("reward", "core", "rationale", "valid_answer", "passed")


def read_answer(answer_path: Path) -> str | None:
    """The answer file's text, or None when it is not UTF-8 (rewardkit's judge would be sent nothing)."""
    try:
        return answer_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def unusable(rubric: dict, answer_path: Path) -> str | None:
    """Why the answer cannot be graded, or None when it can."""
    if not answer_path.is_file():
        return "no answer file"
    text = read_answer(answer_path)
    if text is None:
        return "the answer file is not UTF-8 text"
    if not text.strip():
        return "the answer file is empty"
    try:
        parsed = grade.parse_answer(text)
    except RecursionError:
        parsed = None
    if parsed is None:
        return "the answer file is not one JSON object holding an `answer` object"
    if rubric["family"] == "F5" and not grade._has_primary_mechanism(parsed.answer):
        return "the answer names no primary mechanism"
    return None


def gate(tests_dir: Path, verifier_dir: Path, answer_path: Path) -> int:
    rubric = json.loads((tests_dir / "rubric.json").read_text(encoding="utf-8"))
    reason = unusable(rubric, answer_path)
    if reason is None:
        return 0
    note = f"Not graded: {reason}, so the trial scores 0 and no judge is called."

    def zero(name: str, description: str) -> dict:
        criterion = {"name": name, "value": 0.0, "raw": False, "weight": 1.0, "description": description}
        return {"score": 0.0, "criteria": [criterion | {"reasoning": note}], "kind": "programmatic"}

    details = {
        "valid_answer": zero("answer_is_usable", "The answer file can be graded"),
        "core": zero("core_answer", "The core answer"),
        "rationale": zero("rationale", "The rationale criteria"),
    }
    verifier_dir.mkdir(parents=True, exist_ok=True)
    (verifier_dir / "reward-details.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    (verifier_dir / "reward.json").write_text(json.dumps(dict.fromkeys(KEYS, 0.0)) + "\n", encoding="utf-8")
    print(note)
    return GRADED_HERE


def failed_votes(detail: object) -> list[str]:
    """Every judged criterion in reward-details.json with a failed or missing vote, as "name: what"."""
    found: list[str] = []
    if isinstance(detail, list):
        for item in detail:
            found += failed_votes(item)
    elif isinstance(detail, dict):
        for criterion in detail.get("criteria") or []:
            if not isinstance(criterion, dict):
                continue
            samples = criterion.get("samples")
            if criterion.get("error"):
                found.append(f"{criterion.get('name')}: {criterion['error']}")
            elif isinstance(samples, list) and any(sample is None for sample in samples):
                found.append(f"{criterion.get('name')}: {samples.count(None)} of {len(samples)} votes failed")
        for component in detail.get("components") or []:
            found += failed_votes(component.get("detail"))
    return found


def finish(tests_dir: Path, verifier_dir: Path, answer_path: Path) -> int:
    reward_path = verifier_dir / "reward.json"
    details = json.loads((verifier_dir / "reward-details.json").read_text(encoding="utf-8"))
    failed = [entry for detail in details.values() for entry in failed_votes(detail)]
    if failed:
        reward_path.unlink(missing_ok=True)
        print(f"judge votes failed, so no reward is recorded ({len(failed)}): " + "; ".join(failed[:5]))
        return JUDGE_FAILED
    rubric = json.loads((tests_dir / "rubric.json").read_text(encoding="utf-8"))
    reward = json.loads(reward_path.read_text(encoding="utf-8"))
    parsed = grade.parse_answer(read_answer(answer_path))
    extra = grade.extra_answer_fields(rubric["family"], parsed.answer) if parsed else []
    if extra and reward["core"] > 0:
        # score_core gives 0 for an off-contract answer; a judged core has no code to say so.
        note = "core set to 0: the answer has fields its family does not define: " + ", ".join(extra)
        print(note)
        reward["core"] = 0.0
        w_core = rubric["w_core"]
        reward["reward"] = round(w_core * reward["core"] + (1 - w_core) * reward["rationale"], 4)
        core = details.get("core")
        if isinstance(core, dict):  # so the viewer's criteria tree agrees with the recorded reward
            core["warnings"] = [*(core.get("warnings") or []), note]
            core["score"] = 0.0
            details_path = verifier_dir / "reward-details.json"
            details_path.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    passed = (
        reward["reward"] >= rubric["tau"]
        and reward["core"] >= CORE_FLOOR
        and reward["rationale"] >= RATIONALE_FLOOR
    )
    reward["passed"] = 1.0 if passed else 0.0
    reward_path.write_text(json.dumps({key: reward[key] for key in KEYS}) + "\n", encoding="utf-8")
    print("passed:", reward["passed"])
    return 0


if __name__ == "__main__":
    step, tests, verifier, answer = sys.argv[1:5]
    sys.exit({"gate": gate, "finish": finish}[step](Path(tests), Path(verifier), Path(answer)))
