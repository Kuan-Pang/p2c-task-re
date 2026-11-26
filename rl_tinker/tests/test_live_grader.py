"""LIVE (calls the Claude judge, about $0.15 a grade): the grader on stored answers of the local Qwen sweep
gives the rewards Harbor recorded for them. Judge votes vary a little (1-2% of criteria split), so a grade
may differ from the recorded one by a criterion's weight; the mean over the sample must agree closely.

    set -a; source ~/.api_keys >/dev/null 2>&1; set +a
    cd rl_tinker && uv run pytest -m live tests/test_live_grader.py -q -s          # 6 grades, about $1
"""

from __future__ import annotations

import json
import os

import pytest
from conftest import HELD_OUT, REPO, needs

from p2c_rl_tinker.grader import Grader, GraderConfig
from p2c_rl_tinker.tasks import load_tasks

JOB = REPO / "jobs" / "m1-defs-qwen-local-medium-k16"
pytestmark = [pytest.mark.live, needs(HELD_OUT), needs(JOB)]


def stored(n: int) -> list[tuple[str, str, dict]]:
    """n stored trials with a judged grade, over distinct tasks: (task, answer text, recorded reward.json)."""
    picked, seen = [], set()
    for trial in sorted(JOB.glob("*/")):
        result = json.loads((trial / "result.json").read_text())
        task = result["task_name"].split("/", 1)[1]
        reward = json.loads((trial / "verifier" / "reward.json").read_text())
        if task in seen or reward["valid_answer"] == 0:
            continue
        picked.append((task, (trial / "agent" / "answer.json").read_text(), reward))
        seen.add(task)
        if len(picked) == n:
            break
    return picked


async def test_the_grader_agrees_with_harbors_recorded_rewards(tmp_path):
    assert os.environ.get("ANTHROPIC_API_KEY"), "source ~/.api_keys first"
    tasks = {t.name: t for t in load_tasks(HELD_OUT)}
    grader = Grader(GraderConfig(work_dir=str(tmp_path), max_parallel=6))
    rows = []
    for name, answer, recorded in stored(6):
        grade = await grader.grade(tasks[name], answer)
        rows.append((name, recorded["reward"], grade.reward, recorded["core"], grade.core, grade.judge_usd))
        print(f"{name}: recorded {recorded['reward']:.3f} now {grade.reward:.3f}  ${grade.judge_usd:.3f}")
    assert all(old_core == new_core for _, _, _, old_core, new_core, _ in rows)  # the program core is exact
    mean_gap = sum(abs(old - new) for _, old, new, *_ in rows) / len(rows)
    print(f"mean |gap| {mean_gap:.3f}; judge ${grader.spent_usd:.2f}")
    assert mean_gap < 0.05
