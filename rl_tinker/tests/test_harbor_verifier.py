"""Synthetic single-turn tasks, graded by the installed Harbor Verifier without model calls."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from pathlib import Path

import pytest

from p2c_rl_tinker.grader import GradeFailed, Grader, GraderConfig
from p2c_rl_tinker.tasks import Task, load_tasks


def make_task(tmp_path: Path, script: str, timeout: int = 60) -> Task:
    root = tmp_path / "suite" / "addition"
    for directory in ("tests", "environment"):
        (root / directory).mkdir(parents=True)
    (root / "instruction.md").write_text("What is 2 + 2?")
    (root / "task.toml").write_text(
        'schema_version = "1.4"\n[task]\nname = "synthetic/addition"\nversion = "1.0.0"\n'
        f'[verifier]\nenvironment_mode = "separate"\ntimeout_sec = {timeout}\n'
        '[verifier.env]\nHARBOR_TEST_INPUT = "from-task-config"\n'
    )
    (root / "tests/test.sh").write_text("#!/usr/bin/env bash\nset -eu\n" + script)
    return load_tasks(root.parent)[0]


def grader(tmp_path, **kwargs):
    return Grader(GraderConfig(str(tmp_path / "grades"), verifier_backend="harbor", backoff_s=0, **kwargs))


REWARD = """python3 - <<'PY'
import json, os
from pathlib import Path
assert os.environ["HARBOR_TEST_INPUT"] == "from-task-config"
assert os.environ["REWARDKIT_MAX_CONCURRENT_LLM"] == "1"
answer = json.loads(Path(os.environ["ANSWER_PATH"]).read_text())
core = float(answer["number"] == 4)
reward = {"reward": core * .75, "core": core, "rationale": .5, "valid_answer": 1, "passed": int(core)}
out = Path(os.environ["VERIFIER_DIR"])
(out / "reward.json").write_text(json.dumps(reward))
(out / "reward-details.json").write_text(json.dumps({"rationale": {"usage": {"cost_usd": 0.125}}}))
print("Native verifier read the answer")
PY
"""


async def test_native_verifier_stages_answer_and_keeps_rewards_and_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-not-a-key")
    task = make_task(tmp_path, '[[ "$ANTHROPIC_API_KEY" == synthetic-not-a-key ]]\n' + REWARD)
    with (task.folder / "task.toml").open("a") as config:
        config.write('ANTHROPIC_API_KEY = "${ANTHROPIC_API_KEY}"\n')
    marker = tmp_path / "executed"
    answer = json.dumps({"number": 4, "text": f"$(touch {marker})"})
    grade = await grader(tmp_path).grade(task, answer)
    assert (grade.reward, grade.core, grade.rationale, grade.passed, grade.judge_usd) == (
        0.75,
        1,
        0.5,
        1,
        0.125,
    )
    scratch = Path(grade.folder)
    assert (scratch / "app/output/answer.json").read_text() == answer
    assert (scratch / "verifier/reward.json").exists() and (scratch / "verifier/reward-details.json").exists()
    assert "Native verifier read" in (scratch / "verifier/test-stdout.txt").read_text()
    assert "Native verifier read" in (scratch / "test-output.txt").read_text()
    assert not (scratch / "harbor-verifier-env").exists() and not marker.exists()


async def test_native_verifier_retries_nonzero_exit_even_if_reward_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("ATTEMPT_MARKER", str(tmp_path / "first"))
    task = make_task(
        tmp_path, REWARD + 'if [[ ! -e "$ATTEMPT_MARKER" ]]; then touch "$ATTEMPT_MARKER"; exit 3; fi'
    )
    grade = await grader(tmp_path, attempts=2).grade(task, '{"number":4}')
    assert (grade.reward, grade.attempts, grade.judge_usd) == (0.75, 2, 0.25)


@pytest.mark.parametrize("reward", ["", "{", '{"reward":0.5}'])
async def test_native_verifier_rejects_missing_or_malformed_grades(tmp_path, reward):
    script = f"echo '{reward}' > \"$VERIFIER_DIR/reward.json\"" if reward else "true"
    task = make_task(tmp_path, script)
    verify = grader(tmp_path, attempts=1)
    with pytest.raises(GradeFailed, match="no grade after 1 attempts"):
        await verify.grade(task, "{}")
    assert (verify.graded, verify.failed) == (0, 1)


@pytest.mark.parametrize("stop", ["cancel", "stalled_helper", "config_timeout", "task_timeout"])
async def test_native_verifier_stops_children_and_cleans_environment(tmp_path, monkeypatch, stop):
    pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("PID_FILE", str(pid_file))
    task = make_task(
        tmp_path, 'sleep 60 &\necho "$!" > "$PID_FILE"\nwait\n', timeout=2 if stop == "task_timeout" else 60
    )
    verify = grader(tmp_path, attempts=1, timeout_s=4 if stop == "config_timeout" else 60)
    job = asyncio.create_task(verify.grade(task, "{}"))
    async with asyncio.timeout(30):
        while not pid_file.exists() and not job.done():
            await asyncio.sleep(0.05)
        if stop == "stalled_helper":
            # Freeze just our worker after its verifier command has already spawned a separate group.
            pid = int(pid_file.read_text())
            while pid > 1:
                args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if len(args) > 1 and args[1].endswith(b"/harbor_verifier.py"):
                    break
                pid = int(Path(f"/proc/{pid}/stat").read_text().split()[3])
            assert pid > 1
            monkeypatch.setattr("p2c_rl_tinker.grader.HARBOR_STOP_GRACE_S", 0.2)
            os.kill(pid, signal.SIGSTOP)
        if stop in ("cancel", "stalled_helper"):
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
        else:
            with pytest.raises(GradeFailed, match="timeout"):
                await job
    stat = Path("/proc") / pid_file.read_text().strip() / "stat"
    # A reparented child may still be waiting for init to reap it.
    assert not stat.exists() or stat.read_text().split()[2] == "Z"
    assert not list(verify.work_dir.glob("*/*/harbor-verifier-env"))
    assert verify.unrecorded == 1
