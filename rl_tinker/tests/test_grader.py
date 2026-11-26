"""grader.py on real task folders, with test.sh as it is: the gate path runs for real (no judge call), and
rewardkit is replaced by a stand-in on PATH that writes what rewardkit would (or fails as the judge can)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from conftest import TRAIN, needs

from p2c_rl_tinker.grader import GradeFailed, Grader, GraderConfig, judge_usd
from p2c_rl_tinker.tasks import load_tasks

pytestmark = needs(TRAIN)

F2 = "2020.03.30.016667-f2-bwd-02"
GOLD = (
    '{"answer": {"arms": {"outcome_1": "astro_coculture", "outcome_2": "gsc_cilengitide"}}, '
    '"rationale": "Outcome 1 is astro_coculture and outcome 2 is gsc_cilengitide."}'
)

# Stands in for rewardkit: `rewardkit <tests> --workspace . --output <reward.json> --max-concurrent-llm N`.
# FAKE_RK_PLAN is a file of modes, one per call: ok, vote_failed, crash, sleep.
FAKE_REWARDKIT = r"""#!/usr/bin/env python3
import json, sys, time, os
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output") + 1])
plan = Path(os.environ["FAKE_RK_PLAN"])
modes = plan.read_text().split()
mode = modes[0] if modes else "ok"
plan.write_text(" ".join(modes[1:]))
has_answer = Path("output/answer.json").is_file()
Path(os.environ["FAKE_RK_LOG"]).open("a").write(f"{mode} {Path.cwd()} {has_answer} {os.getpid()}\n")
if mode == "sleep":
    time.sleep(60)
if mode == "crash":
    sys.exit(1)
samples = ["yes", None, "yes"] if mode == "vote_failed" else ["yes", "yes", "yes"]
details = {
    "core": {"kind": "programmatic", "score": 1.0, "criteria": [{"name": "core_answer", "value": 1.0}]},
    "rationale": {"kind": "llm", "score": 0.5,
                  "criteria": [{"name": "c1", "value": 0.5, "samples": samples}],
                  "usage": {"cost_usd": 0.125}},
    "valid_answer": {"kind": "programmatic", "score": 1.0,
                     "criteria": [{"name": "answer_parses", "value": 1.0},
                                  {"name": "within_word_cap", "value": 1.0}]},
}
out.parent.mkdir(parents=True, exist_ok=True)
(out.parent / "reward-details.json").write_text(json.dumps(details))
out.write_text(json.dumps({"reward": 0.8, "core": 1.0, "rationale": 0.5, "valid_answer": 1.0}))
"""


class StandInGrader(Grader):
    """The real Grader with the stand-in rewardkit first on PATH."""

    def __init__(self, config: GraderConfig, fake_bin: Path):
        super().__init__(config)
        self.fake_bin = fake_bin

    def environment(self, tests: Path, scratch: Path) -> dict[str, str]:
        env = super().environment(tests, scratch)
        return env | {"PATH": f"{self.fake_bin}:{env['PATH']}"}


@pytest.fixture
def task():
    return next(t for t in load_tasks(TRAIN) if t.name == F2)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    script = fake_bin / "rewardkit"
    script.write_text(FAKE_REWARDKIT)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    plan, log = tmp_path / "plan", tmp_path / "log"
    plan.write_text("")
    log.write_text("")
    monkeypatch.setenv("FAKE_RK_PLAN", str(plan))
    monkeypatch.setenv("FAKE_RK_LOG", str(log))

    def make(*modes: str, **config) -> StandInGrader:
        plan.write_text(" ".join(modes))
        config = {"backoff_s": 0.0} | config
        return StandInGrader(GraderConfig(work_dir=str(tmp_path / "grades"), **config), fake_bin)

    make.log = log
    return make


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "   \n",
        'Some prose before {"answer": {}}',
        "<think>reasoning</think>",
        '{"rationale": "no answer"}',
    ],
)
async def test_an_unusable_answer_scores_zero_at_the_gate_without_rewardkit(task, fake, answer):
    grader = fake()
    grade = await grader.grade(task, answer)
    assert (grade.reward, grade.core, grade.rationale, grade.passed, grade.gated) == (0, 0, 0, 0, True)
    assert grade.judge_usd == 0 and grade.attempts == 1
    assert fake.log.read_text() == ""  # rewardkit never ran


async def test_a_usable_answer_goes_through_rewardkit_and_finish(task, fake):
    grader = fake("ok")
    grade = await grader.grade(task, GOLD)
    assert (grade.reward, grade.core, grade.rationale, grade.valid_answer) == (0.8, 1.0, 0.5, 1.0)
    assert grade.passed == 1.0  # finish: reward 0.8 >= tau 0.7, core >= 0.9, rationale >= 0.5
    assert not grade.gated and grade.within_word_cap == 1.0 and grade.judge_usd == 0.125
    mode, cwd, has_answer, _ = fake.log.read_text().split()
    assert mode == "ok" and has_answer == "True"  # rewardkit ran in the workspace that holds output/
    folder = Path(grade.folder)
    assert (folder / "app" / "output" / "answer.json").read_text() == GOLD
    assert Path(cwd) == folder / "app"
    spend = json.loads((Path(grader.config.work_dir) / "judge_spend.json").read_text())
    assert spend == {"usd": 0.125, "graded": 1, "failed": 0, "unrecorded_attempts": 0}


async def test_a_fenced_answer_is_graded_as_the_evaluation_would(task, fake):
    grade = await fake("ok").grade(task, "\n\n```json\n" + GOLD + "\n```")
    assert not grade.gated and grade.reward == 0.8


async def test_a_failed_vote_is_graded_again_not_scored_zero(task, fake):
    grader = fake("vote_failed", "ok")
    grade = await grader.grade(task, GOLD)
    assert grade.reward == 0.8 and grade.attempts == 2
    assert grader.spent_usd == pytest.approx(0.25)  # the failed attempt's judge calls were paid too
    assert grade.judge_usd == pytest.approx(0.25)  # and count toward this rollout's cost


async def test_after_every_attempt_fails_the_grade_fails(task, fake):
    grader = fake("vote_failed", "crash", "vote_failed", attempts=3)
    with pytest.raises(GradeFailed, match="no grade after 3 attempts"):
        await grader.grade(task, GOLD)
    assert (grader.graded, grader.failed) == (0, 1)
    assert grader.spent_usd == pytest.approx(0.25)  # the two vote_failed attempts left a usage record
    assert grader.unrecorded == 1  # the crash did not


async def test_a_hung_grade_is_killed_and_retried(task, fake):
    grader = fake("sleep", "ok", timeout_s=5.0)
    grade = await grader.grade(task, GOLD)
    assert grade.attempts == 2 and grade.reward == 0.8 and grader.unrecorded == 1


async def test_a_retry_after_an_error_backs_off(task, fake):
    import time

    grader = fake("crash", "ok", backoff_s=1.0)
    started = time.monotonic()
    grade = await grader.grade(task, GOLD)
    assert grade.attempts == 2 and time.monotonic() - started >= 0.5  # 1.0 x attempt 1 x U(0.5, 1.5)


async def test_a_cancelled_grade_kills_test_sh_and_is_counted(task, fake):
    import asyncio

    grader = fake("sleep")
    job = asyncio.ensure_future(grader.grade(task, GOLD))
    for _ in range(300):  # until the stand-in rewardkit is running (slow to start on a loaded host)
        if fake.log.read_text().strip():
            break
        await asyncio.sleep(0.1)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert grader.unrecorded == 1
    mode, _, _, pid = fake.log.read_text().split()
    assert mode == "sleep"
    for _ in range(100):  # its process group was killed (an orphan is reaped by init, not at once)
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.1)
    else:
        pytest.fail(f"the stand-in rewardkit {pid} still runs after the grade was cancelled")


async def test_nothing_is_written_into_the_dataset(task, fake):
    before = {p: p.stat().st_mtime_ns for p in task.folder.rglob("*")}
    await fake("ok").grade(task, GOLD)
    await fake().grade(task, "")
    after = {p: p.stat().st_mtime_ns for p in task.folder.rglob("*")}
    assert before == after


async def test_spend_survives_a_restart(task, fake, tmp_path):
    await fake("ok").grade(task, GOLD)
    again = fake("ok")
    assert again.spent_usd == pytest.approx(0.125) and again.graded == 1


def test_judge_usd_reads_rewardkit_usage_in_groups_too():
    details = {
        "rationale": {"kind": "llm", "usage": {"cost_usd": 0.2}},
        "core": {"kind": "group", "components": [{"detail": {"kind": "llm", "usage": {"cost_usd": 0.05}}}]},
        "valid_answer": {"kind": "programmatic"},
    }
    assert judge_usd(details) == pytest.approx(0.25)


def test_the_real_grader_puts_the_repo_venv_first(task, tmp_path):
    env = Grader(GraderConfig(work_dir=str(tmp_path))).environment(task.tests, tmp_path)
    first, second = env["PATH"].split(":")[:2]
    assert first.endswith("p2c-task-re/.venv/bin") and Path(second, "rewardkit").exists()
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["OUTPUT_DIR"].endswith("app/output")
    assert env["REWARDKIT_MAX_CONCURRENT_LLM"] == "1"  # as every Harbor eval job of the repo sets it
    assert os.access(Path(first, "python3"), os.X_OK)


def test_the_judge_override_is_rewardkits_env_var(task, tmp_path, monkeypatch):
    monkeypatch.setenv("REWARDKIT_JUDGE", "stray/model")
    own = Grader(GraderConfig(work_dir=str(tmp_path / "a"))).environment(task.tests, tmp_path)
    assert "REWARDKIT_JUDGE" not in own  # the task's own judge, whatever the caller's environment says
    terra = Grader(GraderConfig(work_dir=str(tmp_path / "b"), judge="openai/gpt-6.1-terra"))
    assert terra.environment(task.tests, tmp_path)["REWARDKIT_JUDGE"] == "openai/gpt-6.1-terra"
