"""Grade one answer with its task's own tests/test.sh, directly or through Harbor's native Verifier.

    grader = Grader(GraderConfig(work_dir="outputs/rl/run1/grades"))
    grade = await grader.grade(task, answer_text)      # Grade, or GradeFailed after `attempts` tries

The grade is the one an evaluation reports: test.sh runs `finalize.py gate` (an unusable answer scores 0 with
no judge call), rewardkit (the program core and the Claude judge) and `finalize.py finish`, against a scratch
folder holding the answer as output/answer.json, exactly as `scripts/rewardkit_calibrate.py` runs it. Nothing
is written into the dataset (`PYTHONDONTWRITEBYTECODE=1`; the scratch folders are under `work_dir`).

- **A failed grade is not a 0.** `finish` exits 3 and removes reward.json when a judge vote failed, and the
  judge can also error or hang. The same answer is graded again, up to `attempts` times, each within
  `timeout_s`; then `GradeFailed` is raised and the caller leaves the rollout out of its group.
- **The load is bounded, and the CPU is the tighter limit.** At most `max_parallel` gradings run at a time
  across the process. Each test.sh starts a rewardkit process, whose import (litellm) costs about 3-4
  CPU-seconds and 300 MB whatever the judge. With the batched single-sample judge (the _b1 datasets: one judge
  call per section, about 10 s per grading), 6 gradings use about 2.5 CPUs, which is what a 4-CPU Slurm
  allocation can spare; raise `max_parallel` only with more CPUs. Each test.sh also runs one judge call at a
  time (REWARDKIT_MAX_CONCURRENT_LLM=1, as every Harbor eval job of this repo sets it).
- **Retries back off.** A failed attempt that was not a timeout (a 429/529 or connection error aborts
  rewardkit) waits `backoff_s` x attempt, jittered, before the next one, without holding a grading slot.
- **PATH.** The repo's venv first, as `harbor_env.LocalEnvironment` and rewardkit_calibrate do (finalize.py's
  `python3` imports the task's grade.py); then this project's venv, whose `rewardkit` is harbor-rewardkit
  0.2.4, the version the tasks were checked against, so test.sh never falls back to `uvx`.
- **Spend.** Every attempt's judge cost (rewardkit's usage records) is added to `work_dir`/judge_spend.json.
  rewardkit writes no record when it aborts, is killed or is cancelled, so those attempts are counted in
  `unrecorded_attempts` and `usd` is a lower bound (Anthropic's console has the true spend).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from p2c_rl_tinker.tasks import Task

REPO = Path(__file__).resolve().parents[3]
REPO_VENV_BIN = REPO / ".venv" / "bin"
OWN_VENV_BIN = Path(sys.executable).parent  # not resolved: the venv's python is a symlink out of it
JUDGE_FAILED = 3  # finalize.py finish: a vote failed, reward.json removed
KEYS = ("reward", "core", "rationale", "valid_answer", "passed")
VerifierBackend = Literal["local", "harbor"]
HARBOR_STOP_GRACE_S = 10


class GradeFailed(RuntimeError):
    """No grade after every attempt: the rollout has no reward (not a zero)."""


def verifier_requirements(backend: VerifierBackend) -> list[str]:
    """Local runtime dependencies, checked before requesting any model samples."""
    problems = []
    if not (REPO_VENV_BIN / "python3").exists():
        problems.append(f"The verifier needs the repository Python environment in {REPO}.")
    if backend == "harbor" and not (REPO_VENV_BIN / "harbor").is_file():
        problems.append(f"The native verifier needs `uv sync --locked --extra harbor` in {REPO}.")
    if not (OWN_VENV_BIN / "rewardkit").is_file():
        problems.append(f"The grader needs `uv sync --locked` in {REPO / 'rl_tinker'}.")
    if shutil.which("bash") is None:
        problems.append("bash is missing from PATH.")
    return problems


@dataclass(frozen=True)
class GraderConfig:
    work_dir: str
    max_parallel: int = 6
    attempts: int = 3
    timeout_s: float = 900.0
    backoff_s: float = (
        30.0  # before a retry that follows an error (not a timeout): backoff_s x attempt x U(0.5, 1.5)
    )
    keep: bool = True  # keep each grade's folder (answer, reward.json, reward-details.json, test.sh output)
    # The judge for every judged criterion (rewardkit's REWARDKIT_JUDGE, a litellm model name such as
    # "openai/gpt-6.1-terra"); None keeps each task's own (its rubric.toml: anthropic/claude-sonnet-5-5).
    judge: str | None = None
    verifier_backend: VerifierBackend = "local"

    def __post_init__(self) -> None:
        if self.verifier_backend not in ("local", "harbor"):
            raise ValueError(f"Unknown verifier backend: {self.verifier_backend!r}")


@dataclass
class Grade:
    reward: float
    core: float
    rationale: float
    valid_answer: float
    passed: float
    gated: bool  # finalize.py gate scored it 0 (no judge call)
    judge_usd: float  # every attempt's recorded judge cost
    within_word_cap: float | None  # valid_answer's word-cap criterion (weight 0 in the reward)
    attempts: int
    seconds: float
    folder: str
    extra: dict = field(default_factory=dict)


def _usage_leaves(detail: dict) -> list[dict]:
    if detail.get("kind") == "group":
        return [leaf for c in detail.get("components") or [] for leaf in _usage_leaves(c.get("detail") or {})]
    return [detail]


def judge_usd(details: dict) -> float:
    """The judge cost rewardkit recorded in reward-details.json."""
    leaves = [leaf for d in details.values() if isinstance(d, dict) for leaf in _usage_leaves(d)]
    return round(sum((leaf.get("usage") or {}).get("cost_usd") or 0.0 for leaf in leaves), 6)


def gated(details: dict) -> bool:
    """Whether finalize.py gate scored the answer (unusable: 0, no judge call), as its details say."""
    criteria = (details.get("valid_answer") or {}).get("criteria") or []
    return any(c.get("name") == "answer_is_usable" for c in criteria)


def word_cap(details: dict) -> float | None:
    criteria = (details.get("valid_answer") or {}).get("criteria") or []
    for c in criteria:
        if c.get("name") == "within_word_cap":
            return float(c["value"])
    return None


class Grader:
    """Grades answers with test.sh; one per process (its semaphore bounds the judge load)."""

    def __init__(self, config: GraderConfig):
        self.config = config
        self.work_dir = Path(config.work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._semaphore: asyncio.Semaphore | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.spent_usd = 0.0
        self.graded = 0
        self.failed = 0
        self.unrecorded = (
            0  # attempts that ended without rewardkit's usage record (aborted, killed, cancelled)
        )
        self._load_spend()

    def _load_spend(self) -> None:
        path = self.work_dir / "judge_spend.json"
        if path.is_file():  # a resumed run keeps counting
            saved = json.loads(path.read_text())
            self.spent_usd, self.graded, self.failed = saved["usd"], saved["graded"], saved["failed"]
            self.unrecorded = saved.get("unrecorded_attempts", 0)

    def _save_spend(self) -> None:
        path = self.work_dir / "judge_spend.json"
        tmp = path.with_suffix(".tmp")
        spend = {
            "usd": round(self.spent_usd, 4),
            "graded": self.graded,
            "failed": self.failed,
            "unrecorded_attempts": self.unrecorded,
        }
        tmp.write_text(json.dumps(spend))
        tmp.replace(path)

    def _limit(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._semaphore, self._loop = asyncio.Semaphore(self.config.max_parallel), loop
        return self._semaphore

    def environment(self, tests: Path, scratch: Path) -> dict[str, str]:
        env = os.environ | {
            "TESTS_DIR": str(tests),
            "OUTPUT_DIR": str(scratch / "app" / "output"),
            "VERIFIER_DIR": str(scratch / "verifier"),
            "PATH": f"{REPO_VENV_BIN}:{OWN_VENV_BIN}:{os.environ.get('PATH', '')}",
            "PYTHONDONTWRITEBYTECODE": "1",
            "REWARDKIT_MAX_CONCURRENT_LLM": "1",
        }
        env.pop("REWARDKIT_JUDGE", None)  # only this config chooses the judge
        if self.config.judge:
            env["REWARDKIT_JUDGE"] = self.config.judge
        return env

    async def grade(self, task: Task, answer: str) -> Grade:
        """The answer's grade, or GradeFailed after `attempts` tries (each a fresh scratch folder)."""
        started = time.monotonic()
        errors: list[str] = []
        spent_here = 0.0
        for attempt in range(1, self.config.attempts + 1):
            scratch = self.work_dir / task.name / uuid.uuid4().hex[:12]
            (scratch / "app" / "output").mkdir(parents=True)
            (scratch / "app" / "output" / "answer.json").write_text(answer, encoding="utf-8")
            try:
                async with self._limit():
                    status, output = await self._run(task, scratch)
            except asyncio.CancelledError:
                self._account(self._partial_spend(scratch))
                self._save_spend()
                raise
            (scratch / "test-output.txt").write_text(output)
            result = self._read(scratch)
            spent = judge_usd(result[1]) if result else self._account(self._partial_spend(scratch))
            if result is not None:
                self.spent_usd += spent
            spent_here += spent
            if result is not None and status == 0:
                rewards, details = result
                self.graded += 1
                self._save_spend()
                if not self.config.keep:
                    shutil.rmtree(scratch, ignore_errors=True)
                return Grade(
                    reward=float(rewards["reward"]),
                    core=float(rewards.get("core", 0.0)),
                    rationale=float(rewards.get("rationale", 0.0)),
                    valid_answer=float(rewards.get("valid_answer", 0.0)),
                    passed=float(rewards.get("passed", 0.0)),
                    gated=gated(details),
                    judge_usd=round(spent_here, 6),
                    within_word_cap=word_cap(details),
                    attempts=attempt,
                    seconds=round(time.monotonic() - started, 2),
                    folder=str(scratch),
                )
            errors.append(f"attempt {attempt}: exit {status}: {output[-400:]}")
            self._save_spend()
            if attempt < self.config.attempts and status != "timeout" and self.config.backoff_s > 0:
                await asyncio.sleep(self.config.backoff_s * attempt * random.uniform(0.5, 1.5))
        self.failed += 1
        self._save_spend()
        tried = f"{task.name}: no grade after {self.config.attempts} attempts"
        raise GradeFailed(f"{tried}; " + " | ".join(errors))

    def _account(self, partial: float | None) -> float:
        """Add a failed attempt's recorded spend; count it as unrecorded when rewardkit left no record."""
        if partial is None:
            self.unrecorded += 1
            return 0.0
        self.spent_usd += partial
        return partial

    async def _run(self, task: Task, scratch: Path) -> tuple[int | str, str]:
        """Verifier exit status (or "timeout") and its output."""
        native = self.config.verifier_backend == "harbor"
        command = (
            (
                str(REPO_VENV_BIN / "python"),
                str(Path(__file__).with_name("harbor_verifier.py")),
                str(task.folder),
                str(scratch),
            )
            if native
            else ("bash", str(task.tests / "test.sh"))
        )
        process = await asyncio.create_subprocess_exec(
            *command,
            env=self.environment(task.tests, scratch),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,  # its own process group, so a timeout ends rewardkit too
        )
        communication = asyncio.create_task(process.communicate())
        status: int | str
        try:
            out, _ = await asyncio.wait_for(asyncio.shield(communication), self.config.timeout_s)
            status = process.returncode if process.returncode is not None else -1
            if native and status == 124:
                status = "timeout"
        except (TimeoutError, asyncio.CancelledError) as exc:
            with contextlib.suppress(ProcessLookupError):
                if native:
                    # LocalEnvironment's commands have their own process groups. Let its cancellation
                    # handler reap the active command and its children before the helper exits.
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            try:
                out, _ = await asyncio.wait_for(asyncio.shield(communication), HARBOR_STOP_GRACE_S)
            except TimeoutError:
                # The native local runner is Linux-only. If its Python helper is stuck, stop it from
                # spawning new commands and kill its active command groups before reaping the helper.
                with contextlib.suppress(ProcessLookupError):
                    os.kill(process.pid, signal.SIGSTOP)
                    children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
                    if native and children.is_file():
                        for child in children.read_text().split():
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(int(child), signal.SIGKILL)
                    os.killpg(process.pid, signal.SIGKILL)
                out, _ = await communication
                if native:
                    shutil.rmtree(scratch / "harbor-verifier-env", ignore_errors=True)
            if isinstance(exc, asyncio.CancelledError):
                raise
            status = "timeout"
            out += f"\nVerifier ran past {self.config.timeout_s} s".encode()
        log = scratch / "verifier" / "test-stdout.txt"
        if native and log.is_file():
            out = log.read_bytes() + b"\n" + out
        return status, out.decode(errors="replace")

    @staticmethod
    def _read(scratch: Path) -> tuple[dict, dict] | None:
        reward_path = scratch / "verifier" / "reward.json"
        if not reward_path.is_file():
            return None
        details_path = scratch / "verifier" / "reward-details.json"
        try:
            rewards = json.loads(reward_path.read_text())
            details = json.loads(details_path.read_text()) if details_path.is_file() else {}
        except (UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(rewards, dict) or not isinstance(details, dict):
            return None
        if any(not isinstance(rewards.get(k), (float, int)) or not math.isfinite(rewards[k]) for k in KEYS):
            return None
        return rewards, details

    @staticmethod
    def _partial_spend(scratch: Path) -> float | None:
        """What a failed attempt's judge calls cost, when rewardkit got as far as writing its details; None
        when it did not (aborted, killed or cancelled: its calls were billed but not recorded)."""
        details_path = scratch / "verifier" / "reward-details.json"
        if not details_path.is_file():
            return None
        try:
            return judge_usd(json.loads(details_path.read_text()))
        except (UnicodeError, json.JSONDecodeError, AttributeError):
            return None
