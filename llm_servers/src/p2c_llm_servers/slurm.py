"""The Slurm side: the job script of a run, submitting it, asking about it, cancelling it."""

from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from p2c_llm_servers.config import ServerConfig, dump_config
from p2c_llm_servers.runs import PROJECT, RunError, new_run

# The server gets SIGTERM this long before its time limit, to leave the endpoint cleanly.
TERM_BEFORE_END_S = 60
ASK_TIMEOUT_S = 30
# The states a job ends in; in any other it may still become, or be, a server.
OVER = frozenset(
    [
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    ]
)


@dataclass(frozen=True)
class Job:
    state: str  # Slurm's word, or UNKNOWN when neither scontrol nor the accounting knows the job
    reason: str = ""
    node: str = ""
    restarts: int = 0
    start: str = ""

    @property
    def over(self) -> bool:
        return self.state in OVER or self.state == "UNKNOWN"

    @property
    def stuck(self) -> bool:
        """Still in the queue, but it will not start by itself."""
        held = "held" in self.reason.lower() or self.reason == "DependencyNeverSatisfied"
        return self.state in ("REQUEUE_HOLD", "SPECIAL_EXIT") or (self.state == "PENDING" and held)

    def __str__(self) -> str:
        if self.state == "RUNNING":
            return f"RUNNING on {self.node}"
        if self.state == "PENDING":
            return f"PENDING ({self.reason}; estimated start {self.start})"
        return f"{self.state} ({self.reason})" if self.reason not in ("", "None") else self.state


def job_script(config: ServerConfig, run: Path, python: Path) -> str:
    directives = [
        f"--job-name=llm-{config.name}",
        *config.slurm.directives(),
        f"--output={run}/slurm-%j.log",
        f"--signal=B:TERM@{TERM_BEFORE_END_S}",
        "--requeue",  # after a node failure: the same run starts again elsewhere, with the same key
        "--open-mode=append",
        "--export=NIL",  # nothing of the submitting shell, so no API key of it either
    ]
    lines = ["#!/bin/bash", *(f"#SBATCH {d}" for d in directives)]
    command = [str(python), "-u", "-m", "p2c_llm_servers.serve", str(run)]
    # `exec`: the signal goes to the batch shell, and the server must be the one to get it.
    lines += ["set -euo pipefail", f"cd {shlex.quote(str(PROJECT))}", "exec " + shlex.join(command)]
    return "\n".join(lines) + "\n"


def submit(config: ServerConfig, python: Path | None = None, test_only: bool = False) -> tuple[Path, str]:
    """Make the run folder and submit its job. Returns the folder and what sbatch said."""
    python = python or PROJECT / ".venv/bin/python"
    if not (python.parent / "vllm").is_file():
        raise RunError(f"no vLLM in {python.parent} (uv sync --extra vllm)")
    run = new_run(config.name)
    (run / "config.yaml").write_text(dump_config(config))
    script = run / "job.sbatch"
    script.write_text(job_script(config, run, python))
    command = ["sbatch", "--parsable", *(["--test-only"] if test_only else []), str(script)]
    done = subprocess.run(command, capture_output=True, text=True)
    said = (done.stdout + done.stderr).strip()
    if test_only or done.returncode:
        for path in sorted(run.iterdir()):
            path.unlink()
        run.rmdir()
        if done.returncode:
            raise RunError(f"sbatch refused the job: {said}")
        return run, said
    job = done.stdout.strip().split(";")[0]
    (run / "job_id").write_text(job + "\n")  # the job writes it too, should this be interrupted here
    return run, job


class SlurmError(RunError):
    """Slurm did not answer: nothing is known about the job."""


def ask(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=ASK_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise SlurmError(f"{command[0]} gave no answer in {ASK_TIMEOUT_S} s") from error


def job(number: str) -> Job:
    """What Slurm knows of a job. SlurmError when Slurm does not answer."""
    done = ask("scontrol", "show", "job", "-o", number)
    if done.returncode == 0 and done.stdout.strip():
        text = done.stdout.strip().splitlines()[-1]

        def field(name: str, pattern: str = r"\S+") -> str:
            found = re.search(rf"(?:^|\s){name}=({pattern})", text)
            return found[1] if found else ""

        return Job(
            state=field("JobState"),
            reason=field("Reason", r".*?(?=\s\w+=|$)"),  # may have spaces
            node=field("NodeList"),
            restarts=int(field("Restarts") or 0),
            start=field("StartTime"),
        )
    if "Invalid job id" not in done.stderr:
        raise SlurmError(f"scontrol failed: {done.stderr.strip()}")
    done = ask("sacct", "-n", "-X", "-P", "-j", number, "-o", "State")
    if done.returncode:
        raise SlurmError(f"sacct failed: {done.stderr.strip()}")
    lines = done.stdout.split("\n")
    words = lines[0].split()  # "CANCELLED by 1234"
    return Job(state=words[0]) if words else Job(state="UNKNOWN")


def cancel(number: str) -> None:
    done = ask("scancel", number)
    if done.returncode:
        raise RunError(f"scancel {number}: {done.stderr.strip()}")
