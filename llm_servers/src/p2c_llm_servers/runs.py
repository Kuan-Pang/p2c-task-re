"""Run folders: one per submitted server, under outputs/llm_servers/ of the repo (LLM_SERVERS_HOME moves it).

<name>-<YYYYmmdd-HHMMSS>/
    config.yaml      the config as it was when the job was submitted; the job reads this copy
    job.sbatch       the job script
    job_id           the Slurm job
    api_key          the server's key, owner-only (as is the folder)
    slurm-<job>.log  this package's own log, and vLLM's output in vllm.log
    status.json      starting | ready | stopped | failed, with times and the reason
    endpoint.json    base_url, model, node, ...: written when the server is ready, removed when it ends.
                         After a hard end (a lost node) it stays: `cli.endpoint` asks Slurm and the server
"""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # the llm_servers folder


class RunError(RuntimeError):
    pass


def home() -> Path:
    path = Path(os.environ.get("LLM_SERVERS_HOME") or PROJECT.parent / "outputs" / "llm_servers").resolve()
    if re.search(r"[\s'\"%\\]", str(path)):  # it goes into an #SBATCH line
        raise RunError(f"{path}: blanks, quotes, % and backslashes are not allowed in the runs' folder")
    return path


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run(name: str) -> Path:
    home().mkdir(parents=True, exist_ok=True)
    run = home() / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    try:
        run.mkdir(mode=0o700)
    except FileExistsError as error:
        raise RunError(f"{run.name} was submitted this very second; try again") from error
    run.chmod(0o700)
    key = run / "api_key"
    handle = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w") as out:
        out.write(secrets.token_urlsafe(32))
    return run


def all_runs() -> list[Path]:
    """Every run, oldest first (by the time in its name)."""
    found = [path.parent for path in home().glob("*/job.sbatch")]
    return sorted(found, key=lambda run: run.name[-15:])


def find_runs(wanted: str | None) -> list[Path]:
    """The runs `wanted` may mean, oldest first: one by its folder name or path or its Slurm job, all of a
    server by its name, every run for None. Never empty."""
    if wanted and Path(wanted).is_dir() and (Path(wanted) / "job.sbatch").is_file():
        return [Path(wanted).resolve()]
    matches = [
        run for run in all_runs() if wanted is None or wanted in (run.name, run.name[:-16], job_id(run))
    ]
    if not matches:
        raise RunError(f"no run {wanted or ''} under {home()}".replace("  ", " "))
    return matches


def job_id(run: Path) -> str | None:
    path = run / "job_id"
    return path.read_text().strip() if path.is_file() else None


def write_json(path: Path, data: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=1) + "\n")
    partial.replace(path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def set_status(run: Path, state: str, **more: object) -> None:
    write_json(run / "status.json", {"state": state, "at": now(), **more})


def api_key(run: Path) -> str:
    return (run / "api_key").read_text().strip()
