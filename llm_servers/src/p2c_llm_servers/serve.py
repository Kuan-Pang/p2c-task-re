"""What the Slurm job runs: start vLLM, publish the endpoint when it answers, take it back when it ends.

python -m p2c_llm_servers.serve <run folder>
"""

from __future__ import annotations

import contextlib
import http.client
import importlib.metadata
import json
import os
import pwd
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from p2c_llm_servers.config import ServerConfig, load_config
from p2c_llm_servers.runs import api_key, now, read_json, set_status, write_json
from p2c_llm_servers.weights import check_present

PORTS = range(20000, 32000)  # below Linux's range for outgoing connections (32768 up)
HEALTH_EVERY_S, HEALTH_TIMEOUT_S, HEALTH_MISSES = 30.0, 20.0, 5  # a ready server that stops answering
STALL_S = 900.0  # requests there all that time and not one token for any of them: the engine hangs
STOP_WAIT_S = 15  # for vLLM to leave after SIGTERM, before SIGKILL; Slurm itself waits 30 s
POLL_S = 5.0
# Lines of vLLM's log worth keeping with the endpoint.
FACTS = {
    "kv_cache_tokens": r"GPU KV cache size:\s*([\d,]+) tokens",
    "max_concurrency_at_full_length": r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x",
}


def free_port(start: int) -> int:
    """A port nobody listens on, looked for from `start` (the job id, so that two servers do not collide)."""
    for offset in range(len(PORTS)):
        port = PORTS[(start + offset) % len(PORTS)]
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with contextlib.suppress(OSError):
                probe.bind(("0.0.0.0", port))
                return port
    raise RuntimeError(f"no free port in {PORTS}")


def user() -> str:
    return pwd.getpwuid(os.getuid()).pw_name  # the job's environment does not have USER


def scratch() -> Path:
    """A folder on the node's own disk for compiled kernels and caches: the home folder is on AFS, whose
    token runs out during a long job. Ours alone, since what is compiled there is run from there."""
    for base in (Path("/lfs/local/0") / user(), Path("/tmp") / user()):
        path = base / "llm_servers_cache"
        with contextlib.suppress(OSError):
            path.mkdir(parents=True, exist_ok=True)
            found = path.lstat()
            if stat.S_ISDIR(found.st_mode) and found.st_uid == base.lstat().st_uid == os.getuid():
                path.chmod(0o700)
                return path
    raise RuntimeError("no writable folder on the node's disk")


def environment(config: ServerConfig, cache: Path, api_key: str) -> dict[str, str]:
    """vLLM's environment: the job's own, caches on the node, no network, no usage reports."""
    kept = ("CUDA_VISIBLE_DEVICES", "LANG", "TMPDIR")
    env = {k: v for k, v in os.environ.items() if k in kept or k.startswith("SLURM_")}
    return {
        **env,
        "USER": user(),
        "LOGNAME": user(),
        "HOME": str(cache),
        "PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
        "XDG_CACHE_HOME": str(cache),
        "XDG_CONFIG_HOME": str(cache / "config"),
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "HF_HOME": str(cache / "hf"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        **config.vllm.env,
        "VLLM_API_KEY": api_key,
    }


def answers(url: str, api_key: str | None = None, timeout: float = 5.0) -> bytes | None:
    request = urllib.request.Request(url)
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.read()
    except (OSError, http.client.HTTPException):  # an error status or a refused connection is an OSError
        return None


def facts(log: Path) -> dict[str, str]:
    text = log.read_text(errors="replace")
    found = {name: re.findall(pattern, text) for name, pattern in FACTS.items()}
    return {name: values[-1] for name, values in found.items() if values}


def progress(url: str) -> tuple[float, float] | None:
    """(requests running or waiting, tokens generated so far) from vLLM's metrics."""
    text = (answers(url, timeout=HEALTH_TIMEOUT_S) or b"").decode(errors="replace")
    values = []
    for name in ("num_requests_running", "num_requests_waiting", "generation_tokens_total"):
        found = re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})? (\S+)$", text, re.MULTILINE)
        if not found:
            return None
        values.append(sum(float(value) for value in found))
    return values[0] + values[1], values[2]


class Server:
    def __init__(self, run: Path) -> None:
        self.run = run
        self.job = os.environ.get("SLURM_JOB_ID", "")
        self.restarts = int(os.environ.get("SLURM_RESTART_COUNT") or 0)
        # A requeued job has the same folder: what this start of it writes is told apart by these.
        self.mine = {"job_id": self.job, "restarts": self.restarts, "node": socket.getfqdn()}
        self.config = load_config(run / "config.yaml")
        self.api_key = api_key(run)
        self.log = run / "vllm.log"
        self.endpoint = run / "endpoint.json"
        self.process: subprocess.Popen | None = None
        self.stopping = threading.Event()

    def stop(self, signum: int, _frame: object) -> None:
        print(f"{now()} got {signal.Signals(signum).name}", flush=True)
        self.stopping.set()

    def wait_ready(self, port: int) -> None:
        deadline = time.monotonic() + self.config.startup_timeout_s
        while not self.stopping.is_set():
            if (code := self.process.poll()) is not None:
                raise RuntimeError(f"vLLM ended with code {code} while starting; see {self.log}")
            if answers(f"http://127.0.0.1:{port}/health") is not None:
                listed = answers(f"http://127.0.0.1:{port}/v1/models", self.api_key)
                names = [model["id"] for model in json.loads(listed or b'{"data": []}')["data"]]
                if self.config.model.served_name not in names:
                    raise RuntimeError(f"the server lists {names}, not {self.config.model.served_name}")
                return
            if time.monotonic() > deadline:
                waited = self.config.startup_timeout_s
                raise RuntimeError(f"vLLM did not answer in {waited} s; see {self.log}")
            self.stopping.wait(POLL_S)

    def superseded(self) -> bool:
        """A later start of the same job has the run's files now (this node was lost, and came back)."""
        status = read_json(self.run / "status.json") or {}
        return status.get("job_id") == self.job and status.get("restarts", 0) > self.restarts

    def publish(self, port: int, began: float, seed: int) -> None:
        if self.superseded():
            raise RuntimeError("a later start of this job is in charge")
        host = self.mine["node"]
        ends = os.environ.get("SLURM_JOB_END_TIME")
        write_json(
            self.endpoint,
            {
                "base_url": f"http://{host}:{port}/v1",
                "model": self.config.model.served_name,
                "api_key_file": str(self.run / "api_key"),
                **self.mine,
                "ends_at": datetime.fromtimestamp(int(ends), UTC).isoformat() if ends else None,
                "seed": seed,
                "revision": self.config.model.revision,
                "vllm": importlib.metadata.version("vllm"),
                "ready_at": now(),
                "startup_s": round(time.monotonic() - began),
                **facts(self.log),
            },
        )
        set_status(self.run, "ready", **self.mine, port=port)
        print(f"{now()} ready on {host}:{port}", flush=True)

    def watch(self, port: int) -> None:
        """Until asked to stop; raises when vLLM ended, does not answer, or hangs."""
        base = f"http://127.0.0.1:{port}"
        misses, checked = 0, time.monotonic()
        tokens, moved = -1.0, time.monotonic()
        while not self.stopping.is_set():
            # A cancelled job's processes are all signalled at once: ours may come a moment later.
            if (code := self.process.poll()) is not None and not self.stopping.wait(POLL_S):
                raise RuntimeError(f"vLLM ended with code {code}; see {self.log}")
            if time.monotonic() - checked >= HEALTH_EVERY_S:
                misses = misses + 1 if answers(f"{base}/health", timeout=HEALTH_TIMEOUT_S) is None else 0
                if misses >= HEALTH_MISSES:
                    raise RuntimeError(f"vLLM did not answer {misses} health checks in a row; see {self.log}")
                found = progress(f"{base}/metrics")
                if found is not None and (found[0] == 0 or found[1] != tokens):
                    tokens, moved = found[1], time.monotonic()
                elif found is not None and time.monotonic() - moved >= STALL_S:
                    raise RuntimeError(f"vLLM has made no token for {STALL_S:.0f} s; see {self.log}")
                checked = time.monotonic()
            self.stopping.wait(POLL_S)

    def end(self, state: str, reason: str) -> None:
        """No endpoint any more, and no process of the server left. Another start's files stay as they are."""
        if (read_json(self.endpoint) or self.mine).items() >= self.mine.items():
            self.endpoint.unlink(missing_ok=True)
        if (read_json(self.run / "status.json") or self.mine).items() >= self.mine.items():
            set_status(self.run, state, **self.mine, reason=reason)
        self.stop_vllm()

    def stop_vllm(self) -> None:
        if self.process is None:
            return
        for sig, wait in ((signal.SIGTERM, STOP_WAIT_S), (signal.SIGKILL, 10)):
            # The whole group, also after its leader ended: the workers are in it.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, sig)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(wait)

    def main(self) -> int:
        began = time.monotonic()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.stop)
        self.endpoint.unlink(missing_ok=True)  # of an earlier start of this run
        (self.run / "job_id").write_text(f"{self.job}\n")  # submit may have been interrupted before it did
        set_status(self.run, "starting", **self.mine)
        try:
            check_present(self.config.model)
            port = free_port(int(os.environ.get("SLURM_JOB_ID", os.getpid())))
            cache = scratch()
            # Another one at every start, so that no two servers replay the same samples.
            seed = (int(self.job or os.getpid()) * 101 + self.restarts) % 2**31
            command = self.config.command(sys.executable, port, seed)
            print(f"{now()} {' '.join(command)}", flush=True)
            with self.log.open("a") as out:
                self.process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=environment(self.config, cache, self.api_key),
                    cwd=cache,
                    start_new_session=True,
                )
            self.wait_ready(port)
            if not self.stopping.is_set():
                self.publish(port, began, seed)
                self.watch(port)
        except Exception as error:  # the reason goes where `llm-server status` finds it
            self.end("failed", f"{type(error).__name__}: {error}")
            print(f"{now()} failed: {error}", flush=True)
            return 1
        self.end("stopped", "asked to stop (cancelled, or the time limit)")
        return 0


if __name__ == "__main__":
    sys.exit(Server(Path(sys.argv[1]).resolve()).main())
