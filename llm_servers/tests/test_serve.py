"""The job's own process against a stand-in for vLLM: a small HTTP server with a child process."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from p2c_llm_servers import runs, serve
from p2c_llm_servers.config import dump_config, load_config

FAKE_VLLM = """
import http.server, json, os, subprocess, sys, time
port, mode, pids = int(sys.argv[1]), sys.argv[2], sys.argv[3]
print("GPU KV cache size: 1,234,567 tokens", flush=True)
print("Maximum concurrency for 262,144 tokens per request: 4.71x", flush=True)
if mode == "crash":
    sys.exit(3)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
with open(pids, "w") as out:
    out.write(f"{os.getpid()} {child.pid}")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        allowed = self.headers.get("Authorization") == "Bearer " + os.environ["VLLM_API_KEY"]
        if self.path == "/metrics":
            count = 5 if mode in ("stall", "wait", "idle") else int(time.monotonic() * 100)
            busy = 0 if mode in ("idle", "wait") else 2
            waiting = 2 if mode == "wait" else 0
            self.send_response(200)
            self.end_headers()
            for name, value in (
                ("num_requests_running", busy),
                ("num_requests_waiting", waiting),
                ("generation_tokens_total", count),
            ):
                self.wfile.write(f'vllm:{name}{{e="0"}} {value}.0\\n'.encode())
            return
        ok = self.path == "/health" or (self.path == "/v1/models" and allowed)
        self.send_response(200 if ok else 401)
        self.end_headers()
        if ok:
            name = "other/model" if mode == "wrong" else "org/tiny"
            self.wfile.write(json.dumps({"data": [{"id": name}]}).encode())
    def log_message(self, *a):
        pass
server = http.server.HTTPServer(("0.0.0.0", port), Handler)
if mode == "dies":
    server.timeout = 1
    for _ in range(3):
        server.handle_request()
    sys.exit(9)
server.serve_forever()
"""
# The server process, with the command replaced and the polling quick.
DRIVER = """
import sys
from pathlib import Path
from p2c_llm_servers import config, serve
fake, mode, pids, run = sys.argv[1:]
config.ServerConfig.command = lambda self, python, port, seed: [python, fake, str(port), mode, pids]
serve.POLL_S, serve.STOP_WAIT_S = 0.1, 2
serve.HEALTH_EVERY_S, serve.HEALTH_TIMEOUT_S, serve.HEALTH_MISSES, serve.STALL_S = 0.1, 0.5, 3, 1.5
serve.check_present = lambda model: {}
serve.importlib.metadata.version = lambda name: "0.0"
sys.exit(serve.Server(Path(run)).main())
"""


@pytest.fixture
def start(tmp_path, home, config):
    fake = tmp_path / "fake_vllm.py"
    fake.write_text(FAKE_VLLM)
    run = runs.new_run(config.name)
    (run / "config.yaml").write_text(dump_config(config))
    started = []
    slurm = {"SLURM_JOB_ID": "123456", "SLURM_JOB_END_TIME": "1800000000"}

    def go(mode: str, restarts: int = 0) -> tuple[Path, subprocess.Popen, Path]:
        pids = tmp_path / f"pids{restarts}"
        command = [sys.executable, "-c", DRIVER, str(fake), mode, str(pids), str(run)]
        started.append(
            subprocess.Popen(command, env={**os.environ, **slurm, "SLURM_RESTART_COUNT": str(restarts)})
        )
        return run, started[-1], pids

    yield go
    for process in started:
        process.kill()
        process.wait()


def until(condition, seconds: float = 20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.05)
    raise AssertionError("it never happened")


def running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_server_publishes_its_endpoint_and_takes_it_back_when_stopped(start, sig):
    run, process, pids = start("serve")
    endpoint = until(lambda: runs.read_json(run / "endpoint.json"))
    assert endpoint["model"] == "org/tiny" and endpoint["revision"] == "a" * 40
    assert (endpoint["job_id"], endpoint["restarts"]) == ("123456", 0) and runs.job_id(run) == "123456"
    assert endpoint["ends_at"] == "2027-01-15T08:00:00+00:00"
    assert endpoint["kv_cache_tokens"] == "1,234,567"
    assert endpoint["max_concurrency_at_full_length"] == "4.71"
    assert runs.read_json(run / "status.json")["state"] == "ready"
    request = urllib.request.Request(endpoint["base_url"] + "/models")
    request.add_header("Authorization", f"Bearer {runs.api_key(run)}")
    assert json.load(urllib.request.urlopen(request, timeout=5))["data"][0]["id"] == "org/tiny"
    members = [int(pid) for pid in pids.read_text().split()]
    assert all(running(pid) for pid in members)
    process.send_signal(sig)
    assert process.wait(20) == 0
    assert not (run / "endpoint.json").exists()
    assert runs.read_json(run / "status.json")["state"] == "stopped"
    until(lambda: not any(running(pid) for pid in members))


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("crash", "ended with code 3 while starting"),
        ("wrong", "lists .'other/model'."),
        ("dies", "ended with code 9"),
        ("stall", "has made no token for"),
        ("wait", "has made no token for"),
    ],
)
def test_a_server_that_fails_says_why_and_leaves_nothing_behind(start, mode, reason):
    run, process, pids = start(mode)
    assert process.wait(30) == 1
    status = runs.read_json(run / "status.json")
    assert status["state"] == "failed"
    assert re.search(reason, status["reason"]), status["reason"]
    assert not (run / "endpoint.json").exists()
    if pids.exists():
        until(lambda: not any(running(int(pid)) for pid in pids.read_text().split()))


def test_a_ready_server_that_stops_answering_is_ended(start):
    run, process, pids = start("serve")
    until(lambda: runs.read_json(run / "endpoint.json"))
    os.kill(int(pids.read_text().split()[0]), signal.SIGSTOP)
    assert process.wait(30) == 1
    assert "health checks in a row" in runs.read_json(run / "status.json")["reason"]
    assert not (run / "endpoint.json").exists()
    until(lambda: not any(running(int(pid)) for pid in pids.read_text().split()))


@pytest.mark.parametrize("mode", ["idle", "serve"])  # no requests and no tokens; requests and tokens
def test_a_healthy_server_is_not_taken_for_a_hanging_one(start, mode):
    run, process, _ = start(mode)
    until(lambda: runs.read_json(run / "endpoint.json"))
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(4)
    assert (run / "endpoint.json").exists()


def test_a_start_that_ends_leaves_the_files_of_the_next_start_alone(start):
    run, old, _ = start("serve")
    first = until(lambda: runs.read_json(run / "endpoint.json"))
    _, new, _ = start("serve", restarts=1)
    later = until(lambda: (at := runs.read_json(run / "endpoint.json")) and at["restarts"] == 1 and at)
    assert later["seed"] != first["seed"]
    old.send_signal(signal.SIGTERM)
    assert old.wait(20) == 0
    assert runs.read_json(run / "endpoint.json") == later
    assert runs.read_json(run / "status.json")["state"] == "ready"
    new.send_signal(signal.SIGTERM)
    assert new.wait(20) == 0 and not (run / "endpoint.json").exists()


def test_a_start_that_is_late_does_not_publish_over_the_next_start(start):
    run, new, _ = start("serve", restarts=1)
    later = until(lambda: runs.read_json(run / "endpoint.json"))
    server = serve.Server(run)
    server.mine, server.job, server.restarts = {**server.mine, "job_id": "123456"}, "123456", 0
    with pytest.raises(RuntimeError, match="a later start"):
        server.publish(1, 0.0, 0)
    server.end("failed", "late")
    assert runs.read_json(run / "endpoint.json") == later
    assert runs.read_json(run / "status.json")["state"] == "ready"


def test_a_cancelled_job_is_stopped_and_not_failed_when_vllm_goes_first(start):
    run, process, pids = start("serve")
    until(lambda: runs.read_json(run / "endpoint.json"))
    os.kill(int(pids.read_text().split()[0]), signal.SIGKILL)
    time.sleep(0.02)
    process.send_signal(signal.SIGTERM)
    process.wait(20)
    assert runs.read_json(run / "status.json")["state"] == "stopped"


def test_misses_count_only_in_a_row(config, home, monkeypatch):
    """Two misses, an answer, two misses: the server lives (three in a row would end it)."""
    run = runs.new_run(config.name)
    (run / "config.yaml").write_text(dump_config(config))
    server = serve.Server(run)
    server.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    replies = [None, None, b"", None, None, b""]

    def answer(url, *args, **kwargs):
        if not url.endswith("/health"):
            return None
        if len(replies) == 1:
            server.stopping.set()
        return replies.pop(0)

    for name, value in (("answers", answer), ("HEALTH_EVERY_S", 0.0), ("HEALTH_MISSES", 3), ("POLL_S", 0.01)):
        monkeypatch.setattr(serve, name, value)
    try:
        server.watch(1)
        replies += [None] * 3
        server.stopping.clear()
        with pytest.raises(RuntimeError, match="3 health checks in a row"):
            server.watch(1)
    finally:
        server.process.kill()
        server.process.wait()


def test_progress_adds_up_the_label_sets(monkeypatch):
    lines = [
        "# HELP vllm:num_requests_running x",
        'vllm:num_requests_running{engine="0"} 1.0',
        'vllm:num_requests_running{engine="1"} 2.0',
        'vllm:num_requests_waiting{engine="0"} 4.0',
        'vllm:generation_tokens_total{engine="0"} 1e+03',
        'vllm:generation_tokens_total{engine="1"} 5.0',
        'vllm:generation_tokens_created{engine="0"} 9e9',
    ]
    monkeypatch.setattr(serve, "answers", lambda *a, **k: "\n".join(lines).encode())
    assert serve.progress("x") == (7.0, 1005.0)
    monkeypatch.setattr(serve, "answers", lambda *a, **k: None)
    assert serve.progress("x") is None


def test_a_reply_that_is_not_http_or_is_cut_off_is_no_answer():
    for reply in (b"what?\r\n", b"HTTP/1.1 200 OK\r\nContent-Length: 99\r\n\r\nshort"):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()

            def serve_once(listener=listener, reply=reply):
                connection, _ = listener.accept()
                connection.recv(1000)
                connection.sendall(reply)
                connection.close()

            thread = threading.Thread(target=serve_once)
            thread.start()
            assert serve.answers(f"http://127.0.0.1:{listener.getsockname()[1]}/health") is None
            thread.join()


def test_the_cache_folder_is_ours_alone(tmp_path, monkeypatch):
    real = Path
    monkeypatch.setattr(serve, "Path", lambda p: tmp_path / str(p).strip("/") if p != "/tmp" else tmp_path)
    (tmp_path / "lfs/local/0" / serve.user()).mkdir(parents=True)
    (tmp_path / serve.user()).mkdir()
    first = serve.scratch()
    assert first == tmp_path / "lfs/local/0" / serve.user() / "llm_servers_cache"
    assert first.stat().st_mode & 0o777 == 0o700
    first.rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    first.symlink_to(elsewhere)  # somebody else's doing: the next place is used
    assert serve.scratch() == tmp_path / serve.user() / "llm_servers_cache"
    assert isinstance(first, real)


def test_a_server_that_never_answers_fails_at_the_deadline(start, home, config):
    run, process, _ = start("serve")
    process.kill()
    process.wait()
    server = serve.Server(run)
    server.config = config.model_copy(update={"startup_timeout_s": 0})
    server.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with pytest.raises(RuntimeError, match="did not answer in 0 s"):
            server.wait_ready(serve.free_port(1))
    finally:
        server.process.kill()
        server.process.wait()


def test_vllm_gets_no_secret_of_the_job_and_no_network(config, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("SLURM_JOB_ID", "5")
    config = config.model_copy(
        update={"vllm": config.vllm.model_copy(update={"env": {"OMP_NUM_THREADS": "1"}})}
    )
    env = serve.environment(config, tmp_path, "the-key")
    assert "ANTHROPIC_API_KEY" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1" and env["SLURM_JOB_ID"] == "5"
    assert env["HF_HUB_OFFLINE"] == env["VLLM_NO_USAGE_STATS"] == "1"
    assert env["VLLM_API_KEY"] == "the-key" and env["OMP_NUM_THREADS"] == "1"
    assert env["HOME"] == str(tmp_path) and env["USER"]


def test_a_port_in_use_is_passed_over():
    first = serve.free_port(7)
    with socket.socket() as taken:
        taken.bind(("0.0.0.0", first))
        taken.listen()
        assert serve.free_port(first - serve.PORTS.start) != first


def test_the_config_a_server_reads_is_the_runs_own_copy(start, home):
    run, process, _ = start("serve")
    process.kill()
    assert serve.Server(run).config == load_config(run / "config.yaml")
