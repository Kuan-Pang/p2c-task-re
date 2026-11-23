from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest
import yaml

from p2c_llm_servers.config import ServerConfig, load_config

CONFIGS = Path(__file__).parents[1] / "configs"
RAW = {
    "name": "tiny",
    "model": {"repo": "org/tiny", "revision": "a" * 40, "path": "/weights/tiny", "served_name": "org/tiny"},
    "slurm": {
        "partition": "il",
        "account": "infolab",
        "qos": "il",
        "gpu_type": "a100",
        "gpus": 2,
        "cpus": 4,
        "mem": "8G",
        "time": "1:00:00",
    },
    "vllm": {"args": {"tensor-parallel-size": 2}},
}


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "runs"
    monkeypatch.setenv("LLM_SERVERS_HOME", str(path))
    return path


@pytest.fixture
def write_config(tmp_path):
    """Write RAW with changes ({"slurm.gpus": 1}) and give the file's path."""

    def write(**changes) -> Path:
        raw = yaml.safe_load(yaml.safe_dump(RAW))
        for dotted, value in changes.items():
            *path, last = dotted.split("__")
            node = raw
            for key in path:
                node = node[key]
            node[last] = value
        target = tmp_path / "server.yaml"
        target.write_text(yaml.safe_dump(raw, sort_keys=False))
        return target

    return write


@pytest.fixture
def config(write_config) -> ServerConfig:
    return load_config(write_config())


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    """Put a program of that name first on PATH; returns the file its arguments are written to."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")

    def add(name: str, body: str) -> Path:
        calls = tmp_path / f"{name}.calls"
        program = folder / name
        program.write_text(f'#!/bin/bash\necho "$@" >> {calls}\n{body}\n')
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
        return calls

    return add


@pytest.fixture
def python_with_vllm(tmp_path) -> Path:
    folder = tmp_path / "venv"
    folder.mkdir()
    (folder / "vllm").touch()
    (folder / "python").symlink_to(sys.executable)
    return folder / "python"
