"""One YAML file describes one server: the model, the Slurm request and the vLLM options.

    .venv/bin/llm-server show configs/qwen3.8-27b.yaml      # validate and print, with the vLLM command line

Unknown keys are refused. `vllm.args` are the options of `vllm serve` by name without the dashes
(`tensor-parallel-size: 2`): true is a bare flag, a mapping becomes JSON, a list becomes several values.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# What `serve.py` sets itself; a config may not.
RESERVED_ARGS = frozenset({"model", "host", "port", "api-key", "served-model-name", "middleware", "seed"})
RESERVED_ENV = frozenset({"VLLM_API_KEY"})


class ConfigError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSource(_Strict):
    repo: str  # Hugging Face id
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")  # a commit, never a branch
    path: Path  # the folder the weights are in
    served_name: str  # what a client passes as `model`

    @model_validator(mode="after")
    def _absolute(self) -> ModelSource:
        if not self.path.is_absolute():
            raise ValueError("model.path must be absolute: the server runs on another node")
        return self


class Slurm(_Strict):
    partition: str
    account: str
    qos: str
    gpu_type: str
    gpus: int = Field(ge=1)
    cpus: int = Field(ge=1)
    mem: str = Field(pattern=r"^\d+[MG]$")
    time: str = Field(pattern=r"^(\d+-)?\d{1,2}:\d{2}:\d{2}$")

    def directives(self) -> list[str]:
        return [
            f"--partition={self.partition}",
            f"--account={self.account}",
            f"--qos={self.qos}",
            f"--gres=gpu:{self.gpu_type}:{self.gpus}",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={self.cpus}",
            f"--mem={self.mem}",
            f"--time={self.time}",
        ]


class Vllm(_Strict):
    args: dict[str, Any] = {}
    env: dict[str, str] = {}

    @model_validator(mode="after")
    def _allowed(self) -> Vllm:
        for key in self.args:
            if not re.fullmatch(r"[a-z][a-z0-9-]*", key):
                raise ValueError(f"vllm.args: {key!r} is not an option name (a-z, 0-9, -; without the --)")
        if taken := sorted(RESERVED_ARGS & set(self.args)):
            raise ValueError(f"vllm.args: the server sets {', '.join(taken)} itself")
        if taken := sorted(RESERVED_ENV & set(self.env)):
            raise ValueError(f"vllm.env: the server sets {', '.join(taken)} itself")
        return self

    def cli(self) -> list[str]:
        words: list[str] = []
        for key, value in self.args.items():
            flag = f"--{key}"
            if value is True:
                words.append(flag)
            elif value is False or value is None:
                continue
            elif isinstance(value, dict):
                words += [flag, json.dumps(value)]
            elif isinstance(value, list):
                words += [flag, *(str(item) for item in value)]
            else:
                words += [flag, str(value)]
        return words


class ServerConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    model: ModelSource
    slurm: Slurm
    vllm: Vllm = Vllm()
    startup_timeout_s: int = Field(default=2400, ge=60)

    @model_validator(mode="after")
    def _gpus_match(self) -> ServerConfig:
        used = 1
        for option in ("tensor-parallel-size", "pipeline-parallel-size", "data-parallel-size"):
            used *= int(self.vllm.args.get(option, 1))
        if used != self.slurm.gpus:
            raise ValueError(f"vLLM would use {used} GPUs, slurm.gpus asks for {self.slurm.gpus}")
        return self

    def command(self, python: str, port: int, seed: int) -> list[str]:
        """The vLLM command line (the API key travels in the environment, where `ps` does not show it).

        `seed`: vLLM's own default is 0 at every start, and requests without a seed draw from that one
        stream, so two servers would replay the same noise."""
        return [
            python,
            "-P",  # the working folder is not a place to import from
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            str(self.model.path),
            "--served-model-name",
            self.model.served_name,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--seed",
            str(seed),
            "--middleware",
            "p2c_llm_servers.guard.Guard",
            *self.vllm.cli(),
        ]


def load_config(path: Path | str) -> ServerConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"cannot read {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must hold a mapping")
    try:
        return ServerConfig.model_validate(raw)
    except ValueError as error:
        raise ConfigError(f"{path}: {error}") from error


def dump_config(config: ServerConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
