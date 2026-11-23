from __future__ import annotations

import pytest
from conftest import CONFIGS

from p2c_llm_servers.config import ConfigError, dump_config, load_config


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.stem)
def test_the_shipped_configs_load_and_survive_a_round_trip(path, tmp_path):
    config = load_config(path)
    assert config.name == path.stem
    copy = tmp_path / "copy.yaml"
    copy.write_text(dump_config(config))
    assert load_config(copy) == config


def test_the_qwen_server_asks_for_two_a100s_under_qos_il():
    config = load_config(CONFIGS / "qwen3.8-27b.yaml")
    directives = config.slurm.directives()
    for wanted in ("--partition=il", "--qos=il", "--gres=gpu:a100:2", "--nodes=1"):
        assert wanted in directives
    assert str(config.model.path).startswith("/dfs/ssd/project/uce-brain/llm_weights/")


def test_options_become_command_line_words(write_config):
    args = {
        "tensor-parallel-size": 2,
        "flag": True,
        "off": False,
        "none": None,
        "map": {"a": 1},
        "many": [1, "b"],
    }
    config = load_config(write_config(vllm__args=args))
    assert config.vllm.cli() == [
        *("--tensor-parallel-size", "2"),
        "--flag",
        *("--map", '{"a": 1}'),
        *("--many", "1", "b"),
    ]
    command = config.command("/venv/python", 20001, 7)
    assert command[:4] == ["/venv/python", "-P", "-m", "vllm.entrypoints.cli.main"]
    assert command[4:6] == ["serve", "/weights/tiny"]
    assert command[command.index("--seed") + 1] == "7"
    assert command[command.index("--middleware") + 1] == "p2c_llm_servers.guard.Guard"
    assert command[command.index("--port") + 1] == "20001"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"slurm__gpus": 1}, "vLLM would use 2 GPUs, slurm.gpus asks for 1"),
        ({"vllm__args": {"tensor-parallel-size": 2, "data-parallel-size": 2}}, "would use 4 GPUs"),
        ({"vllm__args": {"tensor-parallel-size": 2, "api-key": "x"}}, "the server sets api-key itself"),
        ({"vllm__args": {"tensor-parallel-size": 2, "middleware": "x.y"}}, "sets middleware itself"),
        ({"vllm__args": {"--dtype": "auto"}}, "is not an option name"),
        ({"vllm__env": {"VLLM_API_KEY": "x"}}, "the server sets VLLM_API_KEY itself"),
        ({"model__revision": "main"}, "revision"),
        ({"model__path": "weights"}, "must be absolute"),
        ({"slurm__time": "forever"}, "time"),
        ({"name": "Tiny Server"}, "name"),
        ({"extra": 1}, "extra"),
    ],
)
def test_a_wrong_config_is_refused(write_config, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(**changes))


def test_an_unreadable_config_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")
    (tmp_path / "list.yaml").write_text("- a\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path / "list.yaml")
