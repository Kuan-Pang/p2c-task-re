"""tasks.py: the prompt is Harbor's (strip_canary), and the datasets load."""

from __future__ import annotations

import json
import subprocess

import pytest
from conftest import HELD_OUT, REPO, TRAIN, needs
from harbor.models.task.task import Task as HarborTask

from p2c_rl_tinker.tasks import load_tasks, strip_canary

HARBOR_PYTHON = REPO / ".venv" / "bin" / "python"


def test_strip_canary_drops_the_marker_and_the_blank_lines_after_it():
    text = "<!-- p2c-canary 62b3 -->\n\n\n# Background\n\nText\n"
    assert strip_canary(text) == "# Background\n\nText\n"
    assert strip_canary("# Background\n") == "# Background\n"
    assert strip_canary("# a canary comment\n<!-- CANARY -->\nBody") == "Body"


def test_loads_a_single_turn_harbor_task_and_honors_its_verifier_file_rules(tmp_path):
    folder = tmp_path / "addition"
    tests = folder / "tests"
    tests.mkdir(parents=True)
    (folder / "environment").mkdir()
    (folder / "task.toml").write_text('schema_version = "1.4"\n')
    (folder / "instruction.md").write_text("<!-- CANARY -->\n\nWhat is 2 + 3?\n")
    (tests / "test.sh").write_text("exit 1\n")  # Loading a task only reads its definition.

    (loaded,) = load_tasks(tmp_path)
    assert loaded.prompt == HarborTask(folder).instruction == "What is 2 + 3?\n"
    assert (loaded.name, loaded.family, loaded.paper_id) == ("addition", "unknown", "")

    (tests / ".harborignore").write_text("test.sh\n")
    with pytest.raises(ValueError, match=r"test\.sh"):
        load_tasks(tmp_path)


@needs(TRAIN)
@needs(HELD_OUT)
@pytest.mark.skipif(not HARBOR_PYTHON.exists(), reason="the repo venv (with Harbor) is not set up")
def test_the_prompt_is_harbors_for_every_task_of_both_datasets():
    tasks = load_tasks(TRAIN) + load_tasks(HELD_OUT)
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from harbor.models.task.task import strip_canary\n"
        "paths = json.loads(sys.stdin.read())\n"
        "print(json.dumps([strip_canary(Path(p).read_text()) for p in paths]))\n"
    )
    paths = [str(t.folder / "instruction.md") for t in tasks]
    done = subprocess.run(
        [str(HARBOR_PYTHON), "-c", script],
        input=json.dumps(paths),
        capture_output=True,
        text=True,
        check=True,
    )
    harbors = json.loads(done.stdout)
    assert [t.prompt for t in tasks] == harbors
    assert all(not t.prompt.startswith("<!--") for t in tasks)


@needs(TRAIN)
def test_rr106_loads_106_tasks_with_their_families():
    tasks = load_tasks(TRAIN)
    assert len(tasks) == 106
    counts = {f: sum(t.family == f for t in tasks) for f in {t.family for t in tasks}}
    assert counts == {"F1": 31, "F2": 48, "F3": 3, "F4": 19, "F7": 5}
    assert all(t.paper_id for t in tasks)


@needs(TRAIN)
@needs(HELD_OUT)
def test_the_held_out_set_shares_no_task_and_no_paper():
    train, held_out = load_tasks(TRAIN), load_tasks(HELD_OUT)
    assert len(held_out) == 35
    assert not {t.name for t in train} & {t.name for t in held_out}
    assert not {t.paper_id for t in train} & {t.paper_id for t in held_out}


def test_a_folder_that_is_not_a_dataset_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no task folders"):
        load_tasks(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        load_tasks(tmp_path / "missing")
    (tmp_path / "t1").mkdir()
    (tmp_path / "t1" / "task.toml").write_text("[metadata]\nfamily = 'F2'\n")
    with pytest.raises(ValueError, match="instruction.md"):
        load_tasks(tmp_path)
