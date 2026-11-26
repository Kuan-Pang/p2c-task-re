"""exp_oracle.native_tasks: the T-A / T-B generator on the mini atlas, the masking and the word-overlap
baseline, the task folder it writes, and its rewardkit criterion (run with a stand-in for rewardkit, and
with rewardkit itself when it is installed)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest
from atlas_fixtures import mini_index, mini_store

from p2c_task_re.exp_oracle import native_tasks
from p2c_task_re.exp_oracle.native_tasks import (
    MASK,
    NativeError,
    NativeGenerator,
    content_tokens,
    core_keys,
    cut,
    generate,
    lexical_pick,
    mask,
    masker,
)


@pytest.fixture(scope="module")
def generator() -> NativeGenerator:
    return NativeGenerator(mini_store())


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    out = tmp_path_factory.mktemp("native") / "atlas_native_mini"
    return out, generate(mini_index(), out)


# --- masking and the baseline --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "text", "masked"),
    [
        (
            ["IL-6"],
            "IL6 and IL-6 and il 6 rose; IL-6R did not",
            f"{MASK} and {MASK} and {MASK} rose; IL-6R did not",
        ),
        (["TNF-α"], "TNF-alpha, TNFα and TNF α", f"{MASK}, {MASK} and {MASK}"),
        (["IFN-gamma"], "IFN-γ up", f"{MASK} up"),
        (
            ["BRD4"],
            "shBRD4 and siBRD4 cut BRD4-KO; BRD40 stayed",
            f"{MASK} and {MASK} cut {MASK}-KO; BRD40 stayed",
        ),
        (["ZX-17"], "ZX-17-tolerant cells; zx17 too", f"{MASK}-tolerant cells; {MASK} too"),
        (["factor f9"], "Factor F9 and factor-f9", f"{MASK} and {MASK}"),
        (["set", "a"], "set a value", "set a value"),  # plain words and single letters are not masked alone
    ],
)
def test_masking_finds_every_spelling_by_whole_word(names: list[str], text: str, masked: str) -> None:
    assert mask(text, masker(names)) == masked


def test_masking_with_no_usable_name_changes_nothing() -> None:
    assert masker(["", "x", "the"]) is None
    assert mask("anything", None) == "anything"


def test_the_baseline_picks_the_option_with_the_most_shared_words_and_no_tie() -> None:
    shown = "Loss of lipid droplets and SMAD2 phosphorylation"
    options = {"A": "lipid droplets SMAD2 inhibitor", "B": "lipid medium", "C": "nothing alike"}
    assert lexical_pick(shown, options) == "A"
    assert lexical_pick(shown, {"A": "lipid", "B": "droplets"}) is None  # a tie is no pick
    assert lexical_pick(shown, {"A": "zzz", "B": "yyy"}) is None  # no overlap
    assert "agent" not in content_tokens(f"{MASK} rose in cells") and "rose" in content_tokens("rose")


def test_cut_stops_at_a_word() -> None:
    assert cut("short  text", 300) == "short text"
    long = "word " * 100
    assert len(cut(long, 50)) <= 51 and cut(long, 50).endswith("word…")


def test_core_keys_drop_the_disease_state() -> None:
    assert core_keys(["compound|zx17", "disease_state|tumor", ""]) == frozenset({"compound|zx17", ""})


# --- the pools and the tasks ---------------------------------------------------------------------------


def test_the_pools_follow_the_arm_rules(generator: NativeGenerator) -> None:
    # E1 and E19 repeat a core key set, E3 and E9 have 2 arms; E11 is the one experiment with 4.
    assert generator.ta_pool() == [2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20]
    assert generator.tb_pool() == [11]


def test_a_ta_task_masks_every_option_agent_and_keeps_the_gold_hidden(generator: NativeGenerator) -> None:
    task = generator.make_ta(11)
    assert task is not None and task.kind == "native_ta" and task.split == "eval"
    assert task.paper_id == "2026.02.17.000004" and task.state_key == generator.experiments[11].state_key
    assert sorted(task.option_rids.values()) == [30, 31, 32, 33] and list(task.options) == [
        "A",
        "B",
        "C",
        "D",
    ]
    names = [name for arm in generator.arms[11] for name in generator.names(arm)]
    pattern = masker(names)
    assert pattern is not None and not pattern.search(task.shown.replace(MASK, ""))
    outcome = generator.view.outcomes([task.target_rid])[task.target_rid].delta
    assert task.shown == cut(mask(outcome, pattern), native_tasks.OUTCOME_CHARS)
    assert task.options[task.gold] == cut(generator.view.record(task.target_rid).pert_text, 300)
    assert task.lexical_solvable == (lexical_pick(task.shown, task.options) == task.gold)


def test_a_tb_task_shows_the_perturbation_and_masked_outcomes(generator: NativeGenerator) -> None:
    task = generator.make_tb(11)
    assert task is not None and task.kind == "native_tb" and len(task.options) == 4
    assert task.shown == cut(
        generator.view.record(task.target_rid).pert_text, native_tasks.PERTURBATION_CHARS
    )
    cores = {core_keys(generator.view.record(rid).perturbagen_keys) for rid in task.option_rids.values()}
    assert len(cores) == 4  # four distinct core key sets
    names = [name for arm in generator.arms[11] for name in generator.names(arm)]
    assert all(not masker(names).search(text.replace(MASK, "")) for text in task.options.values())


def test_choices_are_deterministic_and_follow_the_seed() -> None:
    one, two = NativeGenerator(mini_store()), NativeGenerator(mini_store())
    assert [vars(t) for t in one.tasks()] == [vars(t) for t in two.tasks()]
    other = NativeGenerator(mini_store(), seed=7)
    picks = {t.task_id: (t.gold, t.target_rid) for t in one.tasks()}
    moved = {t.task_id: (t.gold, t.target_rid) for t in other.tasks()}
    assert picks.keys() == moved.keys() and picks != moved


def test_the_split_is_by_paper_date_and_undated_papers_are_skipped(built: tuple[Path, dict]) -> None:
    _, manifest = built
    by_id = {entry["task_id"]: entry for entry in manifest["tasks"]}
    assert not [task for task in by_id if "000042" in task]  # P5 has no date
    assert manifest["skipped"] == {"undated paper": 2}
    assert by_id["native-ta-2025.06.30.000007-e17"]["split"] == "train"  # 2025-06-30 < 2025-07-01
    assert by_id["native-ta-2025.11.02.000002-e5"]["split"] == "eval"
    assert manifest["pools"] == {"ta": 16, "tb": 1}
    counts = manifest["counts"]["tasks"]
    assert counts["native_ta"] == 14 and counts["native_tb"] == 1 and counts["all"] == 15
    assert counts["train"] + counts["eval"] == 15
    assert manifest["counts"]["lexical_solvable"]["all"] == sum(
        t["lexical_solvable"] for t in manifest["tasks"]
    )


# --- the task folder -----------------------------------------------------------------------------------


def test_every_task_folder_is_well_formed(built: tuple[Path, dict]) -> None:
    out, manifest = built
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    assert [p.name for p in folders] == [t["task_id"] for t in manifest["tasks"]]
    for folder in folders:
        files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        assert files == [
            "environment/README.md",
            "instruction.md",
            "solution/solve.sh",
            "task.toml",
            "tests/core/answer.py",
            "tests/gold.json",
            "tests/reward.toml",
            "tests/test.sh",
        ]
        toml = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))
        meta = toml["metadata"]
        assert toml["task"]["name"] == f"p2c/{folder.name}" and "env" not in toml["verifier"]
        assert meta["family"] == "F4" and meta["kind"] in ("native_ta", "native_tb")
        assert meta["split"] in ("train", "eval") and meta["index_id"] == mini_store().index_id
        gold = json.loads((folder / "tests" / "gold.json").read_text(encoding="utf-8"))
        schema = json.loads(meta["answer_schema"])
        assert schema["properties"]["choice"]["enum"] == list(gold["options"])
        assert gold["answer"]["choice"] in gold["options"]
        assert meta["rids"] == sorted(gold["options"].values(), key=lambda h: int(h[1:]))
        assert isinstance(meta["lexical_solvable"], bool)
        instruction = (folder / "instruction.md").read_text(encoding="utf-8")
        assert instruction.startswith("<!-- p2c-canary") and "# Answer format" in instruction
        assert '"choice": "' + "|".join(gold["options"]) + '"' in instruction
        assert not re.search(r"\b[REP]\d+\b", instruction)  # no handle, so no gold, reaches the question
        reward = tomllib.loads((folder / "tests" / "reward.toml").read_text(encoding="utf-8"))
        assert reward == {
            "reward": [{"name": "reward", "aggregation": "weighted-mean", "weights": {"core": 1.0}}]
        }
        for script in ("tests/test.sh", "solution/solve.sh"):
            assert os.access(folder / script, os.X_OK)


def test_a_target_that_holds_files_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("x", encoding="utf-8")
    with pytest.raises(NativeError, match="already holds files"):
        generate(mini_index(), tmp_path / "out")
    assert native_tasks.main(["--index", str(mini_index()), "--out", str(tmp_path / "out")]) == 1
    assert (
        native_tasks.main(["--index", str(mini_index()), "--out", str(tmp_path / "s"), "--types", "tb"]) == 0
    )
    assert "1 tasks ->" in capsys.readouterr().out
    assert (
        native_tasks.main(["--index", str(mini_index()), "--out", str(tmp_path / "z"), "--types", "tc"]) == 1
    )


def test_limit_keeps_a_sample_of_each_pool(tmp_path: Path) -> None:
    manifest = generate(mini_index(), tmp_path / "small", types=["ta"], limit=3)
    assert len(manifest["tasks"]) <= 3 and all(t["kind"] == "native_ta" for t in manifest["tasks"])


# --- the criterion -------------------------------------------------------------------------------------


def load_criterion(tests_dir: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """tests/core/answer.py with a stand-in `rewardkit.criterion` that returns the function as it is."""
    stub = types.ModuleType("rewardkit")
    stub.criterion = lambda **_: lambda fn: fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rewardkit", stub)
    spec = importlib.util.spec_from_file_location("native_answer", tests_dir / "core" / "answer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_answer(workspace: Path, text: str) -> None:
    (workspace / "output").mkdir(parents=True, exist_ok=True)
    (workspace / "output" / "answer.json").write_text(text, encoding="utf-8")


def test_the_criterion_scores_the_gold_answer_1_and_a_wrong_one_0(
    built: tuple[Path, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, manifest = built
    folder = out / manifest["tasks"][0]["task_id"]
    module = load_criterion(folder / "tests", monkeypatch)
    gold = json.loads((folder / "tests" / "gold.json").read_text())["answer"]["choice"]
    wrong = next(label for label in "ABCD" if label != gold)
    workspace = tmp_path / "app"
    env = {**os.environ, "OUTPUT_DIR": str(workspace / "output")}
    subprocess.run(["bash", str(folder / "solution" / "solve.sh")], check=True, env=env)
    assert module.core_answer(workspace)["score"] == 1.0
    cases = {
        json.dumps({"answer": {"choice": wrong}, "rationale": "r"}): 0.0,
        f'Here:\n```json\n{{"answer": {{"choice": "{gold}"}}, "rationale": "r"}}\n```\n': 1.0,
        f'text {{"answer": {{"choice": "{wrong}"}}}} then {{"answer": {{"choice": " {gold} "}}}}': 1.0,
        "not json": 0.0,
        '{"answer": "B"}': 0.0,
    }
    for text, score in cases.items():
        write_answer(workspace, text)
        result = module.core_answer(workspace)
        assert result["score"] == score, text
        assert result["reasoning"]
    (workspace / "output" / "answer.json").unlink()
    assert module.core_answer(workspace)["score"] == 0.0


@pytest.mark.skipif(shutil.which("rewardkit") is None, reason="rewardkit is not installed")
def test_rewardkit_grades_the_folder(built: tuple[Path, dict], tmp_path: Path) -> None:
    out, manifest = built
    folder = out / manifest["tasks"][0]["task_id"]
    gold = json.loads((folder / "tests" / "gold.json").read_text())["answer"]["choice"]
    for answer, expected in ((gold, 1.0), ("Z", 0.0)):
        workspace = tmp_path / answer / "app"
        write_answer(workspace, json.dumps({"answer": {"choice": answer}, "rationale": "r"}))
        verifier = tmp_path / answer / "verifier"
        env = {
            **os.environ,
            "TESTS_DIR": str(folder / "tests"),
            "VERIFIER_DIR": str(verifier),
            "OUTPUT_DIR": str(workspace / "output"),
        }
        subprocess.run(["bash", str(folder / "tests" / "test.sh")], check=True, env=env, capture_output=True)
        reward = json.loads((verifier / "reward.json").read_text())
        assert reward["reward"] == expected and reward["core"] == expected
