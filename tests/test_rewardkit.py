"""Tests for the Harbor-native path (docs/harbor_native.md): repackaging a dataset for rewardkit, the job
config writer, and the agent's trajectory. None of them calls a model; the ones that run the `rewardkit`
command are skipped when it is not installed (`uv tool install harbor-rewardkit`)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from p2c_task_re.grading import grade as g
from p2c_task_re.llm import Completion, RoleSpec
from p2c_task_re.stages import package, rewardkit

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples" / "tasks"
F2, F4, F5 = "2026.02.17.706358-f2-fwd-01", "2026.04.25.720790-f4-bwd-01", "2026.04.25.720790-f5-01"
needs_rewardkit = pytest.mark.skipif(shutil.which("rewardkit") is None, reason="rewardkit is not installed")
KEYS = {"reward", "core", "rationale", "valid_answer", "passed"}


def files_under(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("rk") / "examples_rk"
    rewardkit.repackage(EXAMPLES, target)
    return target


# ---------------------------------------------------------------------------------- repackaging


def test_repackaging_writes_a_new_dataset_and_leaves_the_source_alone(tmp_path: Path) -> None:
    before = files_under(EXAMPLES)
    (tmp_path / "out").mkdir()  # an empty target is accepted
    written = rewardkit.repackage(EXAMPLES, tmp_path / "out", samples=1)
    assert [task.name for task in written] == [F2, F4, F5]
    assert files_under(EXAMPLES) == before
    record = json.loads((tmp_path / "out" / "rewardkit.json").read_text())
    assert record["verifier"] == "rewardkit" and record["tasks"] == [F2, F4, F5]
    assert record["settings"] == rewardkit.SETTINGS | {"samples": 1} and record["layout"] == rewardkit.LAYOUT
    assert (tmp_path / "out" / "README.md").read_bytes() == (EXAMPLES / "README.md").read_bytes()
    with pytest.raises(package.PackageError, match="not rewritten in place"):
        rewardkit.repackage(EXAMPLES, tmp_path / "out")


def test_a_failed_repackaging_leaves_nothing_behind(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(EXAMPLES, source)
    shutil.rmtree(source / F5 / "environment")
    with pytest.raises(package.PackageError, match="has no environment"):
        rewardkit.repackage(source, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.building").exists()
    (source / F5 / "environment").mkdir()
    (source / F5 / "environment" / "link").symlink_to(source / F2 / "instruction.md")
    with pytest.raises(package.PackageError, match="symbolic links"):
        rewardkit.repackage(source, tmp_path / "out")


def test_a_judge_question_that_is_not_the_solvers_question_is_refused(tmp_path: Path) -> None:
    # a definitions-only cut of instruction.md that kept the shipped question.md would let the judge read
    # premises the solver never saw
    source = tmp_path / "source"
    shutil.copytree(EXAMPLES, source)
    instruction = source / F2 / "instruction.md"
    instruction.write_text(instruction.read_text().replace("# Background", "# Background\n\nCut.", 1))
    with pytest.raises(package.PackageError, match="question.md must be instruction.md"):
        rewardkit.repackage(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    (source / F2 / "tests" / "question.md").write_text(package.strip_canary(instruction.read_text()))
    assert [task.name for task in rewardkit.repackage(source, tmp_path / "out")] == [F2, F4, F5]


def test_a_copy_that_fails_midway_leaves_nothing_behind(tmp_path: Path, monkeypatch) -> None:
    copied = []
    real_copy = shutil.copyfile

    def failing_copy(src, dst, **kwargs):
        copied.append(dst)
        if len(copied) == 5:
            raise OSError("disk full")
        return real_copy(src, dst, **kwargs)

    monkeypatch.setattr(rewardkit.shutil, "copyfile", failing_copy)
    with pytest.raises(OSError, match="disk full"):
        rewardkit.repackage(EXAMPLES, tmp_path / "out")
    assert len(copied) == 5 and not (tmp_path / "out").exists() and not (tmp_path / "out.building").exists()


def test_repackaging_refuses_a_target_it_could_damage(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(EXAMPLES, source)
    with pytest.raises(package.PackageError, match="outside the source dataset"):
        rewardkit.repackage(source, source / "rk")
    assert sorted(p.name for p in source.iterdir()) == sorted(p.name for p in EXAMPLES.iterdir())
    (tmp_path / "out.building").mkdir()  # another build, or the remains of one: not ours to delete
    (tmp_path / "out.building" / "keep.txt").write_text("someone else's")
    with pytest.raises(package.PackageError, match="another build"):
        rewardkit.repackage(source, tmp_path / "out")
    assert (tmp_path / "out.building" / "keep.txt").exists() and not (tmp_path / "out").exists()


def test_a_task_keeps_its_authored_files_and_gains_the_rewardkit_files(dataset: Path) -> None:
    for task_id in (F2, F4, F5):
        source, target = files_under(EXAMPLES / task_id), files_under(dataset / task_id)
        authored = ("instruction.md", "tests/gold.json", "tests/rubric.json", "tests/question.md")
        for name in (*authored, "solution/solve.sh", "environment/README.md"):
            assert target[name] == source[name]
        assert target["tests/grade.py"] == Path(g.__file__).read_bytes()  # the current grader scores the core
        assert "tests/judge_prompt.md" not in target  # the old grader's prompt is not rewardkit's
        judged = {"tests/core/rubric.toml", "tests/core/judge_prompt.md"}
        assert set(target) - set(source) == (judged if task_id == F5 else {"tests/core/answer.py"}) | {
            "tests/reward.toml",
            "tests/finalize.py",
            "tests/valid_answer.py",
            "tests/rationale/rubric.toml",
            "tests/rationale/judge_prompt.md",
        }
        for script in ("tests/test.sh", "solution/solve.sh"):
            assert os.access(dataset / task_id / script, os.X_OK)


def test_the_reward_is_the_rubrics_weighted_sum_and_the_format_check_weighs_nothing(dataset: Path) -> None:
    for task_id, w_core in ((F2, 0.6), (F5, 0.4)):
        reward = tomllib.loads((dataset / task_id / "tests" / "reward.toml").read_text())
        assert reward["reward"] == [
            {
                "name": "reward",
                "aggregation": "weighted-mean",
                "weights": {"core": w_core, "rationale": round(1 - w_core, 6), "valid_answer": 0.0},
            }
        ]
        assert reward["scoring"] == {"valid_answer": {"aggregation": "all-pass"}}


def test_the_rationale_judge_file_carries_every_scored_criterion_at_its_points(dataset: Path) -> None:
    for task_id in (F2, F4, F5):
        rubric = json.loads((dataset / task_id / "tests" / "rubric.json").read_text())
        judge = tomllib.loads((dataset / task_id / "tests" / "rationale" / "rubric.toml").read_text())
        assert judge["judge"] == {
            "judge": "anthropic/claude-sonnet-5-5",
            "files": ["output/answer.json"],
            "mode": "individual",
            "samples": 3,
            "reasoning_effort": "medium",
            "timeout": 600,
            "prompt_template": "judge_prompt.md",
        }
        scored = [c for c in rubric["criteria"] if not c["core"]]
        assert [(c["id"], c["name"], c["weight"]) for c in judge["criterion"]] == [
            (c["id"], c["id"], float(c["points"])) for c in scored
        ]
        assert all(c["type"] == "binary" for c in judge["criterion"])
        assert [c["description"] for c in judge["criterion"]] == [" ".join(c["text"].split()) for c in scored]


def test_a_judged_core_is_a_judge_file_of_the_core_criteria_at_equal_weight(dataset: Path) -> None:
    rubric = json.loads((dataset / F5 / "tests" / "rubric.json").read_text())
    core = tomllib.loads((dataset / F5 / "tests" / "core" / "rubric.toml").read_text())
    assert [(c["id"], c["weight"]) for c in core["criterion"]] == [
        (c["id"], 1.0) for c in rubric["criteria"] if c["core"]
    ]
    assert not (dataset / F5 / "tests" / "core" / "answer.py").exists()


def test_the_judge_prompt_holds_the_question_and_rewardkits_one_placeholder(dataset: Path) -> None:
    for task_id in (F2, F5):
        prompt = (dataset / task_id / "tests" / "rationale" / "judge_prompt.md").read_text()
        question = (dataset / task_id / "tests" / "question.md").read_text().strip()
        assert question in prompt and prompt.count("{criteria}") == 1 and "$question" not in prompt


def test_the_task_toml_keeps_the_task_and_declares_the_judge_settings(dataset: Path) -> None:
    source = tomllib.loads((EXAMPLES / F4 / "task.toml").read_text())
    target = tomllib.loads((dataset / F4 / "task.toml").read_text())
    assert target["task"] == source["task"] and target["metadata"] == source["metadata"]
    assert target["artifacts"] == ["/app/output"] and target["verifier"]["environment_mode"] == "separate"
    assert target["verifier"]["env"] == {
        "ANTHROPIC_API_KEY": "${ANTHROPIC_API_KEY}",
        "OPENAI_API_KEY": "${OPENAI_API_KEY}",
        "REWARDKIT_JUDGE": "${REWARDKIT_JUDGE:-anthropic/claude-sonnet-5-5}",
        "REWARDKIT_REASONING_EFFORT": "${REWARDKIT_REASONING_EFFORT:-medium}",
        "REWARDKIT_MAX_CONCURRENT_LLM": "${REWARDKIT_MAX_CONCURRENT_LLM:-3}",
    }


def test_settings_reach_the_judge_files_and_bad_ones_are_refused() -> None:
    settings = {"judge": "openai/gpt-6.1-sol", "samples": 1, "mode": "batched", "effort": "low"}
    files = rewardkit.render(EXAMPLES / F2, **settings)
    judge = tomllib.loads(files["tests/rationale/rubric.toml"].decode())["judge"]
    assert (judge["judge"], judge["samples"], judge["mode"], judge["reasoning_effort"]) == (
        "openai/gpt-6.1-sol",
        1,
        "batched",
        "low",
    )
    assert 'REWARDKIT_JUDGE = "${REWARDKIT_JUDGE:-openai/gpt-6.1-sol}"' in files["task.toml"].decode()
    for bad in (
        {"samples": 2},
        {"mode": "each"},
        {"effort": "extreme"},
        {"timeout": 0},
        {"judge": 'a"b/c'},
        {"judge": "claude-code"},  # a bare word would make rewardkit start an agent as the judge
        {"samples": True},
        {"sample": 3},
    ):
        with pytest.raises(package.PackageError):
            rewardkit.render(EXAMPLES / F2, **bad)


def test_metadata_keys_and_values_survive_whatever_they_hold(tmp_path: Path) -> None:
    task = tmp_path / F2
    shutil.copytree(EXAMPLES / F2, task)
    toml = (task / "task.toml").read_text()
    assert "[metadata]\n" in toml
    extra = '[metadata]\n"dotted.key" = "v"\ntags = ["a", "b"]\n'
    (task / "task.toml").write_text(toml.replace("[metadata]\n", extra))
    written = tomllib.loads(rewardkit.render(task)["task.toml"].decode())
    assert written["metadata"]["dotted.key"] == "v" and written["metadata"]["tags"] == ["a", "b"]


def test_text_toml_cannot_hold_raw_is_escaped_and_other_values_are_refused() -> None:
    for text in ('quote " backslash \\ newline \n tab \t', "del \x7f nel \x85 emoji \U0001f9ec"):
        assert tomllib.loads(f"v = {rewardkit._toml(text)}")["v"] == text
    assert tomllib.loads(f"v = {rewardkit._toml(['a', 2, True])}")["v"] == ["a", 2, True]
    with pytest.raises(package.PackageError):
        rewardkit._toml({"a": 1})
    criteria = [{"id": "c1", "points": 3, "text": "has a\x7fcontrol  character\nand a newline"}]
    judge = tomllib.loads(rewardkit.judge_toml(criteria, weighted=True, **rewardkit.SETTINGS))
    assert judge["criterion"][0]["description"] == "has a\x7fcontrol character and a newline"
    with pytest.raises(package.PackageError, match="cannot name"):
        rewardkit.judge_toml([{"id": "c 1", "points": 1, "text": "t"}], weighted=True, **rewardkit.SETTINGS)


def test_harbor_loads_each_repackaged_task(dataset: Path) -> None:
    pytest.importorskip("harbor")
    from harbor.models.task.task import Task

    for task_id in (F2, F4, F5):
        assert Task.is_valid_dir(dataset / task_id)
        assert Task(dataset / task_id).config.verifier.env["REWARDKIT_JUDGE"].startswith("${REWARDKIT_JUDGE")


# ------------------------------------------------------------------- the criteria, run by rewardkit


def rewardkit_python() -> Path:
    """The interpreter of the installed rewardkit tool (its console script's shebang)."""
    shebang = Path(shutil.which("rewardkit")).read_text().splitlines()[0]
    return Path(shebang.removeprefix("#!").strip())


@needs_rewardkit
def test_rewardkit_accepts_every_repackaged_tests_folder(dataset: Path, tmp_path: Path) -> None:
    """rewardkit's own loader reads the folder (it forbids unknown keys) and finds the three components,
    with grade.py and finalize.py imported and ignored. Nothing is run, so no judge is called."""
    probe = (
        "import json, sys, warnings\n"
        "from pathlib import Path\n"
        "from rewardkit.runner import _discover_layout\n"
        "warnings.simplefilter('error')\n"
        "layout = _discover_layout(Path(sys.argv[1]), workspace=Path(sys.argv[2]))\n"
        "print(json.dumps(sorted(layout.dimensions)))\n"
    )
    for task_id in (F2, F4, F5):
        done = subprocess.run(
            [str(rewardkit_python()), "-c", probe, str(dataset / task_id / "tests"), str(tmp_path)],
            capture_output=True,
            text=True,
            env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert json.loads(done.stdout) == ["core", "rationale", "valid_answer"]


def run_rewardkit(tests: Path, workspace: Path, out: Path) -> dict:
    done = subprocess.run(
        ["rewardkit", str(tests), "--workspace", str(workspace), "--output", str(out / "reward.json")],
        capture_output=True,
        text=True,
        env=os.environ | {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads((out / "reward.json").read_text())


def workspace_with(tmp_path: Path, name: str, answer: str | None) -> Path:
    workspace = tmp_path / name
    (workspace / "output").mkdir(parents=True, exist_ok=True)
    if answer is not None:
        (workspace / "output" / "answer.json").write_text(answer, encoding="utf-8")
    return workspace


@needs_rewardkit
def test_the_core_criterion_scores_what_the_grader_scores(dataset: Path, tmp_path: Path) -> None:
    """Only the programmatic core is run here (the core folder on its own), so no judge is called. F2 has
    several arms, so a half-right answer checks that the criterion passes the grader's fraction through."""
    for task_id in (F2, F4):
        core = dataset / task_id / "tests" / "core"
        rubric = json.loads((dataset / task_id / "tests" / "rubric.json").read_text())
        gold = json.loads((dataset / task_id / "tests" / "gold.json").read_text())
        right = {"answer": gold["answer"], "rationale": "because"}
        answers = {"right": json.dumps(right), "stray-brace": json.dumps(right) + "\n}", "missing": None}
        if task_id == F2:
            arms = dict(gold["answer"]["arms"])
            first = next(a for a in arms if a not in rubric["core"].get("critical", []))
            arms[first] = next(v for v in rubric["core"]["values"] if v != arms[first])
            answers["one-arm-wrong"] = json.dumps({"answer": {"arms": arms}, "rationale": "because"})
        for name, answer in answers.items():
            parsed = g.parse_answer(answer)
            expected = g.score_core(rubric, gold["answer"], parsed.answer, {}).score if parsed else 0.0
            out = tmp_path / f"out-{task_id}-{name}"
            reward = run_rewardkit(core, workspace_with(tmp_path, f"{task_id}-{name}", answer), out)
            assert reward == {"reward": pytest.approx(expected, abs=1e-4)}, (task_id, name)
            if name == "one-arm-wrong":
                assert 0 < expected < 1
        details = json.loads((tmp_path / f"out-{task_id}-right" / "reward-details.json").read_text())
        (criterion,) = details["reward"]["criteria"]
        assert criterion["name"] == "core_answer" and "right" in criterion["reasoning"]


@needs_rewardkit
def test_the_format_check_reports_an_answer_over_the_word_cap(dataset: Path, tmp_path: Path) -> None:
    tests = tmp_path / "tests"  # the format file alone, beside the files it reads
    tests.mkdir()
    for name in ("valid_answer.py", "grade.py", "rubric.json"):
        shutil.copyfile(dataset / F4 / "tests" / name, tests / name)
    (tests / "reward.toml").write_text('[scoring.valid_answer]\naggregation = "all-pass"\n')
    gold = json.loads((dataset / F4 / "tests" / "gold.json").read_text())
    cap = json.loads((tests / "rubric.json").read_text())["rationale_word_cap"]
    (field,) = gold["answer"]  # F4 answers hold one field; a long string in it is the answer's own text
    for name, value, rationale, expected in (
        ("inside", gold["answer"][field], "word " * cap, 1.0),
        ("over", gold["answer"][field], "word " * (cap + 1), 0.0),
        ("answer-over", "word " * (cap + 1), "short", 0.0),
    ):
        answer = json.dumps({"answer": {field: value}, "rationale": rationale})
        reward = run_rewardkit(tests, workspace_with(tmp_path, name, answer), tmp_path / f"out-{name}")
        assert reward == {"reward": expected}, name


def load_finalize(tests_dir: Path):
    spec = importlib.util.spec_from_file_location("finalize_under_test", tests_dir / "finalize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gold_answer(dataset: Path, task_id: str, **extra: object) -> str:
    gold = json.loads((dataset / task_id / "tests" / "gold.json").read_text())
    return json.dumps({"answer": gold["answer"] | extra, "rationale": gold["rationale"]})


@pytest.mark.parametrize(
    ("task_id", "answer", "reason"),
    [
        (F4, None, "no answer file"),
        (F4, "   \n", "empty"),
        (F5, "I cannot help with that.", "not one JSON object"),
        (F5, '{"answer": {"mechanism_primary": "x"}, "rationale": "r"}\n}', "not one JSON object"),
        (F5, '{"answer": {"mechanism_primary": "  "}, "rationale": "r"}', "no primary mechanism"),
    ],
)
def test_the_gate_scores_an_unusable_answer_zero_without_the_judge(
    dataset: Path, tmp_path: Path, task_id: str, answer: str | None, reason: str
) -> None:
    tests = dataset / task_id / "tests"
    answer_path = workspace_with(tmp_path, "ws", answer) / "output" / "answer.json"
    finalize = load_finalize(tests)
    assert finalize.gate(tests, tmp_path / "verifier", answer_path) == finalize.GRADED_HERE == 10
    reward = json.loads((tmp_path / "verifier" / "reward.json").read_text())
    assert reward == dict.fromkeys(KEYS, 0.0)
    details = json.loads((tmp_path / "verifier" / "reward-details.json").read_text())
    assert set(details) == {"valid_answer", "core", "rationale"}
    for detail in details.values():  # the shape Harbor's viewer renders as a tree
        assert detail["kind"] == "programmatic" and detail["score"] == 0.0
        (criterion,) = detail["criteria"]
        assert {"name", "value", "weight"} <= set(criterion) and reason in criterion["reasoning"]


def test_the_gate_lets_a_usable_answer_through_to_rewardkit(dataset: Path, tmp_path: Path) -> None:
    for task_id in (F2, F5):
        tests = dataset / task_id / "tests"
        workspace = workspace_with(tmp_path, task_id, gold_answer(dataset, task_id))
        answer_path = workspace / "output" / "answer.json"
        assert load_finalize(tests).gate(tests, tmp_path / "verifier", answer_path) == 0
        assert not (tmp_path / "verifier").exists()


def finish(dataset: Path, tmp_path: Path, task_id: str, reward: dict, details: dict, answer: str) -> int:
    tests = dataset / task_id / "tests"
    answer_path = workspace_with(tmp_path, "ws", answer) / "output" / "answer.json"
    (tmp_path / "reward.json").write_text(json.dumps(reward))
    (tmp_path / "reward-details.json").write_text(json.dumps(details))
    return load_finalize(tests).finish(tests, tmp_path, answer_path)


CLEAN = {"core": {"kind": "programmatic", "score": 1.0, "criteria": [{"name": "core_answer", "value": 1.0}]}}


@pytest.mark.parametrize(
    ("reward", "passed"),
    [
        ({"reward": 0.92, "core": 1.0, "rationale": 0.8}, 1.0),
        ({"reward": 0.70, "core": 0.9, "rationale": 0.5}, 1.0),  # every threshold met exactly
        ({"reward": 0.68, "core": 1.0, "rationale": 0.6}, 0.0),  # only tau fails
        ({"reward": 0.88, "core": 0.8, "rationale": 1.0}, 0.0),  # only the core floor fails
        ({"reward": 0.76, "core": 1.0, "rationale": 0.4}, 0.0),  # only the rationale floor fails
    ],
)
def test_finish_adds_the_pass_flag(dataset: Path, tmp_path: Path, reward: dict, passed: float) -> None:
    reward = reward | {"valid_answer": 1.0}
    assert finish(dataset, tmp_path, F4, reward, CLEAN, gold_answer(dataset, F4)) == 0
    assert json.loads((tmp_path / "reward.json").read_text()) == reward | {"passed": passed}


@pytest.mark.parametrize(
    "criterion",
    [
        {"name": "c2", "value": 0.0, "weight": 4.0, "error": "judge timed out after 600s"},
        {"name": "c2", "value": 1.0, "weight": 4.0, "samples": ["yes", None, None], "agreement": 1.0},
        {"name": "c2", "value": 0.0, "weight": 4.0, "samples": ["yes", "no", None], "agreement": 0.5},
    ],
)
def test_finish_drops_a_reward_that_rests_on_a_failed_judge_vote(
    dataset: Path, tmp_path: Path, criterion: dict
) -> None:
    whole = {"name": "c1", "value": 1.0, "weight": 1.0, "samples": ["yes", "yes", "no"], "agreement": 0.67}
    judged = {"kind": "llm", "score": 0.5, "criteria": [whole, criterion]}
    reward = {"reward": 0.8, "core": 1.0, "rationale": 0.5, "valid_answer": 1.0}
    nested = {"kind": "group", "components": [{"name": "rubric", "detail": judged}]}
    for rationale in (judged, nested):  # a one-file component is written flat, several as a group
        details = CLEAN | {"rationale": rationale}
        assert finish(dataset, tmp_path, F4, reward, details, gold_answer(dataset, F4)) == 3
        assert not (tmp_path / "reward.json").exists()
    clean = CLEAN | {"rationale": {"kind": "llm", "score": 1.0, "criteria": [whole]}}
    assert finish(dataset, tmp_path, F4, reward | {"stray": 1.0}, clean, gold_answer(dataset, F4)) == 0
    assert set(json.loads((tmp_path / "reward.json").read_text())) == KEYS  # and only the five keys


def test_finish_zeroes_a_judged_core_when_the_answer_has_fields_its_family_does_not_define(
    dataset: Path, tmp_path: Path
) -> None:
    reward = {"reward": 1.0, "core": 1.0, "rationale": 1.0, "valid_answer": 1.0}
    assert finish(dataset, tmp_path, F5, reward, CLEAN, gold_answer(dataset, F5, notes="extra")) == 0
    shown = json.loads((tmp_path / "reward-details.json").read_text())["core"]
    assert shown["score"] == 0.0 and "notes" in shown["warnings"][0]  # the viewer's tree says why
    w_core = json.loads((dataset / F5 / "tests" / "rubric.json").read_text())["w_core"]
    assert json.loads((tmp_path / "reward.json").read_text()) == {
        "reward": round(1 - w_core, 4),
        "core": 0.0,
        "rationale": 1.0,
        "valid_answer": 1.0,
        "passed": 0.0,
    }
    assert finish(dataset, tmp_path, F5, reward, CLEAN, gold_answer(dataset, F5)) == 0
    assert json.loads((tmp_path / "reward.json").read_text()) == reward | {"passed": 1.0}


def run_test_sh(
    dataset: Path, tmp_path: Path, task_id: str, answer: str | None, path: str
) -> tuple[int, Path]:
    workspace = workspace_with(tmp_path, "app", answer)
    env = os.environ | {
        "TESTS_DIR": str(dataset / task_id / "tests"),
        "OUTPUT_DIR": str(workspace / "output"),
        "VERIFIER_DIR": str(tmp_path / "verifier"),
        "PATH": path,
    }
    script = dataset / task_id / "tests" / "test.sh"
    done = subprocess.run(["bash", str(script)], env=env, capture_output=True)
    return done.returncode, tmp_path / "verifier"


def test_test_sh_grades_an_unusable_answer_without_reaching_rewardkit(dataset: Path, tmp_path: Path) -> None:
    """PATH holds only python3 and the shell tools, so reaching rewardkit (or uvx) would fail the script."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("python3", "bash", "dirname", "basename", "mkdir", "rm"):
        (tools / name).symlink_to(shutil.which(name))
    code, verifier = run_test_sh(dataset, tmp_path, F5, "not json", str(tools))
    assert code == 0
    assert json.loads((verifier / "reward.json").read_text()) == dict.fromkeys(KEYS, 0.0)
    assert not list((dataset / F5 / "tests").rglob("__pycache__"))
    usable, verifier = run_test_sh(dataset, tmp_path / "second", F5, gold_answer(dataset, F5), str(tools))
    assert usable != 0 and not (verifier / "reward.json").exists()  # no rewardkit here, so no reward


STUB = """#!/usr/bin/env bash
# A stand-in for rewardkit: writes what the test asks for beside --output, then exits as asked.
while [ $# -gt 0 ]; do if [ "$1" = --output ]; then out="$2"; fi; shift; done
printf '%s' "$STUB_REWARD" > "$out"
if [ -n "${STUB_DETAILS:-}" ]; then printf '%s' "$STUB_DETAILS" > "$(dirname "$out")/reward-details.json"; fi
exit "${STUB_EXIT:-0}"
"""


@pytest.mark.parametrize(
    ("sample", "stub_exit", "recorded"),
    [("yes", 0, True), (None, 0, False), ("yes", 1, False)],
    ids=["graded", "a-vote-failed", "rewardkit-died-after-writing"],
)
def test_test_sh_records_a_reward_only_when_rewardkit_and_finish_both_succeed(
    dataset: Path, tmp_path: Path, monkeypatch, sample: str | None, stub_exit: int, recorded: bool
) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("python3", "bash", "dirname", "basename", "mkdir", "rm", "env"):
        (tools / name).symlink_to(shutil.which(name))
    (tools / "rewardkit").write_text(STUB)
    (tools / "rewardkit").chmod(0o755)
    criterion = {"name": "c1", "value": 1.0, "weight": 1.0, "samples": ["yes", "yes", sample]}
    details = CLEAN | {"rationale": {"kind": "llm", "score": 1.0, "criteria": [criterion]}}
    reward = {"reward": 1.0, "core": 1.0, "rationale": 1.0, "valid_answer": 1.0}
    monkeypatch.setenv("STUB_REWARD", json.dumps(reward))
    monkeypatch.setenv("STUB_DETAILS", json.dumps(details))
    monkeypatch.setenv("STUB_EXIT", str(stub_exit))
    code, verifier = run_test_sh(dataset, tmp_path, F4, gold_answer(dataset, F4), str(tools))
    assert (code == 0) is recorded
    if recorded:
        assert json.loads((verifier / "reward.json").read_text()) == reward | {"passed": 1.0}
    else:
        assert not (verifier / "reward.json").exists()


# ------------------------------------------------------------------------------------ job config


def test_a_job_config_lists_one_agent_per_model_under_harbors_names(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    import yaml
    from harbor.models.job.config import JobConfig

    from p2c_task_re import harbor_job

    rosters = [REPO / "configs" / "models" / name for name in ("bench.yaml", "bench_oai.yaml")]
    specs = [spec for path in rosters for spec in harbor_job.roster(path)]
    assert len(specs) > len(harbor_job.unique(specs))  # bench_oai repeats three models of bench
    data = tmp_path / "m1_bench_defs_rk2"
    data.mkdir()
    (tmp_path / "some__set").mkdir()
    config = harbor_job.job_config(data, specs, job_name="bench", controls=["oracle"])
    models = [agent["model_name"] for agent in config["agents"][:-1]]
    assert len(models) == len(set(models)) == len(harbor_job.unique(specs))
    assert {"anthropic/claude-opus-5", "gemini/gemini-4-neon", "openrouter/qwen/qwen4-max"} <= set(models)
    assert config["agents"][-1] == {"name": "oracle"}
    for agent in config["agents"][:-1]:
        assert (agent["name"], agent["import_path"]) == ("p2c-single-shot", harbor_job.AGENT)
        assert agent["kwargs"] == {"reasoning_effort": "high"}

    parsed = JobConfig.model_validate(yaml.safe_load(yaml.safe_dump(config)))
    assert parsed.n_concurrent_trials == 8 and parsed.environment.import_path == harbor_job.ENVIRONMENT
    retried = {name: parsed.retry.is_retryable(name) for name in ("ApiError", "RewardFileNotFoundError")}
    assert retried == {"ApiError": True, "RewardFileNotFoundError": True}
    assert not parsed.retry.is_retryable("VerifierTimeoutError")
    assert parsed.override_error_policy["ApiError"].should_grade is False

    low = harbor_job.job_config(data, specs[:1], job_name="bench-low", effort="low")
    assert low["agents"][0]["kwargs"] == {"reasoning_effort": "low"}
    at_low = specs[0].model_copy(update={"effort": "low"})  # a roster may set the effort; the job carries it
    (agent,) = harbor_job.job_config(data, [at_low], job_name="a")["agents"]
    assert agent["kwargs"] == {"reasoning_effort": "low"}
    for bad in ({"job_name": "a__b"}, {"job_name": "a", "controls": ["terminus"]}):
        with pytest.raises(ValueError):
            harbor_job.job_config(data, specs[:1], **bad)
    with pytest.raises(ValueError, match="__"):
        harbor_job.job_config(tmp_path / "some__set", specs[:1], job_name="a")
    with pytest.raises(ValueError, match="does not exist"):
        harbor_job.job_config(tmp_path / "missing", specs[:1], job_name="a")
    leaky = tmp_path / "leaky"  # the judge's question is not the solver's: refused before a job is written
    rewardkit.repackage(EXAMPLES, leaky)
    assert harbor_job.judge_question_mismatches(leaky) == []
    for name in ("instruction.md", "tests/question.md"):
        cut = leaky / F2 / name
        cut.write_text(cut.read_text().replace("# Background", "# Background\n\nCut.", 1))
    assert harbor_job.judge_question_mismatches(leaky) == [F2]  # question.md agrees, the baked prompt does not
    with pytest.raises(ValueError, match="question other than the solver's"):
        harbor_job.job_config(leaky, specs[:1], job_name="a")
    off_roster = specs[0].model_copy(update={"max_tokens": 1000})
    with pytest.raises(ValueError, match="differs from what the agent will run"):
        harbor_job.job_config(data, [off_roster], job_name="a")
    with pytest.raises(ValueError, match="listed twice"):
        harbor_job.unique([specs[0], off_roster])

    out = tmp_path / "job.yaml"
    head = [str(out), "--dataset", str(data), "--job-name", "one"]
    assert harbor_job.main([*head, "--roster", str(rosters[0]), "--models", "gpt-6-luna"]) == 0
    written = JobConfig.model_validate(yaml.safe_load(out.read_text()))
    assert [agent.model_name for agent in written.agents] == ["openai/gpt-6-luna"]
    assert harbor_job.main([*head, "--roster", str(rosters[0]), "--models", "no-such-model"]) == 1
    empty = tmp_path / "empty.yaml"
    empty.write_text("roles: {bench: null}\n")
    for broken in (empty, tmp_path / "no-such-roster.yaml"):
        assert harbor_job.main([*head, "--roster", str(broken)]) == 1  # an error line, not a traceback


# ------------------------------------------------------------------------------------ the agent


def test_the_agent_resolves_every_roster_model_from_harbors_name() -> None:
    pytest.importorskip("harbor")
    from p2c_task_re.harbor_agent import harbor_name, roster_specs, solver_spec

    specs = roster_specs()
    assert {"claude-sonnet-5-5", "gemini-4-neon", "qwen/qwen4-max", "gpt-6.2-sol"} <= set(specs)
    for spec in specs.values():
        assert solver_spec(harbor_name(spec)) == spec
        assert solver_spec(spec.model) == spec  # the roster id as written, slashes included
    google = solver_spec("gemini/gemini-4-neon")
    assert (google.provider, google.model, google.price_per_mtok.input) == ("google", "gemini-4-neon", 3.0)
    assert solver_spec("openrouter/qwen/qwen4-max", "low").effort == "low"
    unlisted = solver_spec("openai/gpt-9")
    assert (unlisted.provider, unlisted.model, unlisted.price_per_mtok.input) == ("openai", "gpt-9", None)
    for bad in ("mistral/large", "bedrock/claude-opus-5", "openai/claude-opus-5", "gemini-9"):
        with pytest.raises(ValueError):
            solver_spec(bad)


def test_roster_files_without_a_bench_list_are_skipped_and_ambiguous_ids_refused(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    from p2c_task_re import harbor_agent

    models = tmp_path / "models"
    shutil.copytree(REPO / "configs" / "models", models)
    (models / "bench_notes.yaml").write_text("defaults: [default]\n")  # a bench file with no roles at all
    specs = harbor_agent.roster_specs(models / "default.yaml")
    assert "gemini-4-neon" in specs
    clash = "roles:\n  bench:\n    - {provider: openrouter, model: anthropic/claude-opus-5}\n"
    (models / "bench_zz.yaml").write_text(clash)
    harbor_agent_rosters = harbor_agent.roster_specs(models / "default.yaml")
    assert {"claude-opus-5", "anthropic/claude-opus-5"} <= set(harbor_agent_rosters)


def test_a_name_that_is_both_a_roster_id_and_a_provider_name_for_another_is_refused(monkeypatch) -> None:
    pytest.importorskip("harbor")
    from p2c_task_re import harbor_agent

    real = harbor_agent.roster_specs()
    clash = RoleSpec(provider="openrouter", model="anthropic/claude-opus-5")
    monkeypatch.setattr(harbor_agent, "roster_specs", lambda: real | {clash.model: clash})
    with pytest.raises(ValueError, match="both a roster id"):
        harbor_agent.solver_spec("anthropic/claude-opus-5")
    assert harbor_agent.solver_spec("claude-opus-5").provider == "anthropic"


def completion(**changes: object) -> Completion:
    fields = {
        "text": '{"answer": {}, "rationale": "r"}',
        "parsed": None,
        "refusal": False,
        "refusal_category": None,
        "model": "claude-sonnet-5-5",
        "served_by": None,
        "fallback_used": False,
        "stop_reason": "end_turn",
        "input_tokens": 1200,
        "output_tokens": 350,
        "cost_usd": 0.0059,
        "latency_s": 7.0,
    }
    return Completion(**(fields | changes))


def test_the_trajectory_is_valid_atif_with_the_exchange_and_its_cost() -> None:
    pytest.importorskip("harbor")
    from harbor.models.trajectories import Trajectory

    from p2c_task_re.harbor_agent import trajectory_of

    spec = RoleSpec(provider="anthropic", model="claude-sonnet-5-5", effort="medium")
    for answer in (completion(), completion(text="", cost_usd=None, refusal=True, stop_reason="refusal")):
        trajectory = trajectory_of(
            "the question",
            answer,
            spec,
            asked=datetime.now(UTC),
            agent="p2c-single-shot",
            version="0.1.0",
            model_name="anthropic/claude-sonnet-5-5",
        )
        again = Trajectory.model_validate_json(trajectory.model_dump_json(exclude_none=True))
        user, reply = again.steps
        assert (user.source, user.message) == ("user", "the question")
        assert (reply.source, reply.message, reply.reasoning_effort) == ("agent", answer.text, "medium")
        metrics = reply.metrics
        assert (metrics.prompt_tokens, metrics.completion_tokens) == (1200, 350)
        assert metrics.cost_usd == answer.cost_usd
        assert reply.extra["stop_reason"] == answer.stop_reason and reply.extra["refusal"] is answer.refusal
        assert again.agent.model_name == "anthropic/claude-sonnet-5-5"
        assert again.final_metrics.total_cost_usd == answer.cost_usd and again.final_metrics.total_steps == 2


def test_the_agent_records_no_cached_tokens_so_harbor_can_total_them() -> None:
    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext

    from p2c_task_re.harbor_agent import record_completion

    context = AgentContext()
    record_completion(context, completion())
    assert (context.n_input_tokens, context.n_cache_tokens, context.n_output_tokens) == (1200, 0, 350)
