"""Repackage a dataset so that Harbor's rewardkit grades it (docs/harbor_native.md).

`stages.package` writes task folders graded by the task's own `tests/grade.py`. This module copies such a
dataset into a new folder whose verifier is rewardkit (`uv tool install harbor-rewardkit`), the grading
toolkit Harbor's viewer understands, and leaves the source dataset untouched. Per task it copies
`instruction.md`, `solution/`, `environment/` and `tests/{gold.json, rubric.json, question.md}` as they are,
installs the current grader as `tests/grade.py` (the criteria reuse its answer parsing and core scoring), and
writes:

    task.toml                      templates/rewardkit/task.toml: the same [task] and [metadata], and the
                                   judge settings as [verifier.env] variables rewardkit reads
    tests/test.sh                  finalize.py gate, then `rewardkit`, then finalize.py finish
    tests/reward.toml              reward = w_core * core + (1 - w_core) * rationale (the rubric's w_core)
    tests/core/answer.py           F1-F4, F6: one programmatic criterion, `grade.score_core` against gold.json
    tests/core/rubric.toml         F5, F7: a judge file of the rubric's `core: true` criteria, equal weights
    tests/rationale/rubric.toml    a judge file holding the other criteria, weighted by their points
    tests/{core,rationale}/judge_prompt.md   the judge's instructions with the task's question.md set in;
                                   question.md must be instruction.md without its canary line (as
                                   stages.package requires), so the judge sees what the solver sees
    tests/valid_answer.py          reported, not scored: the answer parses and stays within the word cap
    tests/finalize.py              the code around rewardkit: an unusable answer scores 0 with no judge call;
                                   a reward with a failed judge vote is dropped; `passed` is added

so a trial's reward.json holds `reward`, `core`, `rationale`, `passed` and `valid_answer`, and
reward-details.json holds every criterion with the judge's reasoning. What rewardkit's judge cannot express
is left out, and docs/harbor_native.md lists it: the check that a judge's quoted evidence occurs in the
answer, the mask over text copied from the question, the cut at the word cap, the contradiction veto, and
the second judge that steps in when the first fails.

Only the `local` environment profile is written (no container; `p2c_task_re.harbor_env:LocalEnvironment`).

    uv run python -m p2c_task_re.stages.rewardkit outputs/datasets/m1_bench_defs \\
        outputs/datasets/m1_bench_defs_rewardkit
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from string import Template

from p2c_task_re.grading import grade
from p2c_task_re.stages.package import EXECUTABLE, GRADE_PY, PackageError, find_tasks, strip_canary

TEMPLATES = Path(__file__).resolve().with_name("templates") / "rewardkit"

LAYOUT = 2  # bumped when the files written for a task change; recorded in the dataset's rewardkit.json
JUDGE = "anthropic/claude-sonnet-5-5"  # a LiteLLM model name: the judge of every run so far
SETTINGS = {"judge": JUDGE, "effort": "medium", "samples": 3, "mode": "individual", "timeout": 600}
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MODES = ("individual", "batched")
ANSWER_FILE = "output/answer.json"  # relative to the workspace (/app), where test.sh runs rewardkit
COPIED = ("instruction.md", "solution", "environment")
COPIED_TESTS = ("gold.json", "rubric.json", "question.md")
# rewardkit: a criterion's name is its key in the judge's reply and must look like this.
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
# A LiteLLM model name, <provider>/<model>: it goes into task.toml unquoted, and a bare word such as
# `claude-code` would make rewardkit start an agent as the judge instead of calling a model.
_JUDGE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._:/-]+")


def render(task_dir: Path | str, **settings: object) -> dict[str, bytes]:
    """Every file this module writes for one task, as {path relative to the task folder: content}.

    `settings` override SETTINGS: judge (a LiteLLM model name), effort, samples (votes per criterion),
    mode (one judge call per criterion, or one for all) and timeout (seconds for one judge call).
    """
    if unknown := set(settings) - set(SETTINGS):
        raise PackageError(f"unknown settings {sorted(unknown)}; the settings are {sorted(SETTINGS)}")
    s = SETTINGS | settings
    task_dir = Path(task_dir)
    tests_dir = task_dir / "tests"
    if not isinstance(s["judge"], str) or not _JUDGE.fullmatch(s["judge"]):
        raise PackageError(f"judge {s['judge']!r} is not a model name of the form <provider>/<model>")
    if s["effort"] not in EFFORTS:
        raise PackageError(f"effort {s['effort']!r} is not one of {EFFORTS}")
    if s["mode"] not in MODES:
        raise PackageError(f"mode {s['mode']!r} is not one of {MODES}")
    if type(s["samples"]) is not int or s["samples"] < 1 or s["samples"] % 2 == 0:
        raise PackageError(f"samples must be odd (rewardkit takes the median vote), not {s['samples']}")
    if type(s["timeout"]) is not int or s["timeout"] < 1:
        raise PackageError(f"timeout must be a positive number of seconds, not {s['timeout']}")
    for name in (*COPIED, "task.toml", *(f"tests/{test}" for test in COPIED_TESTS)):
        if not (task_dir / name).exists():
            raise PackageError(f"{task_dir} has no {name}")
    if links := [str(p.relative_to(task_dir)) for p in task_dir.rglob("*") if p.is_symlink()]:
        raise PackageError(f"{task_dir} holds symbolic links, which are not copied: {links}")
    rubric = json.loads((tests_dir / "rubric.json").read_text(encoding="utf-8"))
    if problems := grade.validate_rubric(rubric):
        raise PackageError(f"{tests_dir / 'rubric.json'}: " + "; ".join(problems))
    if rubric["task_id"] != task_dir.name:
        raise PackageError(f"{task_dir}: folder name and rubric task_id ({rubric['task_id']!r}) must agree")
    question = (tests_dir / "question.md").read_text(encoding="utf-8")
    if question != strip_canary((task_dir / "instruction.md").read_text(encoding="utf-8")):
        # a variant that cut instruction.md but kept the shipped question.md would show the judge what the
        # solver was not given (the premises a definitions-only cut removed)
        raise PackageError(
            f"{tests_dir / 'question.md'} must be instruction.md without its canary line, exactly what "
            "the solver is sent, so the judge grades against the same question"
        )
    source = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))

    prompt = (TEMPLATES / "judge_prompt.md").read_text(encoding="utf-8")
    if "{criteria}" in question:
        raise PackageError(f"{tests_dir / 'question.md'} holds the judge template's own placeholder")
    prompt = prompt.replace("$question", question.strip())
    core = [c for c in rubric["criteria"] if c.get("core")]
    scored = [c for c in rubric["criteria"] if not c.get("core")]

    task_toml = Template((TEMPLATES / "task.toml").read_text(encoding="utf-8")).substitute(
        task_id=task_dir.name,
        metadata="\n".join(f"{_toml(k)} = {_toml(v)}" for k, v in source.get("metadata", {}).items()),
        judge=s["judge"],
        effort=s["effort"],
    )
    files = {
        "task.toml": task_toml.encode("utf-8"),
        "tests/test.sh": (TEMPLATES / "test.sh").read_bytes(),
        "tests/finalize.py": (TEMPLATES / "finalize.py").read_bytes(),
        "tests/valid_answer.py": (TEMPLATES / "valid_answer.py").read_bytes(),
        "tests/grade.py": GRADE_PY.read_bytes(),
        "tests/reward.toml": reward_toml(rubric["w_core"]).encode("utf-8"),
        "tests/rationale/rubric.toml": judge_toml(scored, weighted=True, **s).encode("utf-8"),
        "tests/rationale/judge_prompt.md": prompt.encode("utf-8"),
    }
    if rubric["core"]["type"] == "judged":
        files["tests/core/rubric.toml"] = judge_toml(core, weighted=False, **s).encode("utf-8")
        files["tests/core/judge_prompt.md"] = prompt.encode("utf-8")
    else:
        files["tests/core/answer.py"] = (TEMPLATES / "answer.py").read_bytes()
    for name, content in files.items():  # a file rewardkit or Harbor cannot parse is caught here, not mid-job
        if name.endswith(".toml"):
            try:
                tomllib.loads(content.decode("utf-8"))
            except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
                raise PackageError(f"{task_dir.name}: the {name} written is not valid TOML: {exc}") from exc
    written = tomllib.loads(task_toml)
    if written.get("metadata", {}) != source.get("metadata", {}) or written["task"] != source.get("task"):
        raise PackageError(f"{task_dir.name}: task.toml did not keep the source's [task] and [metadata]")
    return files


def reward_toml(w_core: float) -> str:
    """tests/reward.toml: the headline reward, and the all-or-nothing rule for the reported format checks."""
    return (
        "# Written by p2c_task_re.stages.rewardkit: reward = w_core * core + (1 - w_core) * rationale,\n"
        "# with the rubric's w_core. valid_answer is reported beside it and weighs nothing.\n"
        "[scoring.valid_answer]\n"
        'aggregation = "all-pass"\n'
        "\n"
        "[[reward]]\n"
        'name = "reward"\n'
        'aggregation = "weighted-mean"\n'
        f"weights = {{ core = {w_core}, rationale = {round(1 - w_core, 6)}, valid_answer = 0.0 }}\n"
    )


def judge_toml(
    criteria: Sequence[dict],
    *,
    weighted: bool,
    judge: str,
    effort: str,
    samples: int,
    mode: str,
    timeout: int,
) -> str:
    """A rewardkit judge file: one binary criterion per rubric criterion, named by its rubric id.

    `weighted` gives each criterion its rubric points as weight (a 0-point criterion is judged and shown but
    moves nothing); otherwise all weigh the same, which is how the grader scores a judged core.
    """
    lines = [
        "# Written by p2c_task_re.stages.rewardkit from rubric.json. Re-run it rather than editing.",
        "[judge]",
        f"judge = {_toml(judge)}",
        f"files = [{_toml(ANSWER_FILE)}]",
        f"mode = {_toml(mode)}",
        f"samples = {samples}",
        f"reasoning_effort = {_toml(effort)}",
        f"timeout = {timeout}",
        'prompt_template = "judge_prompt.md"',
        "",
        "[scoring]",
        'aggregation = "weighted-mean"',
    ]
    for criterion in criteria:
        if not _NAME.fullmatch(criterion["id"]):
            raise PackageError(f"criterion id {criterion['id']!r} cannot name a rewardkit criterion")
        lines += [
            "",
            "[[criterion]]",
            f"id = {_toml(criterion['id'])}",
            f"name = {_toml(criterion['id'])}",
            'type = "binary"',
            f"weight = {float(criterion['points']) if weighted else 1.0}",
            f"description = {_toml(' '.join(criterion['text'].split()))}",
        ]
    return "\n".join(lines) + "\n"


def repackage(source: Path | str, target: Path | str, **settings: object) -> list[Path]:
    """Copy every task of dataset `source` into `target` with a rewardkit verifier; returns the task folders.

    `target` must not exist yet, or be empty: an existing dataset is never rewritten. The dataset is built in
    a folder beside `target` and moved into place whole, so a failure leaves nothing behind. Files at the top
    of `source` (a manifest.json, say) are copied; `rewardkit.json` records what was done.
    """
    source, target = Path(source), Path(target)
    tasks = find_tasks(source)
    if not tasks:
        raise PackageError(f"no task folders (*/tests/rubric.json) under {source}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise PackageError(f"{target} already holds files; a dataset is not rewritten in place")
    if source.resolve() in (target.resolve(), *target.resolve().parents) or not target.name:
        raise PackageError(f"{target} is not a folder outside the source dataset {source}")
    building = target.with_name(target.name + ".building")
    if building.exists() or building.is_symlink():
        raise PackageError(f"{building} exists: another build is running, or one was interrupted; remove it")
    rendered = {task: render(task, **settings) for task in tasks}  # all checked before a file is written
    try:
        for task, files in rendered.items():
            out = building / task.name
            out.mkdir(parents=True)
            for name in COPIED:
                if (task / name).is_dir():
                    shutil.copytree(task / name, out / name)
                else:
                    shutil.copyfile(task / name, out / name)
            (out / "tests").mkdir()
            for name in COPIED_TESTS:
                shutil.copyfile(task / "tests" / name, out / "tests" / name)
            for relative, content in files.items():
                path = out / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            for script in (*out.glob("tests/*.sh"), *out.glob("solution/*.sh")):
                script.chmod(EXECUTABLE)
        for extra in sorted(p for p in source.iterdir() if p.is_file() and not p.is_symlink()):
            shutil.copyfile(extra, building / extra.name)
        record = {
            "source": str(source),
            "verifier": "rewardkit",
            "layout": LAYOUT,
            "settings": SETTINGS | settings,
            "tasks": [task.name for task in tasks],
        }
        (building / "rewardkit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            target.rmdir()  # empty, checked above
        building.rename(target)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return [target / task.name for task in tasks]


def _toml(value: object) -> str:
    """A TOML value for a string, number, bool or list of those."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, str):
        # JSON's string escapes are a subset of TOML's; JSON leaves DEL raw, which TOML forbids.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    raise PackageError(f"cannot write {value!r} ({type(value).__name__}) as a TOML value")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="a dataset folder written by stages.package")
    parser.add_argument("target", type=Path, help="the new dataset folder (must not exist or be empty)")
    parser.add_argument("--judge", default=JUDGE, help=f"LiteLLM name of the judge model (default {JUDGE})")
    parser.add_argument("--effort", default="medium", choices=EFFORTS, help="the judge's reasoning effort")
    parser.add_argument("--samples", type=int, default=3, help="judge votes per criterion; the median counts")
    parser.add_argument(
        "--mode", default="individual", choices=MODES, help="one judge call per criterion, or one for all"
    )
    parser.add_argument("--timeout", type=int, default=600, help="seconds allowed for one judge call")
    args = parser.parse_args(argv)
    settings = {k: getattr(args, k) for k in SETTINGS}
    try:
        written = repackage(args.source, args.target, **settings)
    except (PackageError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(written)} tasks -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
