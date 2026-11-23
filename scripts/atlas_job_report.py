"""What a Harbor job of AtlasAgent trials scored, used and cost, per model, and how often a trial reached
the records of its question's own paper.

    uv run python scripts/atlas_job_report.py jobs/<job> [jobs/<job> ...] [--csv trials.csv]

Reads every trial's result.json and verifier/reward-details.json; nothing is written except the `--csv`
file. Per agent, atlas profile, model and effort, best mean reward first, the table gives:

    Trials, No reward   trials, and how many ended without a reward (left out of the means)
    Time limit          of those, the trials that ran out of time before their answer was handed in
                        (`AtlasTimeLimit`): a slow model's slowest trials are missing from its means, so
                        read the means beside this count. A provider that turned a call away with a long
                        wait (a rate limit) is not one of these: that trial ends as `ApiError`
    reward .. valid_answer   the mean of each reward key over the trials that have a reward
    Passed              trials with `passed` >= 0.5
    Turns, Actions, Reveals   means over the trials that recorded them (model calls, atlas actions
                        charged, outcomes revealed)
    Stops               how the episodes ended: answered, forced_final (with the cause), refusal, cut_off
                        (with how many stopped at the output cap on their first turn and how many on a
                        later one); `none` is a trial that recorded no end (it timed out or raised)
    Own paper           trials in which an action returned a record or named an experiment of the
                        question's own paper (`own_paper_records` or `own_paper_experiments` > 0)
    Own outcomes        trials in which an outcome of that paper was revealed
    Own end states      trials that read in full an experiment of that paper which one of its records
                        ends in: an outcome of the paper shown as a setup, at no reveal
                        (`own_paper_end_states` > 0). A lower bound of what was readable
    Named end states    trials in which a result named such an experiment, read in full or not
                        (`own_paper_end_states_named` > 0): a record card and a sibling list print its
                        state name beside the handle, and that name is the record's end state, mostly word
                        for word. It includes the trials of the column before it
    (the four `Own ...` and `Named ...` cells are `n of m`, m being the trials that recorded the counter,
    or `-` when none did: a job run before the counter existed)
    Not in atlas        trials whose question's paper has no record in the atlas index
    Cache read          the share of the solver's input tokens that came from the prompt cache, over the
                        trials that report one (`-`: none does)
    Solver $, Judge $   the solver's spend from the agent context, the judge's from reward-details.json

Under the table: the atlas index the trials ran on (its folder's name, `index_id` and schema version, as
each trial recorded them: two builds from the same source files share their `index_id`, so the name and
the schema version are what tells them apart), once when all atlas trials agree and as a count per index,
marked `MIXED`, when they do not; the exceptions recorded; how many acting turns were dropped, of either
kind: turns that ran out of time (`timed_out_turns`: what they were billed is in no total) and turns the
provider turned away with a short wait (`turned_away_turns`: billed nothing; a trial from before that key
was recorded reads as 0, and counted such a turn among its `timed_out_turns`); how many trials began their
loop late (`first_call_wait_s` of `LATE_START_SEC` or more: they waited for a worker thread, which happens
when more trials run at once than the host has threads for, and the wait came out of their time); and what
the leakage view noted about its rules (`notes`: a rule that hid nothing for a task, experiments hidden
with a blocked record), each note with the number of trials that carry it.

The atlas columns come from `agent_result.metadata.atlas`, which AtlasAgent writes
(src/p2c_task_re/harbor_atlas_agent.py); a trial of another agent (single-shot, oracle) shows `-` there, so
a baseline job can be given beside an atlas job. A trial from before `index` was recorded shows the folder
name from its job config. `--csv` writes one row per trial with the same fields (`notes` joined with
" | "). When several jobs are given and their atlas trials did not all run on one index, a last line says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

KEYS = ("reward", "core", "rationale", "passed", "valid_answer")
ATLAS_COUNTS = (
    "turns",
    "timed_out_turns",
    "turned_away_turns",
    "lost_call_turns",
    "calls",
    "actions",
    "reveals",
    "hypotheses",
    "calls_not_run",
)
OWN_PAPER = (
    "own_paper_records",
    "own_paper_outcomes",
    "own_paper_experiments",
    "own_paper_end_states",
    "own_paper_end_states_named",
)
CACHE = ("cache_read_input_tokens", "cache_creation_input_tokens")
TIME_LIMIT = "AtlasTimeLimit"  # the exception of a trial whose time was over before it had an answer
LATE_START_SEC = 10.0  # a trial whose loop began this long after the trial did waited for a thread
CSV_FIELDS = (
    "job",
    "trial",
    "task",
    "agent",
    "profile",
    "index",
    "index_id",
    "schema_version",
    "model",
    "effort",
    *KEYS,
    "stop",
    "forced_by",
    *ATLAS_COUNTS,
    *OWN_PAPER,
    "own_papers",
    "hidden_records",
    "hidden_end_state_experiments",
    "notes",
    "first_call_wait_s",
    "refusal",
    "stop_reason",
    "input_tokens",
    "output_tokens",
    *CACHE,
    "solver_usd",
    "judge_usd",
    "exception",
)


def judge_usd(detail: object) -> float:
    """The judge spend recorded under one entry of reward-details.json."""
    if isinstance(detail, list):
        return sum(judge_usd(item) for item in detail)
    if not isinstance(detail, dict):
        return 0.0
    own = (detail.get("usage") or {}).get("cost_usd") or 0.0
    return own + sum(judge_usd(c.get("detail")) for c in detail.get("components") or [])


def trial_row(result_path: Path) -> dict[str, Any]:
    """One trial as a flat record (the CSV's columns). A field the trial did not record is None."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    agent = (result.get("config") or {}).get("agent") or {}
    info = result.get("agent_info") or {}
    context = result.get("agent_result") or {}
    metadata = context.get("metadata") or {}
    atlas = metadata.get("atlas") or {}
    kwargs = agent.get("kwargs") or {}
    profile = kwargs.get("atlas") or {}  # the profile the job config carries, for a trial that died early
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    details_path = result_path.parent / "verifier" / "reward-details.json"
    details = json.loads(details_path.read_text(encoding="utf-8")) if details_path.exists() else {}
    row: dict[str, Any] = {
        "job": result_path.parent.parent.name,
        "trial": result.get("trial_name") or result_path.parent.name,
        "task": (result.get("task_name") or "").removeprefix("p2c/"),
        "agent": info.get("name") or agent.get("name") or "-",
        "profile": atlas.get("profile") or profile.get("name"),
        # The folder's name only. A trial that did not record it has the path in its job config.
        "index": atlas.get("index") or (Path(profile["index"]).name if profile.get("index") else None),
        "index_id": atlas.get("index_id") or profile.get("index_id"),
        "schema_version": atlas.get("schema_version"),
        "model": (info.get("model_info") or {}).get("name") or agent.get("model_name") or "-",
        "effort": kwargs.get("reasoning_effort"),
        "stop": atlas.get("stop"),
        "forced_by": atlas.get("forced_by"),
        "own_papers": atlas.get("own_papers"),
        "hidden_records": atlas.get("hidden_records"),
        "hidden_end_state_experiments": atlas.get("hidden_end_state_experiments"),
        "notes": " | ".join(atlas.get("notes") or []) or None,
        "first_call_wait_s": atlas.get("first_call_wait_s"),
        "refusal": metadata.get("refusal"),
        "stop_reason": metadata.get("stop_reason"),
        "input_tokens": context.get("n_input_tokens"),
        "output_tokens": context.get("n_output_tokens"),
        "solver_usd": context.get("cost_usd"),
        "judge_usd": sum(judge_usd(detail) for detail in details.values()) if details else None,
        "exception": (result.get("exception_info") or {}).get("exception_type"),
        "is_atlas": bool(atlas),
        "graded": bool(rewards),
    }
    row |= {key: rewards.get(key) for key in KEYS}
    if row["valid_answer"] is None:  # the first task layout called it `answer_format`
        row["valid_answer"] = rewards.get("answer_format")
    row |= {key: atlas.get(key) for key in (*ATLAS_COUNTS, *OWN_PAPER, *CACHE)}
    if atlas and row["turned_away_turns"] is None:  # a trial from before the key was recorded
        row["turned_away_turns"] = 0
    return row


def trial_rows(job: Path) -> list[dict[str, Any]]:
    return [trial_row(path) for path in sorted(job.glob("*/result.json"))]


def mean(rows: Sequence[dict[str, Any]], key: str, digits: int = 3) -> str:
    values = [row[key] for row in rows if row.get(key) is not None]
    return f"{fmean(values):.{digits}f}" if values else "-"


def stops(rows: Sequence[dict[str, Any]]) -> str:
    """How the atlas episodes of `rows` ended, most frequent first: forced ends with their causes, and
    cut-off ends split into those on the first turn (the model never acted) and those on a later one."""
    ended = Counter(row["stop"] or "none" for row in rows)
    causes = Counter(row["forced_by"] for row in rows if row["stop"] == "forced_final" and row["forced_by"])
    cut = [row for row in rows if row["stop"] == "cut_off"]
    first = sum((row["turns"] or 0) <= 1 for row in cut)
    parts = []
    for stop, n in ended.most_common():
        why = ""
        if stop == "forced_final":
            why = ", ".join(f"{cause} {m}" for cause, m in causes.most_common())
        elif stop == "cut_off":
            why = f"turn 1: {first}, later: {len(cut) - first}"
        parts.append(f"{n} {stop}" + (f" ({why})" if why else ""))
    return ", ".join(parts) or "-"


def touched(rows: Sequence[dict[str, Any]], *keys: str) -> str:
    """`n of m`: of the m trials of `rows` that recorded any of the counters `keys`, the n in which one
    is above 0. `-` when no trial recorded any (the job is older than the counter)."""
    known = [row for row in rows if any(row[key] is not None for key in keys)]
    if not known:
        return "-"
    return f"{sum(any((row[key] or 0) > 0 for key in keys) for row in known)} of {len(known)}"


def cache_share(rows: Sequence[dict[str, Any]]) -> str:
    """The share of the input tokens read from the prompt cache, over the trials that report a count."""
    known = [row for row in rows if row["cache_read_input_tokens"] is not None and row["input_tokens"]]
    if not known:
        return "-"
    read = sum(row["cache_read_input_tokens"] for row in known)
    return f"{read / sum(row['input_tokens'] for row in known):.0%}"


def notes(rows: Sequence[dict[str, Any]]) -> list[str]:
    """One line per thing the leakage view noted, with the number of trials that carry it, most frequent
    first. Notes that differ only in a number are one line (the number shown as N)."""
    seen = Counter(
        re.sub(r"\d+", "N", note) for row in rows for note in (row["notes"] or "").split(" | ") if note
    )
    return [f"- {n} trials: {note}" for note, n in seen.most_common()]


def indexes(rows: Sequence[dict[str, Any]]) -> Counter[tuple[str | None, str | None, str | None]]:
    """How many atlas trials of `rows` ran on each index: (folder name, index_id, schema version), as the
    trials recorded them. A trial that recorded no atlas block (it ended before its loop began) is left
    out: it opened no index."""
    return Counter((row["index"], row["index_id"], row["schema_version"]) for row in rows if row["is_atlas"])


def index_name(index: tuple[str | None, str | None, str | None]) -> str:
    name, index_id, schema = index
    return (
        f"{name or 'folder not recorded'} (index_id {index_id or 'not recorded'}, "
        f"schema {schema or 'not recorded'})"
    )


def index_line(rows: Sequence[dict[str, Any]]) -> str | None:
    """Which atlas index the trials ran on: one name when they agree, a count per index when they do
    not, None when no trial recorded one."""
    found = indexes(rows)
    if not found:
        return None
    if len(found) == 1:
        return f"Atlas index: {index_name(next(iter(found)))}."
    parts = [f"{n} trial{'s' if n != 1 else ''} on {index_name(index)}" for index, n in found.most_common()]
    return "MIXED atlas indexes, the trials are not comparable as one group: " + "; ".join(parts) + "."


def dropped_line(rows: Sequence[dict[str, Any]]) -> str | None:
    """How many acting turns were dropped, by kind, or None when none was. A turn that ran out of time
    was billed for what the model had written, and no total has that bill; a turn the provider turned
    away with a wait began no reply and was billed nothing."""

    def counted(key: str) -> tuple[str, int]:
        lost = [row[key] for row in rows if row[key]]
        said = f"{sum(lost)} in {len(lost)} trial{'s' if len(lost) != 1 else ''}" if lost else "none"
        return said, sum(lost)

    (slow, n_slow), (away, n_away) = counted("timed_out_turns"), counted("turned_away_turns")
    if not n_slow and not n_away:
        return None
    return (
        f"Acting turns dropped: {slow} ran out of time, {away} {'was' if n_away == 1 else 'were'} told by "
        "the provider to wait. Only a turn that ran out of time was billed, and that bill is not in the "
        "solver spend."
    )


def report(job: Path, rows: Sequence[dict[str, Any]]) -> str:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["agent"], row["profile"] or "-", row["model"], row["effort"] or "-"].append(row)
    head = ["Agent", "Profile", "Model", "Effort", "Trials", "No reward", "Time limit", *KEYS, "Passed"]
    head += ["Turns", "Actions", "Reveals", "Stops", "Own paper", "Own outcomes", "Own end states"]
    head += ["Named end states", "Not in atlas", "Cache read", "Solver $", "Judge $"]
    lines = [f"## {job}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def mean_reward(item: tuple[Any, list[dict[str, Any]]]) -> float:
        graded = [row["reward"] for row in item[1] if row["graded"] and row["reward"] is not None]
        return fmean(graded) if graded else -1.0

    for (agent, profile, model, effort), trials in sorted(groups.items(), key=mean_reward, reverse=True):
        graded = [row for row in trials if row["graded"]]
        atlas = [row for row in trials if row["is_atlas"]]
        cells = [agent, profile, model, effort, str(len(trials)), str(len(trials) - len(graded))]
        cells.append(str(sum(row["exception"] == TIME_LIMIT for row in trials)))
        cells += [mean(graded, key) for key in KEYS]
        cells.append(str(sum((row["passed"] or 0) >= 0.5 for row in graded)))
        if atlas:
            cells += [mean(atlas, key, 1) for key in ("turns", "actions", "reveals")]
            cells.append(stops(atlas))
            cells.append(touched(atlas, "own_paper_records", "own_paper_experiments"))
            cells.append(touched(atlas, "own_paper_outcomes"))
            cells.append(touched(atlas, "own_paper_end_states"))
            cells.append(touched(atlas, "own_paper_end_states_named"))
            cells.append(str(sum(row["own_papers"] == 0 for row in atlas)))
            cells.append(cache_share(atlas))
        else:
            cells += ["-"] * 10
        cells += [f"{sum(row[key] or 0.0 for row in trials):.2f}" for key in ("solver_usd", "judge_usd")]
        lines.append("| " + " | ".join(cells) + " |")
    errors = Counter(row["exception"] for row in rows if row["exception"])
    lines.append("")
    if on_index := index_line(rows):
        lines.append(on_index)
    lines += [
        f"{len(rows)} trials; solver ${sum(row['solver_usd'] or 0.0 for row in rows):.2f}, "
        f"judge ${sum(row['judge_usd'] or 0.0 for row in rows):.2f}."
        + (
            " Exceptions recorded: " + ", ".join(f"{n} {name}" for name, n in sorted(errors.items())) + "."
            if errors
            else ""
        ),
    ]
    if dropped := dropped_line(rows):
        lines.append(dropped)
    if late := [wait for row in rows if (wait := row["first_call_wait_s"] or 0.0) >= LATE_START_SEC]:
        lines.append(
            f"{len(late)} trials began their loop {LATE_START_SEC:g} s or more after they started (the "
            f"longest wait {max(late):.0f} s): that time came out of their deadline."
        )
    if noted := notes(rows):
        lines += ["", "Noted by the leakage view:", *noted]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """One row per trial, the columns of CSV_FIELDS; an unrecorded field is an empty cell."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("jobs", nargs="+", type=Path, help="job folders (jobs/<job>)")
    parser.add_argument("--csv", type=Path, help="also write one row per trial to this file")
    args = parser.parse_args(argv)
    everything: list[dict[str, Any]] = []
    for job in args.jobs:
        if not job.is_dir():
            print(f"error: {job} is not a job folder", file=sys.stderr)
            return 1
        rows = trial_rows(job)
        everything += rows
        print(report(job, rows))
    if len(args.jobs) > 1 and len(indexes(everything)) > 1:
        print("Across these jobs: " + (index_line(everything) or ""))
    if args.csv is not None:
        write_csv(args.csv, everything)
        print(f"{len(everything)} trials -> {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
