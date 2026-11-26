"""What Harbor jobs of the experiment-oracle agent (`p2c-exp-oracle`) scored, used and cost, per model and
effort, with the numbers a GRPO run needs: how much the reward varies within each task's group of trials.

    uv run python scripts/exp_oracle_job_report.py jobs/<job> [jobs/<job> ...] [--csv trials.csv]

Reads every trial's result.json, verifier/reward-details.json and agent/oracle_actions.jsonl; nothing is
written except the `--csv` file. One table per job, one row per agent, oracle profile, model and effort,
best mean reward first:

    Trials, No reward      trials, and how many ended without a reward, or with one Harbor marks invalid
                           (`reward_valid: false`, e.g. an ApiError): left out of every mean and group
    Reward                 the mean reward over the trials that have one
    Groups                 tasks with at least 2 rewarded trials (a GRPO group)
    Mean SD                the mean over those groups of the population SD of their rewards
    SD < 0.05              groups whose rewards hardly vary (a dead group gives no gradient)
    Mixed                  groups whose rewards are not all equal
    Stops                  how the episodes ended (submitted, answered, forced_final with its cause, ...)
    Answer source          where the answer came from (submit_answer, reply_json, forced_schema, ...)
    Calls                  oracle calls per trial (query_experiment and open_experiment, errors included)
    Labels                 the labels of the matches shown, summed (close / related / distant)
    Relaxed                the share of the queries whose result said what had to give
    Invalid                invalid submit_answer calls, summed
    Own paper              records, experiments and outcomes of the question's own paper shown, summed
                           over the trials (`own_paper_*`): it must be 0
    Blocklist              handles the audit's own read of the blocklist and the own paper held back or
                           logged (`blocklist_rows`), summed over the trials that record it: it must be 0
    Solver $, Judge $      the solver's spend from the agent context, the judge's from reward-details.json

The oracle columns come from `agent_result.metadata.oracle`, which OracleAgent writes
(src/p2c_task_re/exp_oracle/agent.py); a trial of another agent shows `-` there. Queries are read from that
block's `queries` when it has one, else counted in agent/oracle_actions.jsonl (the lines whose result
carried an `asked` block). `--csv` writes one row per trial with the fields of CSV_FIELDS (the labels as
`labels_<name>` columns).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

KEYS = ("reward", "core", "rationale", "passed", "valid_answer")
LABELS = ("close", "related", "distant")
OWN_PAPER = (
    "own_paper_records",
    "own_paper_experiments",
    "own_paper_outcomes",
    "own_paper_end_states",
    "own_paper_end_states_named",
)
DEAD_SD = 0.05  # a group whose rewards vary less than this gives (almost) no GRPO signal
ACTIONS_LOG = Path("agent") / "oracle_actions.jsonl"
CSV_FIELDS = (
    "job",
    "trial",
    "task",
    "agent",
    "profile",
    "index",
    "index_id",
    "model",
    "effort",
    *KEYS,
    "graded",  # false for a trial without a reward or with one Harbor marks invalid: leave out its reward
    "stop",
    "forced_by",
    "answer_source",
    "turns",
    "calls",
    "charged",
    "queries",
    "relaxed",
    "invalid_answers",
    "nudges",
    *(f"labels_{label}" for label in LABELS),
    *OWN_PAPER,
    "blocklist_rows",
    "errors",
    "input_tokens",
    "output_tokens",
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


def queries_logged(trial: Path) -> int | None:
    """The queries of a trial's oracle_actions.jsonl (lines with an `asked` block); None without the file."""
    path = trial / ACTIONS_LOG
    if not path.is_file():
        return None
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        n += isinstance(entry, dict) and "asked" in entry
    return n


def trial_row(result_path: Path) -> dict[str, Any]:
    """One trial as a flat record (the CSV's columns, and a few more). A field not recorded is None."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    trial = result_path.parent
    agent = (result.get("config") or {}).get("agent") or {}
    info = result.get("agent_info") or {}
    context = result.get("agent_result") or {}
    metadata = context.get("metadata") or {}
    oracle = metadata.get("oracle") or {}
    kwargs = agent.get("kwargs") or {}
    profile = kwargs.get("oracle") or {}  # the profile the job config carries, for a trial that died early
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    details_path = trial / "verifier" / "reward-details.json"
    details = json.loads(details_path.read_text(encoding="utf-8")) if details_path.exists() else {}
    labels = oracle.get("labels") or {}
    queries = oracle.get("queries")
    if queries is None and oracle:
        queries = queries_logged(trial)
    errors = oracle.get("errors") or {}
    row: dict[str, Any] = {
        "job": trial.parent.name,
        "trial": result.get("trial_name") or trial.name,
        "task": (result.get("task_name") or "").removeprefix("p2c/"),
        "agent": info.get("name") or agent.get("name") or "-",
        "profile": oracle.get("profile") or profile.get("name"),
        "index": oracle.get("index") or (Path(profile["index"]).name if profile.get("index") else None),
        "index_id": oracle.get("index_id") or profile.get("index_id"),
        "model": (info.get("model_info") or {}).get("name") or agent.get("model_name") or "-",
        "effort": kwargs.get("reasoning_effort"),
        "stop": oracle.get("stop"),
        "forced_by": oracle.get("forced_by"),
        "answer_source": oracle.get("answer_source"),
        "turns": oracle.get("turns"),
        "calls": oracle.get("calls"),
        "charged": oracle.get("charged"),
        "queries": queries,
        "relaxed": oracle.get("relaxed"),
        "invalid_answers": oracle.get("invalid_answers"),
        "nudges": oracle.get("nudges"),
        **{f"labels_{label}": labels.get(label) if oracle else None for label in LABELS},
        **{key: oracle.get(key) for key in OWN_PAPER},
        "blocklist_rows": oracle.get("blocklist_rows"),
        "errors": " ".join(f"{code}={n}" for code, n in sorted(errors.items())) or None,
        "input_tokens": context.get("n_input_tokens"),
        "output_tokens": context.get("n_output_tokens"),
        "solver_usd": context.get("cost_usd"),
        "judge_usd": sum(judge_usd(detail) for detail in details.values()) if details else None,
        "exception": (result.get("exception_info") or {}).get("exception_type"),
        "is_oracle": bool(oracle),
        # Harbor still verifies a trial whose error leaves no valid reward (an ApiError): its reward_valid
        # is false, and it counts as a trial without a reward.
        "graded": bool(rewards) and result.get("reward_valid", True) is not False,
    }
    row |= {key: rewards.get(key) for key in KEYS}
    return row


def trial_rows(job: Path) -> list[dict[str, Any]]:
    return [trial_row(path) for path in sorted(job.glob("*/result.json"))]


def mean(rows: Sequence[dict[str, Any]], key: str, digits: int = 3) -> str:
    values = [row[key] for row in rows if row.get(key) is not None]
    return f"{fmean(values):.{digits}f}" if values else "-"


def grpo(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The within-group numbers over the rewarded trials of `rows`, grouped by task: groups (tasks with
    at least 2 rewards), their mean population SD, how many have an SD below DEAD_SD, and how many hold
    rewards that are not all equal."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["graded"] and row["reward"] is not None:
            by_task[row["task"]].append(float(row["reward"]))
    groups = [rewards for rewards in by_task.values() if len(rewards) >= 2]
    sds = [pstdev(rewards) for rewards in groups]
    return {
        "groups": len(groups),
        "mean_sd": fmean(sds) if sds else None,
        "dead": sum(sd < DEAD_SD for sd in sds),
        "mixed": sum(len(set(rewards)) > 1 for rewards in groups),
    }


def counted(rows: Sequence[dict[str, Any]], key: str) -> str:
    """The values of `key` in `rows`, most frequent first ("none": not recorded)."""
    seen = Counter(row[key] or "none" for row in rows)
    return ", ".join(f"{n} {value}" for value, n in seen.most_common()) or "-"


def stops(rows: Sequence[dict[str, Any]]) -> str:
    """How the episodes ended, most frequent first, forced ends with their causes."""
    ended = Counter(row["stop"] or "none" for row in rows)
    causes = Counter(row["forced_by"] for row in rows if row["stop"] == "forced_final" and row["forced_by"])
    parts = []
    for stop, n in ended.most_common():
        why = ", ".join(f"{cause} {m}" for cause, m in causes.most_common()) if stop == "forced_final" else ""
        parts.append(f"{n} {stop}" + (f" ({why})" if why else ""))
    return ", ".join(parts) or "-"


def total(rows: Sequence[dict[str, Any]], key: str) -> int:
    return sum(row[key] or 0 for row in rows)


def relaxed_rate(rows: Sequence[dict[str, Any]]) -> str:
    known = [row for row in rows if row["queries"] is not None and row["relaxed"] is not None]
    queries = sum(row["queries"] for row in known)
    return f"{sum(row['relaxed'] for row in known) / queries:.0%}" if queries else "-"


def own_paper(rows: Sequence[dict[str, Any]]) -> str:
    """The own-paper things shown, summed over the trials, and in how many trials (must be 0)."""
    keys = ("own_paper_records", "own_paper_experiments", "own_paper_outcomes")
    known = [row for row in rows if any(row[key] is not None for key in keys)]
    if not known:
        return "-"
    shown = sum(total(known, key) for key in keys)
    trials = sum(any((row[key] or 0) > 0 for key in keys) for row in known)
    return f"{shown} in {trials} of {len(known)}"


def blocklist_rows(rows: Sequence[dict[str, Any]]) -> str:
    """The audit's blocklist and own-paper handles, summed over the trials that record them (must be 0)."""
    known = [row for row in rows if row["blocklist_rows"] is not None]
    if not known:
        return "-"
    trials = sum(row["blocklist_rows"] > 0 for row in known)
    return f"{total(known, 'blocklist_rows')} in {trials} of {len(known)}"


def report(job: Path, rows: Sequence[dict[str, Any]]) -> str:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["agent"], row["profile"] or "-", row["model"], row["effort"] or "-"].append(row)
    head = ["Agent", "Profile", "Model", "Effort", "Trials", "No reward", "Reward", "Groups", "Mean SD"]
    head += [f"SD < {DEAD_SD:g}", "Mixed", "Stops", "Answer source", "Calls", "Labels", "Relaxed", "Invalid"]
    head += ["Own paper", "Blocklist", "Solver $", "Judge $"]
    lines = [f"## {job}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def mean_reward(item: tuple[Any, list[dict[str, Any]]]) -> float:
        graded = [row["reward"] for row in item[1] if row["graded"] and row["reward"] is not None]
        return fmean(graded) if graded else -1.0

    for (agent, profile, model, effort), trials in sorted(groups.items(), key=mean_reward, reverse=True):
        graded = [row for row in trials if row["graded"]]
        oracle = [row for row in trials if row["is_oracle"]]
        numbers = grpo(trials)
        cells = [agent, profile, model, effort, str(len(trials)), str(len(trials) - len(graded))]
        cells += [mean(graded, "reward"), str(numbers["groups"])]
        cells.append("-" if numbers["mean_sd"] is None else f"{numbers['mean_sd']:.3f}")
        cells += [str(numbers["dead"]), str(numbers["mixed"])]
        if oracle:
            cells += [stops(oracle), counted(oracle, "answer_source"), mean(oracle, "calls", 1)]
            cells.append(" / ".join(f"{label} {total(oracle, f'labels_{label}')}" for label in LABELS))
            cells += [relaxed_rate(oracle), str(total(oracle, "invalid_answers")), own_paper(oracle)]
            cells.append(blocklist_rows(oracle))
        else:
            cells += ["-"] * 8
        cells += [f"{sum(row[key] or 0.0 for row in trials):.2f}" for key in ("solver_usd", "judge_usd")]
        lines.append("| " + " | ".join(cells) + " |")
    errors = Counter(row["exception"] for row in rows if row["exception"])
    lines += [
        "",
        f"{len(rows)} trials; solver ${sum(row['solver_usd'] or 0.0 for row in rows):.2f}, "
        f"judge ${sum(row['judge_usd'] or 0.0 for row in rows):.2f}."
        + (
            " Exceptions recorded: " + ", ".join(f"{n} {name}" for name, n in sorted(errors.items())) + "."
            if errors
            else ""
        ),
    ]
    indexes = Counter((row["index"], row["index_id"]) for row in rows if row["is_oracle"])
    if len(indexes) > 1:
        lines.append(
            "MIXED indexes: "
            + "; ".join(f"{n} trials on {name} ({index_id})" for (name, index_id), n in indexes.most_common())
        )
    elif indexes:
        (name, index_id), _ = indexes.most_common(1)[0]
        lines.append(f"Index: {name} (index_id {index_id}).")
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
    if args.csv is not None:
        write_csv(args.csv, everything)
        print(f"{len(everything)} trials -> {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
