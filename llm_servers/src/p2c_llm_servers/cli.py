"""`llm-server`: submit, watch, use and stop the servers.

    llm-server download <config>      fetch the weights and check them
    llm-server show <config>          the validated config and the vLLM command line
    llm-server submit <config>        queue a server (--time, --test-only)
    llm-server list                   every run and its state
    llm-server status [run]           one run in full (the newest by default)
    llm-server wait [run]             until it is ready; fails if it fails
    llm-server env [run]              shell lines that set P2C_VLLM_BASE_URL and P2C_VLLM_API_KEY
    llm-server check [run]            send it 12 test checks (half a minute when idle)
    llm-server bench [run]            measure its throughput (--concurrency, --requests, --max-tokens)
    llm-server stop <run>             cancel its job

A run is its folder name, its Slurm job or its server's name: the newest run of that server whose job is
not over, or the newest. `stop` wants exactly one live run.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from p2c_llm_servers import runs, slurm
from p2c_llm_servers.config import ConfigError, dump_config, load_config
from p2c_llm_servers.runs import RunError
from p2c_llm_servers.serve import answers
from p2c_llm_servers.weights import WeightsError, check_present, download


def describe(run: Path) -> dict:
    number = runs.job_id(run)
    job = slurm.job(number) if number else None
    server = runs.read_json(run / "status.json") or {"state": "queued"}
    if job is None or job.over:
        if server["state"] in ("queued", "starting", "ready"):
            server = {"state": "gone", "was": server}  # the job ended without a word from the server
    elif server["state"] != "queued" and (job.state == "PENDING" or job.restarts != server.get("restarts")):
        server = {"state": "queued", "was": server}  # requeued: those are the words of an earlier start
    found = runs.read_json(run / "endpoint.json")
    if found and (server["state"] != "ready" or job.state != "RUNNING" or not same_start(found, job)):
        found = None  # left over from a start that could not remove it
    return {"run": run, "number": number, "job": job, "server": server, "endpoint": found}


def same_start(endpoint: dict, job: slurm.Job) -> bool:
    return endpoint.get("restarts") == job.restarts and endpoint["node"].split(".")[0] == job.node


def pick(wanted: str | None) -> dict:
    """The run a command means: of those it may mean the newest whose job is not over, else the newest."""
    found = runs.find_runs(wanted)
    described = None
    for run in reversed(found):
        one = describe(run)
        described = described or one
        if one["job"] and not one["job"].over:
            return one
    return described


def endpoint(found: dict) -> dict:
    """The endpoint of a server that is ready and answers, with its key."""
    run, at = found["run"], found["endpoint"]
    if at is None:
        raise RunError(
            f"{run.name} is not ready ({found['job'] or 'no job'}; server {found['server']['state']})"
        )
    health = at["base_url"].removesuffix("/v1") + "/health"
    if answers(health, timeout=15) is None:
        raise RunError(f"{run.name} is ready by its files, but {health} does not answer")
    return {**at, "api_key": runs.api_key(run)}


def pick_patiently(wanted: str | None, poll_s: float = 10.0, patience: int = 30) -> dict:
    for attempt in range(patience + 1):
        try:
            return pick(wanted)
        except slurm.SlurmError as error:
            if attempt == patience:
                raise
            print(f"Slurm: {error}", file=sys.stderr, flush=True)
            time.sleep(poll_s)


def wait(run: Path, timeout_s: float | None, poll_s: float = 10.0, patience: int = 30) -> dict:
    """The endpoint when it is ready. Slurm may fail to answer `patience` times in a row."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    last, failures = "", 0
    while True:
        try:
            found = describe(run)
            failures = failures if found["endpoint"] else 0
        except RunError as error:
            failures += 1
            if failures > patience:
                raise
            print(f"Slurm: {error}", file=sys.stderr, flush=True)
            time.sleep(poll_s)
            continue
        line = f"{found['job']}; server {found['server']['state']}"
        if line != last:
            print(line, file=sys.stderr, flush=True)
            last = line
        if found["job"] is None or found["job"].over:
            raise RunError(f"{run.name} is over: {found['job']}, {json.dumps(found['server'])}")
        if found["job"].stuck:
            raise RunError(f"{run.name} will not start by itself: {found['job']}")
        if found["endpoint"]:
            try:
                endpoint(found)
            except RunError as error:  # one slow answer is not the end of it
                failures += 1
                if failures > patience:
                    raise
                print(error, file=sys.stderr, flush=True)
            else:
                return found["endpoint"]
        if deadline is not None and time.monotonic() > deadline:
            raise RunError(f"{run.name} is not ready after {timeout_s:.0f} s")
        time.sleep(poll_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-server", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "show", "submit"):
        command = commands.add_parser(name)
        command.add_argument("config")
        if name == "submit":
            command.add_argument("--time", help="Slurm time limit instead of the config's, e.g. 4:00:00")
            command.add_argument("--test-only", action="store_true", help="ask Slurm when it would start")
    commands.add_parser("list")
    for name in ("status", "wait", "env", "check", "bench", "stop"):
        command = commands.add_parser(name)
        command.add_argument("run", nargs=None if name == "stop" else "?")
        if name == "wait":
            command.add_argument("--timeout", type=float, help="seconds; without it, as long as it takes")
        if name == "bench":
            command.add_argument("--concurrency", type=int, default=32)
            command.add_argument("--requests", type=int, default=64)
            command.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    try:
        return run_command(args)
    except (ConfigError, RunError, WeightsError) as error:
        print(f"llm-server: {error}", file=sys.stderr)
        return 1


def run_command(args: argparse.Namespace) -> int:
    if args.command in ("download", "show", "submit"):
        config = load_config(args.config)
        if args.command == "download":
            manifest = download(config.model)
            size = sum(entry["bytes"] for entry in manifest["files"].values())
            print(f"{config.model.path}: {len(manifest['files'])} files, {size / 1e9:.1f} GB, all verified")
        elif args.command == "show":
            print(dump_config(config))
            print(shlex.join(config.command("python", 20000, 0)))
        else:
            check_present(config.model)
            if args.time:
                config = type(config).model_validate(
                    config.model_dump() | {"slurm": config.slurm.model_dump() | {"time": args.time}}
                )
            run, said = slurm.submit(config, test_only=args.test_only)
            print(said if args.test_only else f"{run.name}: Slurm job {said}\n{run}")
        return 0
    if args.command == "list":
        for run in runs.all_runs() if runs.home().exists() else []:
            found = describe(run)
            job = found["job"] or "never submitted"
            print(f"{run.name:40} {found['number'] or '-':>9}  {job!s:60} {found['server']['state']}")
        return 0
    if args.command == "stop":
        return stop(args.run)
    found = pick_patiently(args.run) if args.command == "wait" else pick(args.run)
    run = found["run"]
    if args.command == "status":
        shown = found | {"run": run.name, "job": str(found["job"]), "folder": str(run)}
        print(json.dumps(shown, indent=1))
    elif args.command == "wait":
        print(json.dumps(wait(run, args.timeout), indent=1))
    elif args.command == "env":
        # The key is read when the lines are evaluated, so it is not in the terminal's history.
        at = endpoint(found)
        print(f"export P2C_VLLM_BASE_URL={shlex.quote(at['base_url'])}")
        print(f'export P2C_VLLM_API_KEY="$(cat {shlex.quote(at["api_key_file"])})"')
    elif args.command in ("check", "bench"):
        from p2c_llm_servers import check

        at = endpoint(found)
        if args.command == "check":
            return check.check(at)
        print(json.dumps(check.bench(at, args.concurrency, args.requests, args.max_tokens), indent=1))
    return 0


def stop(wanted: str) -> int:
    live = [one for run in runs.find_runs(wanted) if (one := describe(run))["job"] and not one["job"].over]
    if len(live) != 1:
        names = ", ".join(one["run"].name for one in live)
        raise RunError(
            f"{wanted} means several live runs: {names}" if live else f"no job of {wanted} is live"
        )
    slurm.cancel(live[0]["number"])
    print(f"cancelled job {live[0]['number']} ({live[0]['run'].name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
