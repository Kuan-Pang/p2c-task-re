from __future__ import annotations

import stat

import pytest

from p2c_llm_servers import cli, runs, slurm
from p2c_llm_servers.config import load_config
from p2c_llm_servers.runs import RunError


def submitted(config, python, fake_bin, job="77"):
    calls = fake_bin("sbatch", f"echo {job}")
    return *slurm.submit(config, python=python), calls


def test_a_submitted_run_has_its_own_config_key_and_script(home, config, python_with_vllm, fake_bin):
    run, job, calls = submitted(config, python_with_vllm, fake_bin)
    assert job == "77" == runs.job_id(run) and run.parent == home
    assert calls.read_text().split() == ["--parsable", str(run / "job.sbatch")]
    assert load_config(run / "config.yaml") == config
    script = (run / "job.sbatch").read_text()
    for line in ("--qos=il", "--gres=gpu:a100:2", "--export=NIL", "--signal=B:TERM@60", "--requeue"):
        assert f"#SBATCH {line}\n" in script
    assert script.splitlines()[-1] == f"exec {python_with_vllm} -u -m p2c_llm_servers.serve {run}"


def test_only_the_owner_can_read_the_key_and_it_is_in_no_other_file(home, config, python_with_vllm, fake_bin):
    run, _, _ = submitted(config, python_with_vllm, fake_bin)
    key = run / "api_key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and stat.S_IMODE(run.stat().st_mode) == 0o700
    secret = key.read_text()
    assert len(secret) >= 32
    assert [path.name for path in run.iterdir() if secret in path.read_text()] == ["api_key"]


def test_a_refused_or_tested_submission_leaves_no_run(home, config, python_with_vllm, fake_bin):
    fake_bin("sbatch", "echo no such partition >&2; exit 1")
    with pytest.raises(RunError, match="no such partition"):
        slurm.submit(config, python=python_with_vllm)
    calls = fake_bin("sbatch", "echo job 5 to start at noon >&2")
    _, said = slurm.submit(config, python=python_with_vllm, test_only=True)
    assert said == "job 5 to start at noon" and "--test-only" in calls.read_text()
    assert list(home.iterdir()) == []


def test_submitting_without_vllm_is_refused(home, config, tmp_path):
    with pytest.raises(RunError, match="uv sync --extra vllm"):
        slurm.submit(config, python=tmp_path / "python")
    assert not home.exists()


def test_a_second_submission_in_the_same_second_is_refused(home, monkeypatch):
    class Clock:
        @staticmethod
        def now():
            from datetime import datetime

            return datetime(2026, 1, 1)

    monkeypatch.setattr(runs, "datetime", Clock)
    runs.new_run("a")
    with pytest.raises(RunError, match="try again"):
        runs.new_run("a")


@pytest.mark.parametrize("folder", ["with blank", "with%j", 'with"quote'])
def test_a_home_that_would_break_the_job_script_is_refused(tmp_path, monkeypatch, folder):
    monkeypatch.setenv("LLM_SERVERS_HOME", str(tmp_path / folder))
    with pytest.raises(RunError, match="not allowed"):
        runs.home()


def test_a_relative_home_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_SERVERS_HOME", "runs")
    assert runs.home() == tmp_path.resolve() / "runs"


# --- what Slurm says ------------------------------------------------------------------------------

RUNNING = "JobId=77 JobState=RUNNING Reason=None Dependency=(null) Restarts={0} StartTime=T NodeList=ampere9"


def slurm_says(fake_bin, line: str = "", accounting: str = "") -> None:
    if line:
        fake_bin("scontrol", f"echo '{line}'")
    else:
        fake_bin("scontrol", "echo 'slurm_load_jobs error: Invalid job id specified' >&2; exit 1")
    fake_bin("sacct", f"echo '{accounting}'")


@pytest.mark.parametrize(
    ("line", "accounting", "state", "over", "stuck", "shown"),
    [
        (RUNNING.format(0), "", "RUNNING", False, False, "RUNNING on ampere9"),
        (
            "JobState=PENDING Reason=Resources Dependency=(null) Restarts=0 StartTime=T NodeList=",
            *("", "PENDING", False, False, "PENDING (Resources; estimated start T)"),
        ),
        (
            "JobState=PENDING Reason=job requeued in held state Dependency=(null) StartTime=T",
            *("", "PENDING", False, True, "PENDING (job requeued in held state; estimated start T)"),
        ),
        (
            "JobState=REQUEUE_HOLD Reason=launch failure limit exceeded requeued held Dependency=(null)",
            *("", "REQUEUE_HOLD", False, True),
            "REQUEUE_HOLD (launch failure limit exceeded requeued held)",
        ),
        (
            "JobState=PENDING Reason=DependencyNeverSatisfied Dependency=x StartTime=T",
            *("", "PENDING", False, True),
            "PENDING (DependencyNeverSatisfied; estimated start T)",
        ),
        ("JobState=COMPLETING Reason=None X=1", "", "COMPLETING", False, False, "COMPLETING"),
        ("", "CANCELLED by 24194", "CANCELLED", True, False, "CANCELLED"),
        ("", "", "UNKNOWN", True, False, "UNKNOWN"),
    ],
)
def test_a_jobs_state(fake_bin, line, accounting, state, over, stuck, shown):
    slurm_says(fake_bin, line, accounting)
    job = slurm.job("77")
    assert (job.state, job.over, job.stuck, str(job)) == (state, over, stuck, shown)


def test_slurm_not_answering_is_an_error_and_not_a_state(fake_bin):
    fake_bin("scontrol", "echo 'Unable to contact slurm controller' >&2; exit 1")
    with pytest.raises(RunError, match="Unable to contact"):
        slurm.job("77")
    fake_bin("scontrol", "echo 'Invalid job id specified' >&2; exit 1")
    fake_bin("sacct", "echo 'no accounting' >&2; exit 1")
    with pytest.raises(RunError, match="no accounting"):
        slurm.job("77")


def test_a_hanging_slurm_is_given_up_on(fake_bin, monkeypatch):
    monkeypatch.setattr(slurm, "ASK_TIMEOUT_S", 0.2)
    fake_bin("scontrol", "exec sleep 5")
    with pytest.raises(RunError, match="no answer"):
        slurm.job("77")


# --- endpoints ------------------------------------------------------------------------------------


@pytest.fixture
def healthy(monkeypatch):
    """Whether the server answers /health."""
    state = {"up": True}
    monkeypatch.setattr(cli, "answers", lambda url, timeout: b"" if state["up"] else None)
    return state


@pytest.fixture
def ready(home, config, python_with_vllm, fake_bin, healthy):
    """A run whose server said it is ready, in its job's first start on ampere9."""
    run, _, _ = submitted(config, python_with_vllm, fake_bin)
    mine = {"job_id": "77", "restarts": 0, "node": "ampere9.stanford.edu"}
    runs.set_status(run, "ready", **mine)
    at = {"base_url": "http://n:1/v1", "api_key_file": str(run / "api_key"), **mine}
    runs.write_json(run / "endpoint.json", at)
    slurm_says(fake_bin, RUNNING.format(0))
    return run


def test_env_prints_lines_without_the_key(ready, capsys):
    assert cli.main(["env", "tiny"]) == 0
    out = capsys.readouterr().out
    assert "export P2C_VLLM_BASE_URL=http://n:1/v1\n" in out and f"$(cat {ready}/api_key)" in out
    assert runs.api_key(ready) not in out
    assert cli.endpoint(cli.describe(ready))["api_key"] == runs.api_key(ready)


REQUEUED = "JobState=PENDING Reason=BeginTime Dependency=(null) Restarts=1 StartTime=T NodeList="


@pytest.mark.parametrize(
    ("line", "accounting", "state"),
    [
        (REQUEUED, "", "queued"),  # the node was lost: the files are of the start before
        (RUNNING.format(1), "", "queued"),  # started again, and has not said anything yet
        (RUNNING.format(0).replace("ampere9", "ampere3"), "", "ready"),  # not where the endpoint is
        (RUNNING.format(0).replace("RUNNING", "COMPLETING"), "", "ready"),
        ("", "NODE_FAIL", "gone"),
    ],
)
def test_an_endpoint_a_lost_start_left_behind_is_not_used(ready, fake_bin, capsys, line, accounting, state):
    slurm_says(fake_bin, line, accounting)
    found = cli.describe(ready)
    assert found["endpoint"] is None and found["server"]["state"] == state
    assert cli.main(["env", "tiny"]) == 1 and cli.main(["wait", "tiny", "--timeout", "0"]) == 1
    out, err = capsys.readouterr()
    assert "http" not in out and "is not ready" in err
    assert cli.main(["list"]) == 0 and capsys.readouterr().out.split()[-1] == state


@pytest.mark.parametrize(
    ("state", "shown"), [("stopped", "stopped"), ("failed", "failed"), ("ready", "gone")]
)
def test_a_run_whose_job_is_over_shows_how_its_server_ended(ready, fake_bin, capsys, state, shown):
    runs.set_status(ready, state)
    slurm_says(fake_bin, "", "CANCELLED by 1")
    assert cli.main(["list"]) == 0 and capsys.readouterr().out.split()[-1] == shown
    (ready / "job_id").unlink()
    assert cli.main(["list"]) == 0 and capsys.readouterr().out.split()[-1] == shown


def test_a_server_that_does_not_answer_is_not_handed_out(ready, healthy, capsys):
    healthy["up"] = False
    assert cli.main(["env", "tiny"]) == 1
    assert "http://n:1/health does not answer" in capsys.readouterr().err


def test_wait_rides_out_a_slow_server(ready, healthy, monkeypatch, capsys):
    replies = [None, None, b""]
    monkeypatch.setattr(cli, "answers", lambda url, timeout: replies.pop(0))
    assert cli.wait(ready, None, poll_s=0.01)["base_url"] == "http://n:1/v1"
    monkeypatch.setattr(cli, "answers", lambda url, timeout: None)
    with pytest.raises(RunError, match="does not answer"):
        cli.wait(ready, None, poll_s=0.01, patience=2)


def test_wait_ends_when_the_server_is_ready_stuck_or_over(ready, fake_bin, capsys):
    assert cli.main(["wait", "tiny"]) == 0
    assert '"base_url": "http://n:1/v1"' in capsys.readouterr().out
    slurm_says(fake_bin, "JobState=PENDING Reason=JobHeldUser Dependency=(null) StartTime=T")
    assert cli.main(["wait", "tiny"]) == 1
    assert "will not start by itself" in capsys.readouterr().err
    slurm_says(fake_bin, "", "TIMEOUT")
    assert cli.main(["wait", "tiny"]) == 1
    assert "is over: TIMEOUT" in capsys.readouterr().err


def test_wait_rides_out_a_slurm_that_does_not_answer(ready, fake_bin, tmp_path, capsys):
    flag = tmp_path / "asked"
    answer = f"echo '{RUNNING.format(0)}'"
    fake_bin("scontrol", f"if [[ -e {flag} ]]; then {answer}; else touch {flag}; exit 1; fi")
    assert cli.wait(ready, None, poll_s=0.01)["base_url"] == "http://n:1/v1"
    fake_bin("scontrol", "exit 1")
    with pytest.raises(RunError, match="scontrol failed"):
        cli.wait(ready, None, poll_s=0.01, patience=2)
    flag.unlink()
    fake_bin("scontrol", f"if [[ -e {flag} ]]; then {answer}; else touch {flag}; exit 1; fi")
    assert cli.pick_patiently("tiny", poll_s=0.01)["run"] == ready
    flag.unlink()
    with pytest.raises(RunError, match="scontrol failed"):
        cli.pick("tiny")


def test_a_failing_slurm_does_not_use_up_the_patience_for_good(ready, fake_bin, tmp_path):
    """Failures, an answer and failures again: only those in a row count."""
    (ready / "endpoint.json").unlink()
    count = tmp_path / "count"
    answer = RUNNING.format(0)
    body = f"n=$(cat {count} 2>/dev/null || echo 0); echo $((n + 1)) > {count}\n"
    body += f"case $n in 2|5) echo '{answer}';; 8) echo 'Invalid job id' >&2; exit 1;; *) exit 1;; esac"
    fake_bin("scontrol", body)
    fake_bin("sacct", "echo TIMEOUT")
    with pytest.raises(RunError, match="is over: TIMEOUT"):
        cli.wait(ready, None, poll_s=0.01, patience=2)


# --- which run ------------------------------------------------------------------------------------


@pytest.fixture
def three(home, fake_bin):
    """Runs a (job 1), b (job 2) and a newer a (job 3); `go(1, 3)` says which jobs are running."""
    made = []
    for day, (name, job) in enumerate((("a", "1"), ("b", "2"), ("a", "3")), start=1):
        run = home / f"{name}-2026010{day}-000000"
        run.mkdir(parents=True)
        (run / "job.sbatch").touch()
        (run / "job_id").write_text(f"{job}\n")
        made.append(run)

    def go(*running: int) -> None:
        cases = "|".join(str(job) for job in running) or "none"
        fake_bin(
            "scontrol",
            f"case $4 in {cases}) echo '{RUNNING.format(0)}';; *) echo Invalid job id >&2; exit 1;; esac",
        )
        fake_bin("sacct", "echo FAILED")

    return made, go


def test_a_run_is_found_by_name_server_job_or_path(three, home):
    (first, other, last), _ = three
    assert runs.find_runs(None) == [first, other, last]
    assert runs.find_runs("a") == [first, last]
    for wanted in ("2", other.name, str(other)):
        assert runs.find_runs(wanted) == [other]
    with pytest.raises(RunError, match="no run c"):
        runs.find_runs("c")


def test_a_name_means_the_newest_run_that_is_not_over(three):
    (first, other, last), go = three
    go(1, 2)
    assert cli.pick("a")["run"] == first and cli.pick(None)["run"] == other
    go()
    assert cli.pick("a")["run"] == last


def test_a_waiting_job_is_live_too(three, fake_bin):
    (first, _, last), _ = three
    body = (
        f"case $4 in 1) echo '{RUNNING.format(0)}';; *) echo 'JobState=PENDING Reason=x StartTime=T';; esac"
    )
    fake_bin("scontrol", body)
    assert cli.pick("a")["run"] == last != first


def test_a_cancel_slurm_refuses_is_an_error(three, fake_bin, capsys):
    three[1](1)
    fake_bin("scancel", "echo no permission >&2; exit 1")
    assert cli.main(["stop", "a"]) == 1 and "no permission" in capsys.readouterr().err


def test_stop_cancels_the_one_live_run(three, fake_bin, capsys):
    _, go = three
    calls = fake_bin("scancel", "")
    with pytest.raises(SystemExit):
        cli.main(["stop"])
    go(1)
    assert cli.main(["stop", "a"]) == 0 and calls.read_text() == "1\n"
    go(1, 3)
    assert cli.main(["stop", "a"]) == 1 and "several live runs" in capsys.readouterr().err
    go()
    assert cli.main(["stop", "a"]) == 1 and "no job of a is live" in capsys.readouterr().err
    assert calls.read_text() == "1\n"
