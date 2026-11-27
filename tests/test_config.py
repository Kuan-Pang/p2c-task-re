"""Tests for the config schema (PLAN §10): every experiment composes through Hydra and validates, a typo
inside a YAML file is rejected with a readable message, and roles can be swapped from the command line."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from pydantic import ValidationError

from p2c_task_re import run
from p2c_task_re.cli import CONFIG_DIR
from p2c_task_re.config import Config, describe_errors, roster_warnings, validate

EXPERIMENTS = sorted(path.stem for path in (CONFIG_DIR / "experiment").glob("*.yaml"))


def compose_config(*overrides: str, config_dir: Path = CONFIG_DIR) -> Config:
    """The config `p2c-pipeline <overrides>` would run with."""
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return validate(compose(config_name="pipeline", overrides=list(overrides)))


def problems(*overrides: str, config_dir: Path = CONFIG_DIR) -> str:
    """describe_errors() of a config that must not validate."""
    with pytest.raises(ValidationError) as caught:
        compose_config(*overrides, config_dir=config_dir)
    return describe_errors(caught.value)


def test_the_experiments_are_the_three_plan_ones() -> None:
    assert EXPERIMENTS == ["eval", "full", "pilot"]


def test_the_config_dir_is_the_repos_absolute_configs_folder() -> None:
    assert CONFIG_DIR.is_absolute() and (CONFIG_DIR / "pipeline.yaml").is_file()


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_every_experiment_composes_validates_and_names_known_stages(experiment: str) -> None:
    cfg = compose_config(f"+experiment={experiment}")
    assert cfg.run_name == experiment
    known = [stage.name for stage in run.STAGES]
    assert cfg.run_stages and set(cfg.run_stages) <= set(known)


def test_the_base_config_validates_without_an_experiment() -> None:
    cfg = compose_config()
    assert cfg.run_stages == [] and cfg.pilot is None
    assert cfg.models.roles.judge.model == "claude-sonnet-5-5"
    assert [spec.provider for spec in cfg.models.roles.panel] == ["openai", "anthropic"]


def test_the_pilot_pins_five_papers_and_a_reduced_difficulty_panel() -> None:
    cfg = compose_config("+experiment=pilot")
    assert cfg.pilot is not None and len(cfg.pilot.papers) == 5
    assert cfg.stages.gates.difficulty.k == 3
    assert compose_config().stages.gates.difficulty.k == 6


def test_the_pilot_runs_s1_before_s0_with_the_m1_yield_settings() -> None:
    cfg = compose_config("+experiment=pilot")
    assert cfg.run_stages == ["facts", "select", "candidates", "package", "review"]
    assert compose_config("+experiment=full").run_stages[:2] == ["facts", "select"]
    assert cfg.pilot is not None and cfg.pilot.candidates_per_paper == 6
    assert cfg.stages.candidate.max_revisions == 3
    v2 = cfg.stages.gates.v2
    assert (v2.samples_per_model, v2.min_valid_per_model) == (5, 4)  # one invalid trial does not hold V2


def test_the_rationale_request_is_off_unless_the_config_turns_it_on() -> None:
    """stages.build.rationale_ask adds build.RATIONALE_ASK to every Answer format: benchmark-facing wording,
    so no experiment sets it and the run snapshot records it when one does."""
    for experiment in EXPERIMENTS:
        assert compose_config(f"+experiment={experiment}").stages.build.rationale_ask is False
    assert compose_config().stages.build.rationale_ask is False
    assert compose_config("stages.build.rationale_ask=true").stages.build.rationale_ask is True
    assert "stages.build.rationale_ask: Input should be a valid boolean" in problems(
        "stages.build.rationale_ask=sometimes"
    )


def test_the_stem_check_only_records_unless_the_config_lets_it_block() -> None:
    """stages.critic.stem_blocking lets S5's stem check fail a review (F5 and F7, once per candidate); off,
    its entries are written to the S5 details and change no verdict."""
    for experiment in EXPERIMENTS:
        assert compose_config(f"+experiment={experiment}").stages.critic.stem_blocking is False
    assert compose_config().stages.critic.stem_blocking is False
    assert compose_config("stages.critic.stem_blocking=true").stages.critic.stem_blocking is True
    assert "stages.critic.stem_blocking: Input should be a valid boolean" in problems(
        "stages.critic.stem_blocking=sometimes"
    )


# ----------------------------------------------------------------------------- typos inside YAML


@pytest.mark.parametrize(
    ("file", "old", "new", "expected"),
    [
        ("stages/default.yaml", "judge_samples: 3", "judge_sampels: 3", "stages.grading.judge_sampels"),
        ("stages/default.yaml", "rationale_ask: false", "rationale_aks: false", "stages.build.rationale_aks"),
        ("stages/default.yaml", "stem_blocking: false", "stem_bloking: false", "stages.critic.stem_bloking"),
        ("data/post_jan.yaml", "meca_root:", "meca_rot:", "data.meca_rot"),
        ("models/default.yaml", "  model: claude-sonnet", "  modle: claude-sonnet", "models.sonnet.modle"),
        ("families/v1.yaml", "f3: {enabled: true,", "f3: {enabeld: true,", "families.f3.enabeld"),
        ("experiment/pilot.yaml", "max_tasks_per_paper:", "max_task_per_paper:", "pilot.max_task_per_paper"),
        ("pipeline.yaml", "concurrency: 8", "concurency: 8", "concurency"),
    ],
)
def test_a_typo_inside_a_yaml_file_is_rejected_readably(
    tmp_path: Path, file: str, old: str, new: str, expected: str
) -> None:
    configs = shutil.copytree(CONFIG_DIR, tmp_path / "configs")
    path = configs / file
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")

    message = problems("+experiment=pilot", config_dir=configs)
    assert any(line.startswith(f"  {expected}: unknown key") for line in message.splitlines()), message
    assert "required key is missing" in message  # the correctly spelled key is reported too


def test_a_typo_on_the_command_line_is_caught_by_hydra() -> None:
    with pytest.raises(ConfigCompositionException, match="eval.agentz"):
        compose_config("eval.agentz=[nop]")


def test_a_wrong_value_names_the_key_and_the_value() -> None:
    message = problems("stages.grading.judge_effort=meduim", "budget_usd=-1")
    assert "stages.grading.judge_effort: Input should be 'low', 'medium'" in message
    assert "(got 'meduim')" in message
    assert "budget_usd: Input should be greater than 0 (got -1)" in message


# ---------------------------------------------------------------------------------------- roster


def test_a_role_is_overridden_from_the_command_line() -> None:
    cfg = compose_config("models.roles.critic=${models.gpt}")
    assert cfg.models.roles.critic.provider == "openai"
    assert cfg.models.roles.critic.model == "gpt-6.1-sol"
    assert cfg.models.roles.generator.model == "claude-sonnet-5-5"
    assert cfg.models.roster()["critic"] == cfg.models.gpt


def test_a_list_role_and_a_single_field_are_overridden_too() -> None:
    cfg = compose_config("models.roles.panel=[${models.sonnet}]", "models.roles.judge.effort=low")
    assert [spec.model for spec in cfg.models.roles.panel] == ["claude-sonnet-5-5"]
    assert cfg.models.roles.judge.effort == "low"
    assert cfg.models.sonnet.effort == "high"  # the override changed the role, not the shared entry


def test_a_role_is_a_rolespec() -> None:
    message = problems("models.roles.critic.provider=mistral", "models.roles.judge.effort=extreme")
    providers = "'anthropic', 'openai', 'google', 'openrouter', 'vllm' or 'tinker'"
    assert f"models.roles.critic.provider: Input should be {providers}" in message
    assert "models.roles.judge.effort:" in message


def test_refusal_fallback_goes_through_load_roster() -> None:
    message = problems("models.refusal_fallback=[generator,panel]")
    assert "models: refusal_fallback may list only ['adversary', 'critic', 'generator']" in message
    assert "got ['panel']" in message


def test_the_default_roster_breaks_no_startup_rule() -> None:
    assert roster_warnings(compose_config().models.roles) == []


def test_roster_rules_warn_rather_than_fail() -> None:
    one_model = compose_config("models.roles.checker=[${models.sonnet},${models.sonnet}]")
    (warning,) = roster_warnings(one_model.models.roles)
    assert warning.startswith("checker has no model other than the generator's (claude-sonnet-5-5)")
    heldout = compose_config("models.roles.heldout=${models.sonnet}")
    assert roster_warnings(heldout.models.roles) == [
        "heldout claude-sonnet-5-5 must lie outside panel",
        "heldout claude-sonnet-5-5 must differ from the generator",
    ]


# ----------------------------------------------------------------------------- cross-key checks


def test_an_agent_must_be_builtin_or_a_set_role() -> None:
    agents = ["oracle", "nop", "panel", "judge"]
    assert compose_config(f"eval.agents=[{','.join(agents)}]").eval.agents == agents
    unknown = problems("eval.agents=[oracle,critc]")
    assert "eval.agents: 'critc' is neither oracle nor nop nor a role in models.roles" in unknown
    assert "eval.agents: role 'heldout' is unset" in problems("eval.agents=[heldout]")


def test_a_family_takes_only_its_own_directions() -> None:
    assert "f4.directions: F4 cannot be ['forward']" in problems("families.f4.directions=[forward]")
    assert compose_config("families.f2.directions=[forward]").families.f2.directions == ["forward"]


def test_corpus_priority_must_list_each_corpus() -> None:
    message = problems("data.corpus_priority=[immunology]")
    assert "data: corpus_priority ['immunology'] must list each" in message


def test_the_bench_roster_adds_seventeen_distinct_solvers_to_the_default_roles() -> None:
    default = compose_config("+experiment=eval")
    assert default.models.roles.bench is None
    assert "unset (null)" in problems("+experiment=eval", "eval.agents=[bench]")

    cfg = compose_config("+experiment=eval", "models=bench", "eval.agents=[bench]")
    bench = cfg.models.roles.bench
    assert bench is not None and len(bench) == len({spec.model for spec in bench}) == 17
    assert {spec.provider for spec in bench} == {"anthropic", "openai", "google", "openrouter"}
    assert all(spec.effort == "high" for spec in bench)
    # 128,000 output tokens, and the provider's own limit where that is lower.
    lower = {spec.model: spec.max_tokens for spec in bench if spec.max_tokens != 128000}
    assert lower == {
        "gemini-4-carbon": 32768,
        "gemini-4-argon": 32768,
        "gemini-4-hydrogen": 65536,
        "gemini-4-neon": 65536,
    }
    # The default roster's panel entry is what the Harbor agents run for these two: the caps agree.
    panel = {spec.model: spec for spec in cfg.models.roles.panel}
    assert len(panel) == 2 and all(panel[spec.model] == spec for spec in bench if spec.model in panel)
    assert all(spec.price_per_mtok.input and spec.price_per_mtok.output for spec in bench)
    assert run.eval_agents(cfg) == bench
    # Everything but the bench role is the default roster.
    rest = {"exclude": {"bench"}}
    assert cfg.models.roles.model_dump(**rest) == default.models.roles.model_dump(**rest)


def test_the_effort_sweep_rosters_take_the_level_from_the_command_line() -> None:
    """bench_oai and bench_oai_sol hold the OpenAI solvers of the reasoning-effort sweep; a run sets one level
    for all of its models with `models.roles.bench.<i>.effort=<level>` and changes nothing else about them."""
    bench = compose_config("+experiment=eval", "models=bench").models.roles.bench
    by_model = {spec.model: spec for spec in bench}
    levels = [f"models.roles.bench.{i}.effort=max" for i in range(3)]
    cfg = compose_config("+experiment=eval", "models=bench_oai", "eval.agents=[bench]", *levels)
    three = cfg.models.roles.bench
    assert [spec.model for spec in three] == ["gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"]
    assert all(spec.effort == "max" for spec in three)
    assert all(spec.model_copy(update={"effort": "high"}) == by_model[spec.model] for spec in three)

    (sol,) = compose_config(
        "+experiment=eval", "models=bench_oai_sol", "eval.agents=[bench]", "models.roles.bench.0.effort=low"
    ).models.roles.bench
    assert (sol.provider, sol.model, sol.effort, sol.max_tokens) == ("openai", "gpt-6.2-sol", "low", 128000)
    assert "gpt-6.2-sol" not in by_model  # its `high` level is a run of its own, not a reuse
