"""The oracle profile: one YAML file that says which index a run reads, what it hides, how many matches a
query returns and what an episode may use (configs/exp_oracle/<name>.yaml).

    profile = load_profile("configs/exp_oracle/m1_eval_ext.yaml")   # validated; unknown keys are refused
    profile = resolve_profile(profile)                              # absolute paths, the manifest's index_id
    kwargs = {"oracle": profile.model_dump(mode="json")}            # what a job file carries
    profile = OracleProfile.model_validate(kwargs["oracle"])        # and back, inside the agent
    view = split.open_view(profile, task)                           # the atlas harness's leakage View

Check a profile from the command line (prints it resolved, as JSON; exit 1 with one line on error):

    uv run python -m p2c_task_re.exp_oracle.config configs/exp_oracle/m1_eval_ext.yaml

The leakage block is the atlas harness's (`atlas.config.Leakage`), read the same way and applied by the same
View, so a rule hides the same rows in both harnesses. Two of its keys mean nothing here:
`hide_paper_identity` (the oracle never shows a paper's title, DOI or handle, only its year) and `outcomes`
(the oracle exists to show outcomes; `hidden` is refused). Values are read strictly, as in atlas.config.

One key beside the block is the oracle's own: `split_before` (a date, YYYY-MM-DD) gives the
`dated_on_or_after_question` rule a fixed date in place of the question's, so that every question of a
training split sees the same papers: those dated before it (exp_oracle/split.py, plan section 7).
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from p2c_task_re.atlas.config import (
    STRICT,
    Actions,
    AtlasProfile,
    Leakage,
    PathText,
    ProfileError,
    describe_errors,
)
from p2c_task_re.atlas.config import resolve_profile as resolve_atlas_profile

__all__ = [
    "AnswerSettings",
    "CARRIER_KEYS",
    "OracleBudgets",
    "OracleProfile",
    "OracleSettings",
    "ProfileError",
    "as_atlas_profile",
    "load_profile",
    "resolve_profile",
]

# Keys that, as extra keys on a record, say how the cells were kept rather than what was tested: T-cell
# activation (anti-CD3 with anti-CD28, IL2) and the DMSO vehicle. Such an extra does not turn a "same"
# perturbation into "contains"; it is listed as background. Named in a proposal beside another
# perturbation they are background too; named alone (or with other carriers only), they are what is asked.
# IL2 is a carrier only in T-cell culture or beside anti-CD3/anti-CD28 (`matcher._CARRIER_ONLY_IN`).
# (`disease_state|*` keys, tumor implantation among them, are background on both sides anyway.)
CARRIER_KEYS = ("biologic|ANTI-CD3E", "biologic|ANTI-CD28", "biologic|IL2", "compound|dmso")


class OracleSettings(BaseModel):
    """How the oracle answers a query."""

    model_config = STRICT

    k: int = Field(default=2, ge=1, le=3)  # matches per query, one per paper
    carrier_keys: list[str] = Field(default_factory=lambda: list(CARRIER_KEYS))


class OracleBudgets(BaseModel):
    """Per-trial limits. `max_calls` (query_experiment and open_experiment) and `max_turns` (replies, the
    final one included) are the limits a trial is meant to run into; tokens, dollars and the deadline are
    safety stops. The model acts until `deadline_sec - final_answer_reserve_sec`; then the last call is
    made with no tools."""

    model_config = STRICT

    max_calls: int = Field(default=6, ge=0)
    max_turns: int = Field(default=10, ge=1)
    max_result_chars: int = Field(default=6000, ge=2000)
    max_total_tokens: int = Field(default=600_000, gt=0)
    max_usd: float = Field(default=5.0, gt=0)
    deadline_sec: float = Field(default=5400, gt=0)
    final_answer_reserve_sec: float = Field(default=600, ge=0)

    @model_validator(mode="after")
    def _reserve_fits_the_deadline(self) -> Self:
        if self.deadline_sec - self.final_answer_reserve_sec < 60:
            raise ValueError(
                f"budgets leave {self.deadline_sec - self.final_answer_reserve_sec:g} s to act in "
                f"(deadline_sec {self.deadline_sec:g} - final_answer_reserve_sec "
                f"{self.final_answer_reserve_sec:g}); at least 60 s are needed"
            )
        return self


class AnswerSettings(BaseModel):
    """How the final answer is taken."""

    model_config = STRICT

    max_invalid: int = Field(default=2, ge=0)  # invalid submit_answer calls before the next is taken as is
    nudges: int = Field(default=1, ge=0)  # "no tool call and no valid answer" reminders per episode


class OracleProfile(BaseModel):
    """configs/exp_oracle/*.yaml. Every key has a default except `name` and `index`."""

    model_config = STRICT

    name: str = Field(min_length=1)
    index: PathText  # the folder holding atlas.sqlite + manifest.json
    index_id: str | None = None  # when set, the index must carry this id
    leakage: Leakage = Field(default_factory=Leakage)
    oracle: OracleSettings = Field(default_factory=OracleSettings)
    budgets: OracleBudgets = Field(default_factory=OracleBudgets)
    answer: AnswerSettings = Field(default_factory=AnswerSettings)
    # True: an observation holding a record or an experiment of the question's own paper, any other the
    # View hides, or any the audit reads from leakage.blocklist_path itself (whether or not the blocklist
    # rule is on: tools.audit_rows), is never sent; the trial fails with OracleHarnessError instead (it is
    # not graded).
    audit_fault: bool = True
    # A fixed date for the dated rule (YYYY-MM-DD): `dated_on_or_after_question` then hides every paper dated
    # on or after it (and undated ones per leakage.undated), whatever the question's own date.
    split_before: str | None = None

    @field_validator("split_before", mode="before")
    @classmethod
    def _date_as_text(cls, value: Any) -> Any:
        # YAML reads an unquoted 2025-07-01 as a date.
        return value.isoformat() if isinstance(value, date) else value

    @model_validator(mode="after")
    def _outcomes_are_shown(self) -> Self:
        if self.leakage.outcomes == "hidden":
            raise ValueError("leakage.outcomes: hidden makes no oracle; the oracle shows outcomes")
        if not self.leakage.audit and self.audit_fault:
            raise ValueError("audit_fault needs leakage.audit: true")
        if self.split_before is not None:
            try:
                written = date.fromisoformat(self.split_before).isoformat()
            except ValueError:
                written = None
            if written != self.split_before:
                raise ValueError(f"split_before must be a date written YYYY-MM-DD, not {self.split_before!r}")
            if "dated_on_or_after_question" not in self.leakage.rules:
                raise ValueError("split_before needs the dated_on_or_after_question rule in leakage.rules")
        return self

    def summary(self) -> str:
        """One line for logs and the trajectory's first step: what was run under, every budget named."""
        budgets = ", ".join(f"{name}={_plain(value)}" for name, value in self.budgets.model_dump().items())
        return (
            f"oracle profile {self.name}: index_id={self.index_id or 'unpinned'}, "
            f"leakage rules={self.leakage.rules or 'none'}"
            f"{f', split_before={self.split_before}' if self.split_before else ''}, k={self.oracle.k}, "
            f"audit_fault={self.audit_fault}, {budgets}"
        )


def _plain(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def as_atlas_profile(profile: OracleProfile) -> AtlasProfile:
    """The atlas profile the leakage View takes: the same index and leakage, no atlas action."""
    return AtlasProfile(
        name=profile.name,
        index=profile.index,
        index_id=profile.index_id,
        leakage=profile.leakage,
        actions=Actions(enabled=[]),
    )


def load_profile(path: Path | str) -> OracleProfile:
    """Read and validate a profile YAML. Paths in it are left as written (see `resolve_profile`)."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ProfileError(f"cannot read oracle profile {path}: {error}") from error
    if not isinstance(data, dict):
        raise ProfileError(f"oracle profile {path} must be a mapping of keys")
    try:
        return OracleProfile.model_validate(data)
    except ValidationError as error:
        raise ProfileError(f"oracle profile {path}: {describe_errors(error)}") from error


def resolve_profile(profile: OracleProfile, root: Path | str | None = None) -> OracleProfile:
    """The profile with absolute paths (relative ones taken from `root`, default the current folder) and
    `index_id` filled from the index's manifest. Raises ProfileError as atlas.config.resolve_profile does:
    a missing index, another index_id than the pinned one, a missing blocklist file."""
    resolved = resolve_atlas_profile(as_atlas_profile(profile), root)
    return profile.model_copy(
        update={"index": resolved.index, "index_id": resolved.index_id, "leakage": resolved.leakage}
    )


def main(argv: list[str] | None = None) -> int:
    """Print the resolved profile as JSON; exit 1 with one line when it cannot be used."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        usage = "usage: python -m p2c_task_re.exp_oracle.config configs/exp_oracle/<profile>.yaml"
        print(usage, file=sys.stderr)
        return 2
    try:
        profile = resolve_profile(load_profile(args[0]))
    except ProfileError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(profile.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
