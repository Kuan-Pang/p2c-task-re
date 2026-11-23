"""The atlas profile: one YAML file that says which index a run reads, what it hides, which actions the
solver has and what they may cost (configs/atlas/<name>.yaml).

    profile = load_profile("configs/atlas/poc_none.yaml")   # validated; unknown keys are refused
    profile = resolve_profile(profile)                      # absolute paths, index_id read from the manifest
    kwargs = {"atlas": profile.model_dump(mode="json")}     # what a job file carries
    profile = AtlasProfile.model_validate(kwargs["atlas"])  # and back, inside the agent

Check a profile from the command line (prints the resolved profile as JSON, exit 1 with one line on error):

    uv run python -m p2c_task_re.atlas.config configs/atlas/poc_none.yaml

A relative `index` or `blocklist_path` is relative to the folder the command runs in (the repo root, as
for every other path the repo's commands take). `resolve_profile` refuses a profile whose index folder is
missing or whose `index_id` is not the one in the index's manifest, so a run cannot start on another
index than the one its profile names.

Values are read strictly: a yes/no key takes true or false and nothing else (not "yes", not 1), a count
takes a whole number (not true, not "20", not 20.0). A key that holds seconds or dollars takes any number,
so `max_usd: 5` is as good as `max_usd: 5.0`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from p2c_task_re.atlas.store import index_file, read_manifest

# Unknown keys are refused, and so is a value of another type than the key's: pydantic's default would
# read "yes" as true and true as 1. A whole number is still taken for a key that holds a float.
STRICT = ConfigDict(extra="forbid", strict=True)
# A path is written as text in a profile file and in a job file.
PathText = Annotated[Path, Field(strict=False)]
# The least acting time the loop will start a turn with (atlas/episode.py reads it from here): with less
# than this left before `deadline_sec - final_answer_reserve_sec`, the next call is the forced last one.
# A profile with an action enabled needs twice this to act in (`AtlasProfile`).
MIN_TURN_SEC = 30.0

LeakageRule = Literal["source_paper", "dated_on_or_after_question", "blocklist"]
ActionName = Literal[
    "resolve_entity",
    "search_evidence",
    "search_outcomes",
    "inspect_experiment",
    "compare_interventions",
    "find_related_experiments",
    "reveal_outcome",
    "record_hypothesis",
]
ACTIONS: tuple[str, ...] = (
    "resolve_entity",
    "search_evidence",
    "search_outcomes",
    "inspect_experiment",
    "compare_interventions",
    "find_related_experiments",
    "reveal_outcome",
    "record_hypothesis",
)


class ProfileError(ValueError):
    """A profile that cannot be used: it does not validate, or it does not fit its index."""


class Leakage(BaseModel):
    """What of the atlas a question may not see, and what is logged about it.

    Three things a profile author has to know (atlas/view.py has the details):

    - `outcomes: hidden` withholds each record's own outcome fields and the link to the experiment that
      starts from its end state. It is NOT outcome-blind for chain records: about one record in six ends
      in a state that is also the starting state of another experiment of its paper, and that
      experiment's name and description are setup, shown by search and inspect. Set
      `end_state_experiments: hide` to hide those experiments (and their records) as well.
    - The `blocklist` rule also hides every experiment that a blocked record ends in, with all its
      records. A visible record that ends in the same state still shows that state when revealed.
    - A name is matched against the names of the whole index: only the keys, counts and names that come
      back are taken over visible records.
    """

    model_config = STRICT

    rules: list[LeakageRule] = Field(default_factory=list)
    blocklist_path: PathText | None = None  # JSON {task_id: [row_id, ...]}
    undated: Literal["keep", "drop"] = "keep"  # dated rule: papers whose DOI carries no date
    outcomes: Literal["revealable", "hidden"] = "revealable"
    # hide: every experiment that some record ends in is hidden with its records, whatever `outcomes` is.
    end_state_experiments: Literal["show", "hide"] = "show"
    hide_paper_identity: bool = False
    audit: bool = True

    @model_validator(mode="after")
    def _rules_are_usable(self) -> Self:
        if len(set(self.rules)) != len(self.rules):
            raise ValueError(f"leakage.rules lists a rule twice: {self.rules}")
        if "blocklist" in self.rules and self.blocklist_path is None:
            raise ValueError("the blocklist rule needs leakage.blocklist_path")
        return self


class Actions(BaseModel):
    """Which actions the solver has. An empty list is the control: the same loop with no tool."""

    model_config = STRICT

    enabled: list[ActionName] = Field(default_factory=lambda: list(ACTIONS))
    reveal_requires_hypothesis: bool = False

    @model_validator(mode="after")
    def _no_action_twice(self) -> Self:
        if len(set(self.enabled)) != len(self.enabled):
            raise ValueError(f"actions.enabled lists an action twice: {self.enabled}")
        if self.reveal_requires_hypothesis and self.enabled and "record_hypothesis" not in self.enabled:
            raise ValueError("reveal_requires_hypothesis needs record_hypothesis among actions.enabled")
        return self


class Budgets(BaseModel):
    """Per-trial limits. `max_actions` and `max_reveals` are enforced by the Toolbox, `max_result_chars`
    on every observation; the others are the loop's (atlas/episode.py). The actions and the reveals are
    the limits a trial is meant to run into: the token and dollar limits are safety stops set where an
    episode that uses every action and every turn does not reach them. The time to act in is
    `deadline_sec - final_answer_reserve_sec`: a profile with an action enabled is refused when that
    is under twice MIN_TURN_SEC, 60 s (`AtlasProfile`), because the loop would not start an acting
    turn, or only when the trial lost no time before its first call."""

    model_config = STRICT

    max_actions: int = Field(default=20, ge=0)
    max_reveals: int = Field(default=15, ge=0)
    max_turns: int = Field(default=30, ge=1)
    # At least 2000: one record card, or one experiment with one arm, has to fit in an observation.
    max_result_chars: int = Field(default=6000, ge=2000)
    max_total_tokens: int = Field(default=1_200_000, gt=0)
    max_usd: float = Field(default=5.0, gt=0)
    deadline_sec: float = Field(default=2400, gt=0)
    final_answer_reserve_sec: float = Field(default=900, ge=0)

    @model_validator(mode="after")
    def _reserve_fits_the_deadline(self) -> Self:
        if self.final_answer_reserve_sec >= self.deadline_sec:
            raise ValueError(
                f"final_answer_reserve_sec ({self.final_answer_reserve_sec}) must be below "
                f"deadline_sec ({self.deadline_sec})"
            )
        return self


class AtlasProfile(BaseModel):
    """configs/atlas/*.yaml. Every key has the default of configs/atlas/poc_none.yaml except `name` and
    `index`, so a profile states only what it changes."""

    model_config = STRICT

    name: str = Field(min_length=1)
    index: PathText  # the folder holding atlas.sqlite + manifest.json
    index_id: str | None = None  # when set, the index must carry this id
    leakage: Leakage = Field(default_factory=Leakage)
    actions: Actions = Field(default_factory=Actions)
    budgets: Budgets = Field(default_factory=Budgets)

    @model_validator(mode="after")
    def _there_is_time_to_act(self) -> Self:
        # The loop forces the last call when less than MIN_TURN_SEC of acting time is left, and it reads
        # the clock after the trial has opened its index and waited for a thread. A window of exactly
        # MIN_TURN_SEC is under it by then: every trial would answer without one action and be graded as
        # an atlas run. So the window has to be twice that, which leaves a late start room for a first
        # turn. With no action enabled (the control) there is nothing to act with.
        deadline, reserve = self.budgets.deadline_sec, self.budgets.final_answer_reserve_sec
        needed = 2 * MIN_TURN_SEC
        if self.actions.enabled and deadline - reserve < needed:
            raise ValueError(
                f"budgets leave {_window(deadline - reserve)} s to act in (deadline_sec {_plain(deadline)} - "
                f"final_answer_reserve_sec {_plain(reserve)}); with an action enabled at least "
                f"{_plain(needed)} s are needed. The loop asks for the final answer once less than "
                f"{_plain(MIN_TURN_SEC)} s of that is left: in a window under {_plain(MIN_TURN_SEC)} s no "
                f"action would ever run, and in one under {_plain(needed)} s none runs when the trial "
                "starts a little late. Raise deadline_sec, lower final_answer_reserve_sec, or enable no "
                "action"
            )
        return self

    def summary(self) -> str:
        """One line for logs and the trajectory's first step: what was run under, every budget named."""
        budgets = ", ".join(f"{name}={_plain(value)}" for name, value in self.budgets.model_dump().items())
        return (
            f"atlas profile {self.name}: index_id={self.index_id or 'unpinned'}, "
            f"leakage rules={self.leakage.rules or 'none'}, outcomes={self.leakage.outcomes}, "
            f"end_state_experiments={self.leakage.end_state_experiments}, "
            f"actions={len(self.actions.enabled)}, {budgets}"
        )


def _plain(value: float) -> int | float:
    """A number as a message prints it: a whole one without ".0"."""
    return int(value) if float(value).is_integer() else value


def _window(seconds: float) -> int | float:
    """A difference of two budgets as a message prints it: with one decimal at most, cut and never
    rounded up (959.999 - 900 is "59.9": not "59.999000000000024", and not the 60 that would be
    enough)."""
    return _plain(math.floor(seconds * 10) / 10)


def describe_errors(error: ValidationError) -> str:
    """One `key: problem` clause per bad key."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or '<profile>'}: {item['msg']}"
        for item in error.errors()
    )


def load_profile(path: Path | str) -> AtlasProfile:
    """Read and validate a profile YAML. Paths in it are left as written (see `resolve_profile`)."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ProfileError(f"cannot read atlas profile {path}: {error}") from error
    if not isinstance(data, dict):
        raise ProfileError(f"atlas profile {path} must be a mapping of keys")
    try:
        return AtlasProfile.model_validate(data)
    except ValidationError as error:
        raise ProfileError(f"atlas profile {path}: {describe_errors(error)}") from error


def manifest_index_id(profile: AtlasProfile) -> str:
    """The `index_id` in the manifest of the profile's index. Raises ProfileError when the index folder
    is missing or incomplete, or when the profile pins another id."""
    sqlite = index_file(profile.index)
    if not sqlite.is_file():
        raise ProfileError(
            f"atlas profile {profile.name}: no index at {profile.index} (expected {sqlite}); "
            "build it with `python -m p2c_task_re.atlas.build`"
        )
    try:
        found = read_manifest(sqlite)["index_id"]
    except (OSError, ValueError, KeyError) as error:
        raise ProfileError(
            f"atlas profile {profile.name}: cannot read the manifest of {profile.index}: {error}"
        ) from error
    if profile.index_id is not None and profile.index_id != found:
        raise ProfileError(
            f"atlas profile {profile.name} pins index_id {profile.index_id}, but {profile.index} is {found}"
        )
    return found


def resolve_profile(profile: AtlasProfile, root: Path | str | None = None) -> AtlasProfile:
    """The profile with absolute paths (relative ones taken from `root`, default the current folder) and
    `index_id` filled from the index's manifest. Raises ProfileError when the index is missing, its id is
    not the pinned one, or the blocklist file is missing."""
    base = Path(root) if root is not None else Path.cwd()
    index = (base / profile.index).resolve()
    leakage = profile.leakage
    if leakage.blocklist_path is not None:
        blocklist = (base / leakage.blocklist_path).resolve()
        if "blocklist" in leakage.rules and not blocklist.is_file():
            raise ProfileError(f"atlas profile {profile.name}: no blocklist file at {blocklist}")
        leakage = leakage.model_copy(update={"blocklist_path": blocklist})
    located = profile.model_copy(update={"index": index, "leakage": leakage})
    return located.model_copy(update={"index_id": manifest_index_id(located)})


def main(argv: list[str] | None = None) -> int:
    """Print the resolved profile as JSON; exit 1 with one line when it cannot be used."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m p2c_task_re.atlas.config configs/atlas/<profile>.yaml", file=sys.stderr)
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
