"""What every pipeline stage is handed, and the two helpers they all use (PLAN §3, docs/pipeline.md).

`Context` carries the validated config, the run folder and the ledger, and makes model calls by role so
each call is priced, budgeted and tagged. Prompts are markdown files beside the code that uses them
(stages/prompts/, gates/prompts/), split into `## <name>` sections with `{{PLACEHOLDER}}` slots.

    ctx.call(role, user, *, system=None, spec=None, schema=None, tag=None) -> Completion
    ctx.ask_json(role, *, system, user, model=None, spec=None, tag=None) -> (value, Completion)
    ctx.judging(samples=None) -> evaluate.JudgeConfig
    load_prompt(path) -> {section: text};  fill(template, **values) -> str

`ask_json` is for records too large or too free-form for strict structured output (a recipe, a fact sheet,
an attack): the model replies with one JSON object, the helper parses it (one enclosing code fence is
allowed), validates it against `model`, and on a parse or validation error asks once more with the error
quoted. Small fixed shapes (votes, verdicts) use `call(..., schema=records.strict_schema(Model))`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from p2c_task_re import llm
from p2c_task_re.config import Config
from p2c_task_re.evaluate import JudgeConfig
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import Completion, RoleSpec

_SECTION = re.compile(r"^## +(\S+)\s*$", re.MULTILINE)
_SLOT = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
_FENCE = re.compile(r"^```[^\n`]*\n(?P<body>.*?)\n?```$", re.DOTALL)
_STRAY_CLOSERS = "}] \t\r\n"  # what may trail a complete JSON object without changing its meaning


class StageError(Exception):
    """A model call could not produce a usable result (refusal, or invalid JSON after the repair)."""


def load_prompt(path: Path | str) -> dict[str, str]:
    """The `## name` sections of a prompt file; text before the first section is a note and is dropped."""
    text = Path(path).read_text()
    parts = _SECTION.split(text)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2], strict=True)}


def fill(template: str, **values: Any) -> str:
    """Replace every `{{KEY}}` in one pass; values are inserted verbatim, never re-scanned."""

    def slot(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"prompt slot {{{{{key}}}}} has no value")
        value = values[key]
        return value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)

    return _SLOT.sub(slot, template)


def parse_json_object(text: str) -> dict[str, Any]:
    """The one JSON object a reply consists of (optionally inside one enclosing code fence).

    A reply whose object is followed only by stray closing brackets (a model's common slip, which
    `json.loads` reports as "Extra data") is read as that object; any other trailing text is an error.
    """
    body = text.strip()
    if match := _FENCE.fullmatch(body):
        body = match.group("body").strip()
    try:
        value = json.loads(body)
    except json.JSONDecodeError as exc:
        if not exc.msg.startswith("Extra data") or body[exc.pos :].strip(_STRAY_CLOSERS):
            raise
        value = json.loads(body[: exc.pos])
    if not isinstance(value, dict):
        raise ValueError("the reply is JSON but not an object")
    return value


@dataclass
class Context:
    cfg: Config
    run_dir: Path
    ledger: Ledger

    def spec(self, role: str) -> RoleSpec | list[RoleSpec] | None:
        return getattr(self.cfg.models.roles, role)

    def call(
        self,
        role: str,
        user: str,
        *,
        system: str | None = None,
        spec: RoleSpec | None = None,
        schema: dict[str, Any] | None = None,
        tag: str | None = None,
    ) -> Completion:
        """One model call as `role` (pass `spec` to pick one model of a list role such as `checker`)."""
        spec = spec or self.spec(role)
        if not isinstance(spec, RoleSpec):
            raise ValueError(f"role {role!r} is a list or unset; pass spec= explicitly")
        return llm.complete(
            spec,
            user,
            role=role,
            system=system,
            schema=schema,
            ledger=self.ledger,
            allow_fallback=role in self.cfg.models.refusal_fallback,
            tag=tag,
        )

    def ask_json(
        self,
        role: str,
        *,
        system: str | None,
        user: str,
        model: type[BaseModel] | None = None,
        spec: RoleSpec | None = None,
        tag: str | None = None,
    ) -> tuple[Any, Completion]:
        """Ask for one JSON object; validate it against `model` (or return the dict); repair once."""
        completion = self.call(role, user, system=system, spec=spec, tag=tag)
        for attempt in (1, 2):
            if completion.refusal:
                raise StageError(f"{role} refused ({completion.refusal_category or 'no category'})")
            try:
                value = parse_json_object(completion.text)
                return (model.model_validate(value) if model else value), completion
            except (ValueError, ValidationError) as exc:
                if attempt == 2:
                    wanted = model.__name__ if model else "object"
                    raise StageError(f"{role}: reply is not a valid {wanted}: {exc}") from exc
                repair = (
                    f"{user}\n\n---\nYour previous reply could not be used:\n{str(exc)[:2000]}\n\n"
                    "Reply again with only the corrected JSON object."
                )
                completion = self.call(role, repair, system=system, spec=spec, tag=tag)
        raise AssertionError("unreachable")

    def judging(self, samples: int | None = None) -> JudgeConfig:
        """The judges from the roster; `samples` overrides judge_samples (gates grade with fewer)."""
        grading = self.cfg.stages.grading.model_dump()
        if samples is not None:
            grading["judge_samples"] = samples
        return JudgeConfig.from_config(self.cfg.models.roster(), grading)
