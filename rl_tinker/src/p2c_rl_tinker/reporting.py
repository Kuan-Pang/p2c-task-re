"""W&B chart history for the local training and evaluation entry points."""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from unittest.mock import patch

from tinker_cookbook.utils import ml_log

from p2c_rl_tinker.rollout_metrics import summarize_rollouts

CHECKPOINT_STEP = "checkpoint_step"
logger = logging.getLogger(__name__)


def define_charts(run, *sections: str) -> None:
    run.define_metric(CHECKPOINT_STEP)
    for section in sections:
        run.define_metric(f"{section}/*", step_metric=CHECKPOINT_STEP, step_sync=False)


def judge_summary(folder: Path) -> dict:
    totals = {}
    for dirname, section in (("grades", "judge"), ("grades_heldout", "judge_heldout")):
        path = folder / dirname / "judge_spend.json"
        if path.is_file():
            totals.update({f"{section}/{k}": v for k, v in json.loads(path.read_text()).items()})
    return totals


def chart_metrics(folder: Path, step: int, metrics: dict) -> dict:
    """Augment the cookbook's existing step row after it has written all rollout records to disk."""
    charts = {CHECKPOINT_STEP: step}
    if "progress/batch" in metrics and "kl_pre_post_v2" in metrics:
        charts["train/post_update_kl"] = metrics["kl_pre_post_v2"]
    iteration = folder / f"iteration_{step:06d}"
    for section, stem, active in (
        ("train", "train", "progress/batch" in metrics),
        ("eval", "eval_test", any(key.startswith("test/") for key in metrics)),
    ):
        path = iteration / f"{stem}_rollout_summaries.jsonl"
        if active and path.is_file():
            with path.open() as src:
                scores = summarize_rollouts(json.loads(line) for line in src if line.strip())
            charts.update({f"{section}/{name}": value for name, value in scores.items()})

    spend = judge_summary(folder)
    if spend:
        charts["cost/judge_usd"] = spend.get("judge/usd", 0) + spend.get("judge_heldout/usd", 0)
    return charts


class ChartWandbLogger(ml_log.WandbLogger):
    """Add chart values to the cookbook's own row, preserving its commit order and raw metrics."""

    def __init__(self, *, log_dir, run_record, **kwargs):
        self.folder = Path(log_dir)
        identity_path = self.folder / "p2c_wandb_run.json"
        cookbook_identity = self.folder / "wandb_run.json"
        if identity_path.exists() and not cookbook_identity.exists():
            old = json.loads(identity_path.read_text())
            if all(old.get(key) for key in ("project", "entity", "id")):
                cookbook_identity.write_text(json.dumps(old) + "\n")
        super().__init__(log_dir=log_dir, **kwargs)
        define_charts(self.run, "train", "eval", "cost")
        self.run.config.update({"p2c": run_record}, allow_val_change=True)
        online = self.run.settings.mode == "online"
        identity = {"id": self.run.id, "entity": self.run.entity, "project": self.run.project}
        if online:
            cookbook_identity.write_text(json.dumps(identity) + "\n")
        identity_path.write_text(json.dumps(identity | {"url": self.run.url if online else None}) + "\n")

    def log_metrics(self, metrics, step=None):
        if step is not None:
            try:
                metrics = metrics | chart_metrics(self.folder, step, metrics)
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                logger.exception("Could not read chart values for checkpoint %s", step)
        super().log_metrics(metrics, step)

    def close(self):
        try:
            self.run.summary.update(judge_summary(self.folder))
        except (OSError, ValueError, TypeError):
            logger.exception("Could not read final judge totals")
        finally:
            super().close()


def training_charts(run_record):
    # The pinned cookbook constructs this logger internally and has no logger argument on train.main.
    # Scope the replacement to the one CLI training invocation; all other logging sinks are unchanged.
    return patch.object(ml_log, "WandbLogger", partial(ChartWandbLogger, run_record=run_record))


def checkpoint_for_eval(folder: Path, model_path: str | None, explicit: int | None) -> int | None:
    """Resolve the exact evaluated weights, including named 'final' snapshots and the base model."""
    step = 0 if model_path is None else None
    checkpoints = folder / "checkpoints.jsonl"
    if model_path is not None and checkpoints.is_file():
        with checkpoints.open() as src:
            for line in src:
                record = json.loads(line)
                if record.get("sampler_path") == model_path:
                    step = int(record["batch"])
    if explicit is not None:
        if explicit < 0 or (step is not None and step != explicit):
            raise ValueError(f"checkpoint_step={explicit} is inconsistent with checkpoint {step}")
        return explicit
    return step
