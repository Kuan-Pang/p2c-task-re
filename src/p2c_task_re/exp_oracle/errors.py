"""The two ways an oracle trial ends without a gradable answer. harbor_job's error policy neither retries
nor grades either of them, so neither counts as a zero."""

from __future__ import annotations

__all__ = ["OracleHarnessError", "OracleTimeLimit"]


class OracleHarnessError(RuntimeError):
    """The harness failed, not the model: a bad profile or index, a leakage rule that cannot be applied, an
    answer that could not be written or uploaded, or an observation that would have shown a row of the
    question's own paper (the audit fault; the observation is never sent)."""


class OracleTimeLimit(RuntimeError):
    """The trial's time was over before its answer was handed in: the last model call did not end in the
    time it had, or the whole episode outran the profile's deadline."""
