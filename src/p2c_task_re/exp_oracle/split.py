"""The leakage View of an oracle profile, with the fixed split date of `split_before` (plan section 7).

    view = open_view(profile, TaskRef(task_id, paper_id))   # an atlas View, or a SplitView

Under the atlas harness's `dated_on_or_after_question` rule a question sees only the papers dated before
its own, so an early training question sees almost nothing. Plan section 7 (decision 8) asks instead that
the training oracle see the whole training split: every paper dated before 2025-07-01, the date
`native_tasks.SPLIT_DATE` splits the atlas-native tasks by. A profile with `split_before` gets a SplitView:
the same View, whose dated rule hides every paper dated on or after that fixed date (and the undated ones
when `leakage.undated` is `drop`) whatever the question's date. Every other rule is applied as the atlas
harness applies it, and nothing of `p2c_task_re.atlas` is changed.
"""

from __future__ import annotations

from typing import Any

from p2c_task_re.atlas.config import AtlasProfile, ProfileError
from p2c_task_re.atlas.store import AtlasStore, Paper
from p2c_task_re.atlas.view import TaskRef, View
from p2c_task_re.exp_oracle.config import OracleProfile, as_atlas_profile

__all__ = ["SplitView", "open_view"]


class SplitView(View):
    """A View whose `dated_on_or_after_question` rule hides by the fixed date `split_before` (YYYY-MM-DD,
    compared with a paper's `doi_date` as the atlas View compares them), not by the question's own date."""

    def __init__(self, store: AtlasStore, profile: AtlasProfile, task: TaskRef, *, split_before: str) -> None:
        self.split_before = split_before  # read by _dated_on_or_after, which the View's __init__ calls
        super().__init__(store, profile, task)

    def _dated_on_or_after(self, papers: list[Paper], undated: str) -> set[int]:
        hidden = {
            paper.pid
            for paper in papers
            if (paper.doi_date is None and undated == "drop")
            or (paper.doi_date is not None and paper.doi_date >= self.split_before)
        }
        self.notes.append(
            f"dated_on_or_after_question with split_before {self.split_before}: {len(hidden)} papers dated "
            f"{self.split_before} or later, or dropped as undated"
        )
        return hidden

    def describe(self) -> dict[str, Any]:
        return super().describe() | {"split_before": self.split_before}


def open_view(profile: OracleProfile, task: TaskRef) -> View:
    """The View a trial reads through: `View.open` of the profile, or a SplitView when it sets
    `split_before`. Raises ProfileError as View.open does when the index carries another index_id."""
    atlas = as_atlas_profile(profile)
    if profile.split_before is None:
        return View.open(atlas, task)
    store = AtlasStore.open(atlas.index)
    if atlas.index_id is not None and atlas.index_id != store.index_id:
        raise ProfileError(
            f"oracle profile {profile.name} pins index_id {atlas.index_id}, "
            f"but {store.path} is {store.index_id}"
        )
    return SplitView(store, atlas, task, split_before=profile.split_before)
