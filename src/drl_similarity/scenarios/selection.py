"""Curated frame selection: a handful of representative frames per scenario case.

Stored as ``<scenario data dir>/selection.yaml``. Each pick names a recorded
episode and a 0-based step in it, with an optional label for display.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from pydantic import BaseModel, ConfigDict, Field

from drl_similarity.scenarios.schema import utc_now


class FramePick(BaseModel):
    """One selected frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode: str = Field(min_length=1)
    step: int = Field(ge=0)
    label: str = Field(default="", max_length=80)

    @property
    def location(self) -> tuple[str, int]:
        return self.episode, self.step

    @property
    def title(self) -> str:
        return self.label or f"Step {self.step:04d}"


class FrameSelection(BaseModel):
    """Selected frames per case, in pick order."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    dataset_id: str
    frames_per_case: int = Field(ge=1)
    updated_at: str | None = None
    cases: dict[str, list[FramePick]] = Field(default_factory=dict)

    def picks(self, case: str) -> list[FramePick]:
        return list(self.cases.get(case, []))

    def is_complete(self, labels: tuple[str, ...]) -> bool:
        return all(len(self.picks(label)) == self.frames_per_case for label in labels)

    def toggle(self, case: str, frame: FramePick) -> FrameSelection:
        """Add or remove a frame; adding is a no-op when the case is full."""
        picks = self.picks(case)
        if any(pick.location == frame.location for pick in picks):
            picks = [pick for pick in picks if pick.location != frame.location]
        elif len(picks) < self.frames_per_case:
            picks.append(frame)
        return self.model_copy(update={"cases": {**self.cases, case: picks}})

    def rename(self, case: str, frame: FramePick, label: str) -> FrameSelection:
        picks = [
            pick.model_copy(update={"label": label.strip()})
            if pick.location == frame.location
            else pick
            for pick in self.picks(case)
        ]
        return self.model_copy(update={"cases": {**self.cases, case: picks}})


def read_selection(path: Path, *, dataset_id: str, frames_per_case: int) -> FrameSelection:
    """Load the selection file, or an empty selection when none exists yet."""
    if not path.exists():
        return FrameSelection(dataset_id=dataset_id, frames_per_case=frames_per_case)
    return FrameSelection.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def write_selection(path: Path, selection: FrameSelection) -> FrameSelection:
    saved = selection.model_copy(update={"updated_at": utc_now()})
    payload = yaml.safe_dump(saved.model_dump(mode="json"), sort_keys=False)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return saved
