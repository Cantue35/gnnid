"""The file that fixes which windows belong to training, validation and test."""

import hashlib
from enum import StrEnum
from itertools import pairwise
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from gnnid.acquisition.tables import SourceFile

# Raise this when the same data and settings would give another split.
VERSION = 4


class Part(StrEnum):
    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


class Segment(BaseModel):
    """Consecutive windows of one block that belong to one part. Both ends are included.

    A segment that lost its only window has `last_window = first_window - 1`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    block: int
    part: Part
    first_window: int
    last_window: int


Counts = dict[Part, dict[str, int]]


class SplitManifest(BaseModel):
    """A split, and everything needed to notice that it was applied to other data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: int
    files: tuple[SourceFile, ...]
    window_seconds: int
    segments: tuple[Segment, ...]
    # The part of each attack class that is held out. Windows in which it has flows that are not
    # scored leave the other parts.
    held_out: dict[str, Part]
    windows_left_out: dict[Part, int]
    # Flows per part and attack class. Only the second count is of flows that are not scored.
    kept: Counts
    kept_not_scored: Counts
    dropped_in_empty_windows: Counts
    dropped_in_windows_left_out: Counts
    dropped_still_running: Counts
    exact_duplicates_removed: int
    test_flows_with_near_duplicate_in_training: int
    campaigns_not_tested: tuple[str, ...]
    placement_sha256: str  # of where every flow went

    @model_validator(mode="after")
    def _segments_are_apart_and_in_order(self) -> Self:
        if any(segment.last_window < segment.first_window - 1 for segment in self.segments):
            raise ValueError("a segment ends before it starts")
        order = list(Part)
        for earlier, later in pairwise(self.segments):
            empty_windows = later.first_window - earlier.last_window - 1
            if empty_windows < (earlier.part != later.part):
                raise ValueError(f"no empty window between {earlier} and {later}")
            same_block = earlier.block == later.block
            if same_block and order.index(earlier.part) >= order.index(later.part):
                raise ValueError(f"parts are out of order in block {earlier.block}")
        return self

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()
