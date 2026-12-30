"""The file that fixes which windows belong to training, validation and test."""

import hashlib
from enum import StrEnum
from itertools import pairwise
from typing import Self

import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from gnnid.acquisition.tables import SourceFile

# Raise this when the same data and settings would give another split.
VERSION = 1


class Part(StrEnum):
    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


class Segment(BaseModel):
    """Consecutive windows of one block that belong to one part. Both ends are included."""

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
    # Flows per part and attack class.
    kept: Counts
    dropped_in_empty_windows: Counts
    dropped_still_running: Counts
    exact_duplicates_removed: int
    test_flows_with_near_duplicate_in_training: int
    campaigns_not_tested: tuple[str, ...]
    flow_ids_sha256: dict[Part, str]

    @model_validator(mode="after")
    def _segments_are_apart_and_in_order(self) -> Self:
        order = list(Part)
        for earlier, later in pairwise(self.segments):
            empty_windows = later.first_window - earlier.last_window - 1
            if empty_windows < (earlier.part != later.part):
                raise ValueError(f"no empty window between {earlier} and {later}")
            if earlier.block == later.block and order.index(earlier.part) >= order.index(
                later.part
            ):
                raise ValueError(f"parts are out of order in block {earlier.block}")
        return self

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


def hash_flow_ids(flow_ids: pl.Series) -> str:
    """A hash that does not depend on the order of the ids."""
    return hashlib.sha256(flow_ids.sort().str.join("\n").item().encode("utf-8")).hexdigest()
