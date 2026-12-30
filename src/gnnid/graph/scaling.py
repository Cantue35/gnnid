"""Brings all features to a similar size."""

from dataclasses import dataclass
from typing import Self

import numpy as np
import polars as pl

from gnnid.acquisition.tables import FEATURES


@dataclass(frozen=True)
class Scaler:
    """Takes the logarithm of each feature, then subtracts its mean and divides by its deviation.

    Packets, bytes and durations differ by factors of a million, so without the logarithm a few huge
    flows would decide everything.
    """

    mean: np.ndarray
    deviation: np.ndarray

    @classmethod
    def fit(cls, training_flows: pl.DataFrame) -> Self:
        values = _logarithm(training_flows)
        # A feature that never changes has to become 0. Its computed deviation is often about 1e-16
        # instead of 0, and dividing by that would turn a small change in the test into billions.
        constant = values.min(axis=0) == values.max(axis=0)
        return cls(
            mean=np.where(constant, values[0], values.mean(axis=0)),
            deviation=np.where(constant, 1, values.std(axis=0)),
        )

    def transform(self, flows: pl.DataFrame) -> np.ndarray:
        """One row per flow and one column per feature, in the order of FEATURES."""
        return ((_logarithm(flows) - self.mean) / self.deviation).astype(np.float32)


def _logarithm(flows: pl.DataFrame) -> np.ndarray:
    return np.log1p(flows.select(*FEATURES).to_numpy().astype(np.float64))
