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
        deviation = values.std(axis=0)
        # A feature that never changes says nothing. Dividing by 1 leaves it at 0.
        return cls(mean=values.mean(axis=0), deviation=np.where(deviation == 0, 1, deviation))

    def transform(self, flows: pl.DataFrame) -> np.ndarray:
        """One row per flow and one column per feature, in the order of FEATURES."""
        return ((_logarithm(flows) - self.mean) / self.deviation).astype(np.float32)


def _logarithm(flows: pl.DataFrame) -> np.ndarray:
    return np.log1p(flows.select(*FEATURES).to_numpy().astype(np.float64))
