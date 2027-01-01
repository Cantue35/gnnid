"""What every model has in common. A model with a graph and one without get exactly the same input."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from gnnid.common.metrics import BENIGN
from gnnid.graph.window_graphs import WindowGraph

NOT_SCORED = "not scored"


@dataclass(frozen=True)
class Examples:
    """Graphs with the true class of each flow, in the order of the graphs and of their edges.

    A flow that is not scored has the class NOT_SCORED here. It belongs to the graph, but nothing may
    be learned from it, chosen with it or measured on it.
    """

    graphs: Sequence[WindowGraph]
    classes: np.ndarray

    @property
    def is_scored(self) -> np.ndarray:
        return self.classes != NOT_SCORED


@dataclass(frozen=True)
class Predictions:
    """One class and one attack score per flow. The higher the score, the more likely an attack."""

    classes: np.ndarray
    attack_score: np.ndarray


class Detector(Protocol):
    name: str

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        """Learn from the training part. The validation part may only decide settings."""
        ...

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions: ...


def with_classes(graphs: Sequence[WindowGraph], labels: pl.DataFrame) -> Examples:
    """Look up the true classes, which the graphs themselves never contain."""
    flow_ids = pl.concat([graph.flow_ids for graph in graphs])
    attack_class = pl.col("attack_class").cast(pl.String)
    found = pl.DataFrame({"flow_id": flow_ids}).join(
        labels.select(
            "flow_id", pl.when("is_scored").then(attack_class).otherwise(pl.lit(NOT_SCORED))
        ),
        on="flow_id",
        how="left",
        maintain_order="left",
    )
    if found["attack_class"].has_nulls():
        raise ValueError("a flow has no label")
    return Examples(graphs, found["attack_class"].to_numpy().astype(str))


def features_of(graphs: Sequence[WindowGraph]) -> np.ndarray:
    return np.concatenate([graph.features for graph in graphs])


def from_probabilities(classes: ArrayLike, probabilities: ArrayLike) -> Predictions:
    """The most likely class, and the probability of all attack classes together."""
    classes, probabilities = np.asarray(classes), np.asarray(probabilities)
    return Predictions(
        classes=classes[probabilities.argmax(axis=1)],
        attack_score=probabilities[:, classes != BENIGN].sum(axis=1),
    )
