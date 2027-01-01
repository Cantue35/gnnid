"""Trees that see each flow alone, or also what happens around it (variants a, b and f).

Variant b has the statistics of the two hosts, but not yet those of a second step in the graph.
"""

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from gnnid.common.seeds import generator
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions, features_of, from_probabilities


class RandomForest:
    """`inputs` makes the columns that the trees see, one row per flow."""

    def __init__(
        self,
        name: str = "random forest",
        inputs: Callable[[Sequence[WindowGraph]], np.ndarray] = features_of,
    ) -> None:
        self.name = name
        self._inputs = inputs

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation  # nothing is tuned yet
        self._forest = RandomForestClassifier(
            n_estimators=100,
            random_state=int(generator(seed, "random forest").integers(2**31)),
            n_jobs=-1,
        )
        scored = training.is_scored
        self._forest.fit(self._inputs(training.graphs)[scored], training.classes[scored])
        # Threads add up the trees in any order. Where equal flows have different classes, that
        # changes the last digits of a score.
        self._forest.set_params(n_jobs=1)

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        return from_probabilities(
            self._forest.classes_, self._forest.predict_proba(self._inputs(graphs))
        )


def forest_with_host_statistics() -> RandomForest:
    def of_both_hosts(graphs: Sequence[WindowGraph]) -> np.ndarray:
        around = [
            np.hstack([graph.host_statistics[end] for end in graph.edges]) for graph in graphs
        ]
        return np.hstack([features_of(graphs), np.concatenate(around)])

    return RandomForest("random forest with host statistics", of_both_hosts)


def forest_with_window_totals() -> RandomForest:
    def of_the_window(graphs: Sequence[WindowGraph]) -> np.ndarray:
        around = [np.tile(graph.window_totals, (len(graph.flow_ids), 1)) for graph in graphs]
        return np.hstack([features_of(graphs), np.concatenate(around)])

    return RandomForest("random forest with window totals", of_the_window)
