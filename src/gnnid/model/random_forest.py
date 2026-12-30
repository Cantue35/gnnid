"""Trees that see the features of a flow and nothing around it (variant a of the protocol)."""

from collections.abc import Sequence

from sklearn.ensemble import RandomForestClassifier

from gnnid.common.seeds import generator
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions, features_of, from_probabilities


class RandomForest:
    name = "random forest"

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation  # nothing is tuned yet
        self._forest = RandomForestClassifier(
            n_estimators=100,
            random_state=int(generator(seed, "random forest").integers(2**31)),
            n_jobs=-1,
        )
        self._forest.fit(features_of(training.graphs), training.classes)
        # Threads add up the trees in any order. Where equal flows have different classes, that
        # changes the last digits of a score.
        self._forest.set_params(n_jobs=1)

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        return from_probabilities(
            self._forest.classes_, self._forest.predict_proba(features_of(graphs))
        )
