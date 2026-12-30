"""Rules that need no learning to speak of. A model that is not clearly better has shown nothing (E7)."""

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl
from sklearn.tree import DecisionTreeClassifier

from gnnid.acquisition.tables import FEATURES
from gnnid.common.metrics import BENIGN, measure
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions, features_of, from_probabilities


class Lookup:
    """Gives every flow the most frequent class among the training flows with the same key.

    A key that training does not have gets the most frequent class of all. Between equally frequent
    classes the alphabet decides.
    """

    def __init__(self, name: str, keys: Callable[[Sequence[WindowGraph]], pl.DataFrame]) -> None:
        self.name = name
        self._keys = keys

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation, seed
        keys = self._keys(training.graphs)
        rows = keys.with_columns(found=pl.Series(training.classes))
        answer = (
            pl.col("found").mode().min(),
            (pl.col("found") != BENIGN).mean().alias("attack_score"),
        )
        self._table = rows.group_by(keys.columns).agg(*answer)
        self._otherwise = rows.select(*answer).row(0, named=True)

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        keys = self._keys(graphs)
        found = keys.join(self._table, on=keys.columns, how="left", maintain_order="left")
        found = found.with_columns(
            pl.col(name).fill_null(value) for name, value in self._otherwise.items()
        )
        return Predictions(found["found"].to_numpy().astype(str), found["attack_score"].to_numpy())


def majority_class() -> Lookup:
    def one_key(graphs: Sequence[WindowGraph]) -> pl.DataFrame:
        return pl.DataFrame({"key": np.zeros(sum(len(graph.flow_ids) for graph in graphs))})

    return Lookup("majority class", one_key)


def address_pair() -> Lookup:
    def both_addresses(graphs: Sequence[WindowGraph]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                name: pl.concat([graph.hosts.gather(graph.edges[end]) for graph in graphs])
                for end, name in enumerate(("source", "destination"))
            }
        )

    return Lookup("address pair", both_addresses)


class BestColumn:
    """A small decision tree on the one feature that ranks the attacks of the validation part best.

    Average precision decides, because it also works for an attack that training does not have.
    """

    name = "best single column"

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del seed  # with a single column there is nothing to draw
        features = features_of(training.graphs)
        best = -1.0
        for column in range(len(FEATURES)):
            tree = DecisionTreeClassifier(max_leaf_nodes=16, random_state=0)
            tree.fit(features[:, [column]], training.classes)
            found = self._predict(tree, column, validation.graphs)
            scored = measure(validation.classes, found.classes, found.attack_score, ())
            ranking = scored.average_precision.value
            if ranking is None:
                raise ValueError("choosing a column needs attacks and benign flows in validation")
            if ranking > best:
                best, self._tree, self.column = ranking, tree, column

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        return self._predict(self._tree, self.column, graphs)

    @staticmethod
    def _predict(
        tree: DecisionTreeClassifier, column: int, graphs: Sequence[WindowGraph]
    ) -> Predictions:
        return from_probabilities(
            tree.classes_, tree.predict_proba(features_of(graphs)[:, [column]])
        )
