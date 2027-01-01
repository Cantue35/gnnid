"""Rules that need no learning to speak of. A model that is not clearly better has shown nothing (E7)."""

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl
from sklearn.tree import DecisionTreeClassifier

from gnnid.acquisition.tables import FEATURES
from gnnid.common.metrics import BENIGN, measure
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions, features_of, from_probabilities


class _Table:
    """The most frequent class and the share of attacks among the training flows with each key.

    A key that training does not have gets the answer for all keys together. Between equally
    frequent classes the alphabet decides.
    """

    def __init__(self, keys: pl.DataFrame, classes: pl.Series) -> None:
        rows = keys.with_columns(found=classes)
        answer = (
            pl.col("found").mode().min(),
            (pl.col("found") != BENIGN).mean().alias("attack_score"),
        )
        self._table = rows.group_by(keys.columns).agg(*answer)
        self._otherwise = rows.select(*answer).row(0, named=True)

    def look_up(self, keys: pl.DataFrame) -> Predictions:
        found = keys.join(self._table, on=keys.columns, how="left", maintain_order="left")
        found = found.with_columns(
            pl.col(name).fill_null(value) for name, value in self._otherwise.items()
        )
        return Predictions(found["found"].to_numpy().astype(str), found["attack_score"].to_numpy())


class Lookup:
    """Gives every flow the most frequent class among the training flows with the same key."""

    def __init__(self, name: str, keys: Callable[[Sequence[WindowGraph]], pl.DataFrame]) -> None:
        self.name = name
        self._keys = keys

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation, seed
        self._table = _Table(self._keys(training.graphs), pl.Series(training.classes))

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        return self._table.look_up(self._keys(graphs))


def majority_class() -> Lookup:
    def one_key(graphs: Sequence[WindowGraph]) -> pl.DataFrame:
        return pl.DataFrame({"key": np.zeros(sum(len(graph.flow_ids) for graph in graphs))})

    return Lookup("majority class", one_key)


def _addresses(graphs: Sequence[WindowGraph]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            name: pl.concat([graph.hosts.gather(graph.edges[end]) for graph in graphs])
            for end, name in enumerate(("source", "destination"))
        }
    )


def address_pair() -> Lookup:
    return Lookup("address pair", _addresses)


class EitherEnd:
    """Looks up both addresses of a flow and believes the one with the higher share of attacks.

    Every training flow counts for its source and for its destination, so the rule still knows an
    attacker that is the receiver this time. If both shares are equal, the source decides the class.
    """

    name = "either end"

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation, seed
        flows = _addresses(training.graphs)
        ends = pl.concat([flows.select(address=end) for end in flows.columns])
        self._table = _Table(ends, pl.Series(np.tile(training.classes, 2)))

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        flows = _addresses(graphs)
        source, destination = (
            self._table.look_up(flows.select(address=end)) for end in flows.columns
        )
        return Predictions(
            np.where(
                source.attack_score >= destination.attack_score, source.classes, destination.classes
            ),
            np.maximum(source.attack_score, destination.attack_score),
        )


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
