"""Rules that every model has to follow."""

from collections.abc import Callable

import numpy as np
import pytest

from gnnid.common.seeds import generator
from gnnid.model.detector import Detector, Examples
from gnnid.model.graph_network import GraphNetwork
from gnnid.model.lookup import BestColumn, EitherEnd, address_pair, majority_class
from gnnid.model.random_forest import (
    RandomForest,
    forest_with_host_statistics,
    forest_with_window_totals,
)
from tests.examples import examples


def two_kinds_of_flows(attack_class: str) -> Examples:
    """Forty flows. The attacks differ from the benign flows in every feature, with some noise."""
    is_attack = np.arange(40) % 2 == 1
    noise = generator(0, "noise").normal(0, 0.1, (40, 5))
    classes = np.where(is_attack, attack_class, "benign")
    flows = [
        ("a", "b" if attack else "c", str(name))
        for attack, name in zip(is_attack, classes, strict=True)
    ]
    return examples(flows, is_attack[:, None] + noise)


@pytest.mark.parametrize(
    "model",
    [
        majority_class,
        address_pair,
        EitherEnd,
        BestColumn,
        RandomForest,
        forest_with_host_statistics,
        forest_with_window_totals,
        GraphNetwork,
    ],
)
def test_a_model_learns_nothing_from_the_labels_of_the_validation_part(
    model: Callable[[], Detector],
) -> None:
    training = two_kinds_of_flows("dos")
    found = []
    for attack_class in ("dos", "botnet"):
        detector = model()
        detector.fit(training, two_kinds_of_flows(attack_class), seed=0)
        found.append(detector.predict(training.graphs))
    assert set(found[1].classes) <= {"benign", "dos"}
    np.testing.assert_array_equal(found[0].classes, found[1].classes)
    np.testing.assert_array_equal(found[0].attack_score, found[1].attack_score)
