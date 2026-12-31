"""Rules that every model has to follow."""

from collections.abc import Callable

import numpy as np
import pytest

from gnnid.common.seeds import generator
from gnnid.model.detector import Detector, Examples
from gnnid.model.graph_network import GraphNetwork
from gnnid.model.lookup import BestColumn, address_pair, majority_class
from gnnid.model.random_forest import RandomForest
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
    "model", [majority_class, address_pair, BestColumn, RandomForest, GraphNetwork]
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


@pytest.mark.parametrize(
    "model",
    [majority_class, address_pair, BestColumn, RandomForest, lambda: GraphNetwork(messages=False)],
)
def test_every_flow_counts_the_same_in_a_quiet_and_in_a_busy_window(
    model: Callable[[], Detector],
) -> None:
    """All flows look alike, so the best answer is the share of attacks among them: 80 in 1,000."""
    quiet = examples([("client", "server", "dos")])
    busy = examples([("client", "server", "benign")] * 115)
    windows = [quiet] * 80 + [busy] * 8
    training = Examples(
        [window.graphs[0] for window in windows],
        np.concatenate([window.classes for window in windows]),
    )
    detector = model()
    detector.fit(training, training, seed=0)
    assert detector.predict(quiet.graphs).attack_score[0] == pytest.approx(0.08, abs=0.03)
