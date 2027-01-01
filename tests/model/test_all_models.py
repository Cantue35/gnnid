"""Rules that every model has to follow."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from gnnid.common.seeds import generator
from gnnid.model.detector import NOT_SCORED, Detector, Examples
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


def scores(model: Callable[[], Detector], given: Examples) -> np.ndarray:
    """What a model that learned from these flows says about the first kind."""
    detector = model()
    detector.fit(given, given, seed=0)
    return detector.predict(two_kinds_of_flows("dos").graphs).attack_score


MODELS = [
    majority_class,
    address_pair,
    EitherEnd,
    BestColumn,
    RandomForest,
    forest_with_host_statistics,
    forest_with_window_totals,
    GraphNetwork,
]


@pytest.mark.parametrize("model", MODELS)
def test_a_model_learns_nothing_from_flows_that_are_not_scored(
    model: Callable[[], Detector],
) -> None:
    flows = two_kinds_of_flows("dos")
    none = np.full(40, NOT_SCORED)
    in_other_windows = Examples([*flows.graphs] * 3, np.concatenate([none, flows.classes, none]))
    np.testing.assert_array_equal(scores(model, flows), scores(model, in_other_windows))


@pytest.mark.parametrize("model", [*MODELS[:-1], lambda: GraphNetwork(messages=False)])
def test_flows_that_are_not_scored_teach_nothing_in_the_window_of_others(
    model: Callable[[], Detector],
) -> None:
    """Without messages, because with them the flows of a window should influence each other."""
    flows = two_kinds_of_flows("dos")
    (graph,) = flows.graphs
    half = replace(graph, edges=graph.edges[:, :20], features=graph.features[:20])
    alone = Examples([replace(half, flow_ids=graph.flow_ids[:20])], flows.classes[:20])
    with_others = Examples([graph], np.where(np.arange(40) < 20, flows.classes, NOT_SCORED))
    np.testing.assert_allclose(*(scores(model, given) for given in (alone, with_others)), rtol=1e-3)


@pytest.mark.parametrize("model", MODELS)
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
