import numpy as np
import pytest

from gnnid.common.metrics import measure
from gnnid.common.seeds import generator
from gnnid.graph.split_manifest import Part
from gnnid.model.random_forest import RandomForest
from tests.examples import examples, synthetic_parts


@pytest.mark.tc("TC-07")
def test_the_forest_finds_floods_but_not_scans() -> None:
    parts = synthetic_parts()
    forest = RandomForest()
    forest.fit(parts[Part.TRAINING], parts[Part.VALIDATION], seed=0)
    test = parts[Part.TEST]
    found = forest.predict(test.graphs)
    per_class = measure(test.classes, found.classes, found.attack_score, ()).per_class
    assert (per_class["dos"].recall.value or 0) > 0.95
    assert (per_class["brute_force"].recall.value or 0) > 0.95
    # A single flow of a scan looks like normal traffic. Only its neighbours give it away.
    assert (per_class["reconnaissance"].recall.value or 0) < 0.05


def test_the_seed_decides_every_score() -> None:
    parts = synthetic_parts()
    scores = []
    for seed in (0, 0, 1):
        forest = RandomForest()
        forest.fit(parts[Part.TRAINING], parts[Part.VALIDATION], seed=seed)
        scores.append(forest.predict(parts[Part.TEST].graphs).attack_score)
    np.testing.assert_array_equal(scores[0], scores[1])
    assert (scores[0] != scores[2]).any()


def test_scores_repeat_exactly_when_equal_flows_have_different_classes() -> None:
    rng = generator(0, "equal flows")
    classes = rng.choice(["benign", "dos", "botnet"], 5_000)
    features = rng.integers(0, 3, (5_000, 5)).astype(float)
    flows = examples([("a", "b", str(name)) for name in classes], features)
    forest = RandomForest()
    forest.fit(flows, flows, seed=0)
    first, *others = [forest.predict(flows.graphs).attack_score for _ in range(6)]
    for other in others:
        np.testing.assert_array_equal(first, other)
