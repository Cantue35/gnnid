from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from gnnid.common.metrics import measure
from gnnid.common.seeds import generator
from gnnid.graph.split_manifest import Part
from gnnid.model.detector import Examples
from gnnid.model.random_forest import (
    RandomForest,
    forest_with_host_statistics,
    forest_with_window_totals,
)
from tests.examples import examples, synthetic_parts


@pytest.mark.parametrize(
    ("make_forest", "finds_scans"),
    [
        (RandomForest, False),
        (forest_with_window_totals, False),
        (forest_with_host_statistics, True),
    ],
)
def test_every_forest_finds_floods_but_scans_need_the_hosts(
    make_forest: Callable[[], RandomForest], *, finds_scans: bool
) -> None:
    parts = synthetic_parts()
    forest = make_forest()
    forest.fit(parts[Part.TRAINING], parts[Part.VALIDATION], seed=0)
    test = parts[Part.TEST]
    found = forest.predict(test.graphs)
    per_class = measure(test.classes, found.classes, found.attack_score, ()).per_class
    assert (per_class["dos"].recall.value or 0) > 0.95
    assert (per_class["brute_force"].recall.value or 0) > 0.95
    # A single flow of a scan looks like normal traffic. Only what its host does gives it away.
    scans = per_class["reconnaissance"].recall.value or 0
    assert scans > 0.95 if finds_scans else scans < 0.05


@pytest.mark.parametrize(
    ("make_forest", "sees"),
    [
        (RandomForest, {"feature"}),
        (forest_with_host_statistics, {"feature", "source", "destination"}),
        (forest_with_window_totals, {"feature", "window"}),
    ],
)
def test_every_forest_sees_its_own_inputs_and_no_others(
    make_forest: Callable[[], RandomForest], sees: set[str]
) -> None:
    (quiet,) = examples([("a", "b", "benign")] * 20).graphs
    other = {  # the same window, with other numbers in one place. Host 0 is the source.
        "feature": replace(quiet, features=quiet.features + 1),
        "source": replace(quiet, host_statistics=quiet.host_statistics + [[1], [0]]),
        "destination": replace(quiet, host_statistics=quiet.host_statistics + [[0], [1]]),
        "window": replace(quiet, window_totals=quiet.window_totals + 1),
    }
    truth = np.repeat(["benign", "dos"], 20)
    for place, window in other.items():
        forest = make_forest()
        both = Examples([quiet, window], truth)
        forest.fit(both, both, seed=0)
        found = forest.predict(both.graphs).classes
        assert (found == truth).all() == (place in sees), place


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
