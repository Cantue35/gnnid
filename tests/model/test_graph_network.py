from functools import lru_cache

import numpy as np
import polars as pl
import pytest

from gnnid.common.metrics import measure
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples
from gnnid.model.graph_network import GraphNetwork
from tests.examples import synthetic_parts


@lru_cache
def trained(*, messages: bool = True) -> GraphNetwork:
    network = GraphNetwork(messages=messages)
    network.fit(synthetic_parts()[Part.TRAINING], synthetic_parts()[Part.VALIDATION], seed=0)
    return network


def found_scans(network: GraphNetwork) -> float:
    test = synthetic_parts()[Part.TEST]
    found = network.predict(test.graphs)
    recall = measure(test.classes, found.classes, found.attack_score, ()).per_class
    return recall["reconnaissance"].recall.value or 0


@pytest.mark.tc("TC-08")
def test_only_messages_between_hosts_reveal_a_scan() -> None:
    """Proves that messages arrive. It says nothing about which network is good on real traffic."""
    assert found_scans(trained()) > 0.8
    assert found_scans(trained(messages=False)) < 0.1


def test_the_seed_decides_every_score() -> None:
    parts = synthetic_parts()
    few = Examples(parts[Part.TRAINING].graphs[:20], parts[Part.TRAINING].classes)
    few = Examples(few.graphs, few.classes[: sum(len(graph.flow_ids) for graph in few.graphs)])
    scores = []
    for seed in (0, 0, 1):
        network = GraphNetwork()
        network.fit(few, few, seed=seed)
        scores.append(network.predict(few.graphs).attack_score)
    np.testing.assert_array_equal(scores[0], scores[1])
    assert (scores[0] != scores[2]).any()


@pytest.mark.tc("TC-09")
def test_other_names_and_numbers_for_the_hosts_change_no_score() -> None:
    graphs = synthetic_parts()[Part.TEST].graphs
    renamed = [_renumbered(graph) for graph in graphs]
    before, after = trained().predict(graphs), trained().predict(renamed)
    np.testing.assert_allclose(before.attack_score, after.attack_score, atol=1e-5)
    np.testing.assert_array_equal(before.classes, after.classes)


def _renumbered(graph: WindowGraph) -> WindowGraph:
    """The same window with its hosts numbered the other way round, and other addresses."""
    last = len(graph.hosts) - 1
    return WindowGraph(
        window=graph.window,
        hosts=pl.Series([f"host {last - i}" for i in range(last + 1)]),
        flow_ids=graph.flow_ids,
        edges=last - graph.edges,
        features=graph.features,
    )


def test_a_window_does_not_influence_another() -> None:
    graphs = synthetic_parts()[Part.TEST].graphs
    together = trained().predict(graphs).attack_score
    alone = [trained().predict([graph]).attack_score for graph in graphs[:5]]
    np.testing.assert_array_equal(np.concatenate(alone), together[: sum(map(len, alone))])
