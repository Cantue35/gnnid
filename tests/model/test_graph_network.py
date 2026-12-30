from functools import lru_cache

import numpy as np
import polars as pl
import torch

from gnnid.common.metrics import measure
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples
from gnnid.model.graph_network import GraphNetwork
from tests.examples import examples, synthetic_parts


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


def test_only_messages_between_hosts_reveal_a_scan() -> None:
    """Proves that messages arrive. It says nothing about which network is good on real traffic."""
    assert found_scans(trained()) > 0.8
    assert found_scans(trained(messages=False)) < 0.1


def test_a_host_counts_its_flows() -> None:
    """Equal flows to 2 and to 20 servers have the same average, but not the same sum."""
    few, many = (
        examples([("client", f"server {i}", "?") for i in range(servers)]).graphs
        for servers in (2, 20)
    )
    difference = trained().predict(few).attack_score[0] - trained().predict(many).attack_score[0]
    assert abs(difference) > 0.01


def test_the_seed_decides_every_score() -> None:
    training = synthetic_parts()[Part.TRAINING]
    graphs = training.graphs[:20]
    few = Examples(graphs, training.classes[: sum(len(graph.flow_ids) for graph in graphs)])
    scores = []
    for seed in (0, 0, 1):
        torch.rand(1)  # other code may draw random numbers in between
        network = GraphNetwork()
        network.fit(few, few, seed=seed)
        scores.append(network.predict(few.graphs).attack_score)
    np.testing.assert_array_equal(scores[0], scores[1])
    assert (scores[0] != scores[2]).any()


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
