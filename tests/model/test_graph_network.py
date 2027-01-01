from dataclasses import replace
from functools import lru_cache

import numpy as np
import polars as pl
import torch

from gnnid.common.metrics import measure
from gnnid.common.seeds import generator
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


def test_a_host_counts_the_flows_it_sends_and_those_it_receives() -> None:
    """Equal flows to 2 and to 20 servers have the same average, but not the same sum."""
    for ends in (("client", "server {}"), ("client {}", "server")):
        few, many = (
            examples([(ends[0].format(i), ends[1].format(i), "?") for i in range(hosts)]).graphs
            for hosts in (2, 20)
        )
        scores = [trained().predict(graphs).attack_score[0] for graphs in (few, many)]
        assert not np.isclose(*scores, rtol=0.1, atol=0)


def test_a_flow_is_judged_by_the_other_flows_of_its_host() -> None:
    flows = [("client", "server 1", "?"), ("client", "server 2", "?")]
    features = np.zeros((2, 5))
    before = trained().predict(examples(flows, features.copy()).graphs).attack_score[0]
    features[1] = 3
    after = trained().predict(examples(flows, features).graphs).attack_score[0]
    assert not np.isclose(before, after, rtol=0.1, atol=0)


def test_training_never_mixes_the_hosts_of_two_windows() -> None:
    """Only the number of flows in the same window tells the two classes apart."""
    quiet = examples([("client", "server", "benign")])
    busy = examples([("client", "server", "dos")] * 5)
    windows = [quiet, busy] * 40
    together = Examples(
        [window.graphs[0] for window in windows],
        np.concatenate([window.classes for window in windows]),
    )
    network = GraphNetwork()
    network.fit(together, together, seed=0)
    assert network.predict(quiet.graphs).classes.tolist() == ["benign"]
    assert network.predict(busy.graphs).classes.tolist() == ["dos"] * 5


def test_a_flood_larger_than_those_in_training_is_still_an_attack() -> None:
    test = synthetic_parts()[Part.TEST]
    ends = np.cumsum([len(graph.flow_ids) for graph in test.graphs])
    for graph, classes in zip(test.graphs, np.split(test.classes, ends[:-1]), strict=True):
        flood = np.flatnonzero(classes == "dos")
        if len(flood) == 0:
            continue
        rows = np.concatenate([np.arange(len(classes)), np.repeat(flood, 50)])
        larger = replace(graph, edges=graph.edges[:, rows], features=graph.features[rows])
        assert (trained().predict([larger]).classes[len(classes) :] == "dos").mean() > 0.95


def test_the_seed_alone_decides_every_score() -> None:
    rng = generator(0, "one large window")
    # Above about 1,000 flows, PyTorch uses several threads.
    flows = [
        (f"host {source}", f"host {destination}", attack_class)
        for source, destination, attack_class in zip(
            rng.integers(0, 40, 3_000),
            rng.integers(0, 40, 3_000),
            rng.choice(["benign", "dos"], 3_000),
            strict=True,
        )
    ]
    large = examples(flows, rng.normal(size=(3_000, 5)))
    scores = []
    for seed in (0, 0, 0, 1):
        torch.rand(1)  # other code may draw random numbers in between
        state = torch.get_rng_state()
        network = GraphNetwork()
        network.fit(large, large, seed=seed)
        scores.append(network.predict(large.graphs).attack_score)
        assert torch.equal(torch.get_rng_state(), state)
    np.testing.assert_array_equal(scores[0], scores[1])
    np.testing.assert_array_equal(scores[0], scores[2])
    assert (scores[0] != scores[3]).any()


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
        host_statistics=graph.host_statistics[::-1],
        window_totals=graph.window_totals,
    )


def test_a_window_does_not_influence_another() -> None:
    graphs = synthetic_parts()[Part.TEST].graphs
    together = trained().predict(graphs).attack_score
    alone = [trained().predict([graph]).attack_score for graph in graphs[:5]]
    np.testing.assert_array_equal(np.concatenate(alone), together[: sum(map(len, alone))])
