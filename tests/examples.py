"""Input for models: small graphs written by hand, and the parts of a synthetic recording."""

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
import polars as pl

from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import FEATURES
from gnnid.graph.host_statistics import HOST_STATISTICS, WINDOW_TOTALS
from gnnid.graph.split import assign_parts, split_known_attacks
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import WindowGraph, prepare
from gnnid.model.detector import Examples, with_classes


def examples(flows: Sequence[tuple[str, str, str]], features: np.ndarray | None = None) -> Examples:
    """One window with a flow for each source, destination and class."""
    hosts = sorted({host for source, destination, _ in flows for host in (source, destination)})
    ends = [(hosts.index(source), hosts.index(destination)) for source, destination, _ in flows]
    graph = WindowGraph(
        window=0,
        hosts=pl.Series(hosts),
        flow_ids=pl.Series([f"small:{i}" for i in range(len(flows))]),
        edges=np.array(ends).T,
        features=np.zeros((len(flows), len(FEATURES))) if features is None else features,
        host_statistics=np.zeros((len(hosts), len(HOST_STATISTICS))),
        window_totals=np.zeros(len(WINDOW_TOTALS)),
    )
    return Examples([graph], np.array([attack_class for _, _, attack_class in flows]))


@lru_cache(maxsize=2)
def synthetic_parts(*, outside_attacker: bool = False) -> Mapping[Part, Examples]:
    data = SyntheticFlows(seed=0, outside_attacker=outside_attacker).load()
    graphs = prepare(data.flows, assign_parts(data, split_known_attacks(data))).graphs
    return {part: with_classes(graphs[part], data.labels) for part in Part}
