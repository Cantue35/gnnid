"""Builds one graph per window: hosts are nodes, flows are edges."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from gnnid.acquisition.tables import FEATURES, check_flows
from gnnid.graph.host_statistics import (
    HOST_STATISTICS,
    WINDOW_TOTALS,
    host_statistics,
    window_totals,
)
from gnnid.graph.scaling import Scaler
from gnnid.graph.split_manifest import Part


@dataclass(frozen=True)
class WindowGraph:
    """The flows that start in one window, in order of time.

    Hosts are numbered from 0 inside the window, in the order in which they appear. So neither an
    address nor another window has any influence on the numbers.
    """

    window: int
    hosts: pl.Series  # the address of each node, only to show results
    flow_ids: pl.Series
    edges: np.ndarray  # one column per flow: number of the source and of the destination
    features: np.ndarray  # one row per flow
    host_statistics: np.ndarray  # one row per host, in the order of HOST_STATISTICS, not scaled
    window_totals: np.ndarray  # one number for each of WINDOW_TOTALS, not scaled


@dataclass(frozen=True)
class PreparedFlows:
    """What every model gets to see, and the scaler that was fitted on the training flows."""

    scaler: Scaler
    graphs: Mapping[Part, tuple[WindowGraph, ...]]


def prepare(flows: pl.DataFrame, split: pl.DataFrame) -> PreparedFlows:
    """Scale the flows and build the graphs of each part on its own."""
    check_flows(flows)  # also refuses a table with labels in it
    rows = (
        flows.select("flow_id", "start_us", "src_addr", "dst_addr", "dst_port", *FEATURES)
        .join(split.select("flow_id", "window", "part"), on="flow_id", validate="1:1")
        .sort("start_us", "flow_id")
    )
    if len(rows) != len(split) or not rows["window"].is_sorted():
        raise ValueError("the split was made from other flows")
    by_part = {part: rows.filter(pl.col("part") == part) for part in Part}
    if by_part[Part.TRAINING].is_empty():
        raise ValueError("the split has no training flows")
    scaler = Scaler.fit(by_part[Part.TRAINING])
    graphs = {part: tuple(_graphs(of_part, scaler)) for part, of_part in by_part.items()}
    return PreparedFlows(scaler, graphs)


def _graphs(rows: pl.DataFrame, scaler: Scaler) -> Iterator[WindowGraph]:
    hosts = _number_hosts(rows)
    numbers = hosts.select("window", "host", "number")
    rows = rows.join(
        numbers.rename({"host": "src_addr", "number": "src"}),
        on=["window", "src_addr"],
        maintain_order="left",
    ).join(
        numbers.rename({"host": "dst_addr", "number": "dst"}),
        on=["window", "dst_addr"],
        maintain_order="left",
    )
    edges = rows.select("src", "dst").to_numpy().T
    features = scaler.transform(rows)
    statistics = (
        hosts.join(host_statistics(rows), on=["window", "host"], maintain_order="left")
        .select(HOST_STATISTICS)
        .to_numpy()
    )
    totals = window_totals(rows).sort("window").select(WINDOW_TOTALS).to_numpy()
    flows_per_window = rows.group_by("window", maintain_order=True).len()
    hosts_per_window = hosts.group_by("window", maintain_order=True).len()
    flow, host = 0, 0
    for (window, n_flows), n_hosts, of_window in zip(
        flows_per_window.iter_rows(), hosts_per_window["len"], totals, strict=True
    ):
        yield WindowGraph(
            window=window,
            hosts=hosts["host"][host : host + n_hosts],
            flow_ids=rows["flow_id"][flow : flow + n_flows],
            edges=edges[:, flow : flow + n_flows],
            features=features[flow : flow + n_flows],
            host_statistics=statistics[host : host + n_hosts],
            window_totals=of_window,
        )
        flow, host = flow + n_flows, host + n_hosts


def _number_hosts(rows: pl.DataFrame) -> pl.DataFrame:
    """The hosts of each window, numbered in the order in which they appear as `rows` is read."""
    place = pl.int_range(pl.len()) * 2
    ends = pl.concat(
        [
            rows.select("window", host="src_addr", place=place),
            rows.select("window", host="dst_addr", place=place + 1),
        ]
    )
    return (
        ends.group_by("window", "host")
        .agg(pl.col("place").min())
        .sort("window", "place")
        .with_columns(number=pl.int_range(pl.len(), dtype=pl.Int64).over("window"))
    )
