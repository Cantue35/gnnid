import numpy as np
import polars as pl
import pytest

from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import FlowData
from gnnid.graph.host_statistics import HOST_STATISTICS, WINDOW_TOTALS
from gnnid.graph.split import assign_parts, split_known_attacks
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import PreparedFlows, prepare
from tests.tables import MINUTE_US, flow, flow_data


def split_table(*parts: tuple[int, Part]) -> pl.DataFrame:
    """The window and part of the flows small:0, small:1, ..."""
    return pl.DataFrame(
        {
            "flow_id": [f"small:{i}" for i in range(len(parts))],
            "window": [window for window, _ in parts],
            "block": 0,
            "part": [part for _, part in parts],
        },
        schema_overrides={"part": pl.Enum(Part)},
    )


def as_bytes(prepared: PreparedFlows, part: Part) -> list[bytes]:
    arrays = [prepared.scaler.mean, prepared.scaler.deviation]
    for graph in prepared.graphs[part]:
        arrays += [graph.edges, graph.features, graph.host_statistics, graph.window_totals]
    return [array.tobytes() for array in arrays]


@pytest.fixture(scope="module")
def data() -> FlowData:
    return SyntheticFlows(seed=0).load()


@pytest.fixture(scope="module")
def split(data: FlowData) -> pl.DataFrame:
    return assign_parts(data, split_known_attacks(data))


@pytest.mark.tc("TC-05")
def test_graphs_of_a_short_list_worked_out_by_hand() -> None:
    a, b, c = "192.0.2.1", "192.0.2.2", "192.0.2.3"
    rows = [
        flow(9, src_addr=c, dst_addr=b, fwd_bytes=1_000),
        flow(8, src_addr=b, dst_addr=a),
        flow(9, src_addr=a, dst_addr=c, bwd_bytes=1_000),
        flow(9, src_addr=c, dst_addr=c, start_us=9 * MINUTE_US + 5, end_us=10 * MINUTE_US + 5)
        | {"duration_us": MINUTE_US},  # to itself, and last
        flow(9, src_addr=c, dst_addr=b, bwd_packets=9),  # a second time
    ]
    split = split_table(*[(9 if i != 1 else 8, Part.TRAINING) for i in range(5)])
    # Three flows start at the same moment. Their ids decide, not the order of the rows.
    flows = flow_data(rows).flows.reverse()
    first, second = prepare(flows, split.reverse()).graphs[Part.TRAINING]

    assert (first.window, first.hosts.to_list()) == (8, [b, a])
    assert first.edges.tolist() == [[0], [1]]

    assert (second.window, second.hosts.to_list()) == (9, [c, b, a])
    assert second.flow_ids.to_list() == ["small:0", "small:2", "small:4", "small:3"]
    assert second.edges.tolist() == [[0, 2, 0, 0], [1, 0, 1, 0]]
    # One value of each feature stands out: duration, packets out and back, bytes out and back.
    # The packets out are the same in every flow, so they are 0.
    assert second.features.argmax(axis=0).tolist() == [3, 0, 2, 0, 1]
    assert (second.features[:, 1] == 0).all()

    sent = second.host_statistics[:, HOST_STATISTICS.index("as_source_flows")]
    received = second.host_statistics[:, HOST_STATISTICS.index("as_destination_flows")]
    assert (sent.tolist(), received.tolist()) == ([3, 0, 1], [2, 2, 0])  # of c, b and a
    assert second.window_totals[WINDOW_TOTALS.index("flows")] == 4


def test_every_flow_keeps_its_own_features_and_hosts(data: FlowData, split: pl.DataFrame) -> None:
    prepared = prepare(data.flows, split)
    flows = data.flows.join(split, on="flow_id")
    for part in Part:
        graphs = prepared.graphs[part]
        found = pl.DataFrame(
            {
                "flow_id": pl.concat([graph.flow_ids for graph in graphs]),
                "src": pl.concat([graph.hosts.gather(graph.edges[0]) for graph in graphs]),
                "dst": pl.concat([graph.hosts.gather(graph.edges[1]) for graph in graphs]),
            }
        )
        expected = flows.filter(pl.col("part") == part)
        both = found.join(expected, on="flow_id", maintain_order="left")
        assert len(found) == len(expected) == len(both)
        assert (both["src"] == both["src_addr"]).all()
        assert (both["dst"] == both["dst_addr"]).all()
        features = np.concatenate([graph.features for graph in graphs])
        np.testing.assert_array_equal(features, prepared.scaler.transform(both))


@pytest.mark.tc("TC-04")
def test_later_parts_have_no_influence_on_training(data: FlowData, split: pl.DataFrame) -> None:
    training = pl.col("flow_id").is_in(
        split.filter(pl.col("part") == Part.TRAINING)["flow_id"].implode()
    )
    changed = data.flows.with_columns(
        pl.when(training).then(pl.col(name)).otherwise(pl.col(name) * 1_000 + 7).alias(name)
        for name in ("duration_us", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes")
    ).with_columns(
        *(
            pl.when(training).then(pl.col(name)).otherwise(pl.lit("203.0.113.99")).alias(name)
            for name in ("src_addr", "dst_addr")
        ),
        end_us=pl.col("start_us") + pl.col("duration_us"),
        connection=pl.when(training).then("connection").otherwise(-1 - pl.int_range(pl.len())),
    )
    before, after = prepare(data.flows, split), prepare(changed, split)
    assert as_bytes(before, Part.TRAINING) == as_bytes(after, Part.TRAINING)
    assert as_bytes(before, Part.TEST) != as_bytes(after, Part.TEST)


def test_a_split_of_other_flows_is_refused(data: FlowData, split: pl.DataFrame) -> None:
    other_traffic = SyntheticFlows(seed=1).load().flows  # its flow ids are the same
    for flows in (other_traffic, data.flows[1_000:]):
        with pytest.raises(ValueError, match="made from other flows"):
            prepare(flows, split)
    with pytest.raises(pl.exceptions.ComputeError, match="1:1"):
        prepare(data.flows, pl.concat([split, split[:1]]))
    with pytest.raises(ValueError, match="no training flows"):
        prepare(data.flows, split.filter(pl.col("part") != Part.TRAINING))


def test_a_table_with_labels_is_refused(data: FlowData, split: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="attack_class"):
        prepare(data.flows.join(data.labels, on="flow_id"), split)


def test_new_names_for_all_hosts_change_nothing(data: FlowData, split: pl.DataFrame) -> None:
    hosts = pl.concat([data.flows["src_addr"], data.flows["dst_addr"]]).unique().sort()
    names = dict(zip(hosts, reversed(hosts), strict=True))
    renamed = data.flows.with_columns(pl.col("src_addr", "dst_addr").replace_strict(names))
    assert not renamed.equals(data.flows)
    for part in Part:
        assert as_bytes(prepare(renamed, split), part) == as_bytes(prepare(data.flows, split), part)


def test_the_order_of_the_rows_changes_nothing(data: FlowData, split: pl.DataFrame) -> None:
    shuffled = data.flows.sample(fraction=1, shuffle=True, seed=1)
    for part in Part:
        assert as_bytes(prepare(shuffled, split), part) == as_bytes(
            prepare(data.flows, split), part
        )
