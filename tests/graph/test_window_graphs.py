import numpy as np
import polars as pl
import pytest

from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import FEATURES, FlowData
from gnnid.graph.split import assign_parts, split_known_attacks
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import PreparedFlows, prepare
from tests.tables import flow, flow_data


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
        arrays += [graph.edges, graph.features]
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
        flow(9, src_addr=c, dst_addr=b),
        flow(8, src_addr=b, dst_addr=a),
        flow(9, src_addr=a, dst_addr=c),
        flow(9, src_addr=c, dst_addr=c),  # to itself
        flow(9, src_addr=c, dst_addr=b),  # a second time
    ]
    split = split_table(*[(9 if i != 1 else 8, Part.TRAINING) for i in range(5)])
    first, second = prepare(flow_data(rows).flows, split).graphs[Part.TRAINING]

    assert (first.window, first.hosts.to_list()) == (8, [b, a])
    assert first.edges.tolist() == [[0], [1]]

    assert (second.window, second.hosts.to_list()) == (9, [c, b, a])
    assert second.flow_ids.to_list() == ["small:0", "small:2", "small:3", "small:4"]
    assert second.edges.tolist() == [[0, 2, 0, 0], [1, 0, 0, 1]]
    assert second.features.shape == (4, len(FEATURES))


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
        for name in ("fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes")
    ).with_columns(
        pl.when(training).then(pl.col(name)).otherwise(pl.lit("203.0.113.99")).alias(name)
        for name in ("src_addr", "dst_addr")
    )
    before, after = prepare(data.flows, split), prepare(changed, split)
    assert as_bytes(before, Part.TRAINING) == as_bytes(after, Part.TRAINING)
    assert as_bytes(before, Part.TEST) != as_bytes(after, Part.TEST)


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
