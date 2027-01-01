import polars as pl
import pytest

from gnnid.acquisition.joining import join_records
from tests.tables import Row, flow, flow_data

SECOND = 1_000_000


def records(*rows: Row) -> pl.DataFrame:
    """The records small:0, small:1, ... with their labels."""
    tables = flow_data(rows)
    return tables.flows.join(tables.labels.drop("campaign"), on="flow_id", maintain_order="left")


def record(start_us: int, connection: int, n: int, **changes: object) -> Row:
    """A record of five seconds. Its packets and bytes are n, 10 n, 100 n and 1,000 n."""
    return flow(0) | {
        "start_us": start_us,
        "end_us": start_us + 5 * SECOND,
        "duration_us": 5 * SECOND,
        "connection": connection,
        "fwd_packets": n,
        "bwd_packets": 10 * n,
        "fwd_bytes": 100 * n,
        "bwd_bytes": 1_000 * n,
        **changes,
    }


def test_a_connection_becomes_a_flow_for_every_120_seconds() -> None:
    other = {"src_addr": "192.0.2.9", "source_rule": "port"}
    joined = join_records(
        records(
            record(10 * SECOND, 7, 1),
            record(20 * SECOND, 8, 2, end_us=150 * SECOND, duration_us=130 * SECOND, **other),
            record(30 * SECOND, 7, 3),
            record(40 * SECOND, 7, 4),
            record(129_999_999, 7, 5),
            record(130 * SECOND, 7, 6),  # exactly 120 seconds after the first
            record(139 * SECOND, 8, 7, **other),  # ends before the first one
            record(400 * SECOND, 7, 8),
        )
    ).sort("flow_id")
    shown = joined.select("flow_id", "connection", "start_us", "end_us", "fwd_packets", "bwd_bytes")
    assert shown.rows() == [
        ("small:0", 7, 10 * SECOND, 134_999_999, 1 + 3 + 4 + 5, 13_000),
        ("small:1", 8, 20 * SECOND, 150 * SECOND, 2 + 7, 9_000),
        ("small:5", 7, 130 * SECOND, 135 * SECOND, 6, 6_000),
        ("small:7", 7, 400 * SECOND, 405 * SECOND, 8, 8_000),
    ]
    assert (joined["duration_us"] == joined["end_us"] - joined["start_us"]).all()
    assert (joined["bwd_packets"] * 10 == joined["fwd_bytes"]).all()
    assert joined["source_rule"].to_list() == ["syn", "port", "syn", "syn"]


def test_an_attack_and_then_a_scored_name_wins() -> None:
    names = {
        "benign": {"label": "benign"},
        "no name": {"label": "no name", "is_scored": False},
        "flood": {"label": "flood", "attack_class": "dos", "campaign": "flood-1"},
        "scan": {"label": "scan", "attack_class": "reconnaissance", "campaign": "scan-1"},
        "attempt": {"label": "attempt", "attack_class": "botnet", "is_scored": False},
    }
    connections = [
        ["no name", "benign"],
        ["benign", "attempt", "no name"],
        ["benign", "attempt", "scan", "flood"],
        ["flood", "scan"],
        ["no name", "no name"],
    ]
    rows = [
        record(second * SECOND, number, number + 1, **names[connections[number][second]])
        for second in range(4)
        for number in range(5)
        if second < len(connections[number])
    ]
    joined = join_records(records(*rows)).sort("connection")
    assert joined.select("label", "attack_class", "is_scored").rows() == [
        ("benign", "benign", True),
        ("attempt", "botnet", False),
        ("scan", "reconnaissance", True),
        ("flood", "dos", True),
        ("no name", "benign", False),
    ]


@pytest.mark.parametrize(
    "other", [{"source_rule": "port"}, {"label": "no name", "is_scored": False}]
)
def test_records_that_would_count_twice_are_refused(other: Row) -> None:
    with pytest.raises(ValueError, match="count them twice"):
        join_records(records(record(SECOND, 1, 1), record(SECOND, 2, 1, **other)))


def test_broken_records_do_not_hide_in_a_flow() -> None:
    both = records(record(0, 1, 1), record(5 * SECOND, 1, 2))
    second = pl.col("start_us") > 0
    turned = pl.when(second).then("dst_addr").otherwise("src_addr").alias("src_addr")
    with pytest.raises(ValueError, match="other ends than its connection"):
        join_records(both.with_columns(turned))
    with pytest.raises(ValueError, match="empty values"):
        join_records(both.with_columns(pl.when(~second).then("fwd_bytes").alias("fwd_bytes")))


def test_records_out_of_order_are_refused() -> None:
    with pytest.raises(ValueError, match="not in order of time"):
        join_records(records(record(SECOND, 1, 1), record(0, 1, 1)))
