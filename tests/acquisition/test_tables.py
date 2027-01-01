import polars as pl
import pytest

from gnnid.acquisition.tables import FLOWS, LABELS, FlowData, SourceFile, check_flows, check_labels
from tests.tables import attack, attempt, flow_data

FLOW = {
    "flow_id": "small:0",
    "start_us": 1_000,
    "end_us": 3_000,
    "src_addr": "192.0.2.1",
    "dst_addr": "198.51.100.1",
    "src_port": 50_000,
    "dst_port": 443,
    "protocol": 6,
    "source_rule": "syn",
    "connection": 0,
    "duration_us": 2_000,
    "fwd_packets": 3,
    "bwd_packets": 2,
    "fwd_bytes": 180,
    "bwd_bytes": 120,
}
LABEL = {
    "flow_id": "small:0",
    "label": "Normal",
    "attack_class": "benign",
    "is_scored": True,
    "campaign": None,
}


def flows(*rows: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([{**FLOW, **row} for row in rows], schema=FLOWS)


def labels(*rows: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([{**LABEL, **row} for row in rows], schema=LABELS)


def test_valid_tables_are_accepted() -> None:
    FlowData(flows({}), labels({}), (SourceFile("small", "0" * 64, 1),))


@pytest.mark.parametrize("column", ["min_ttl", "tcp_window", "label", "attack_class"])
def test_a_column_on_neither_list_is_rejected(column: str) -> None:
    with pytest.raises(ValueError, match=rf"unknown columns \['{column}'\]"):
        check_flows(flows({}).with_columns(pl.lit(1).alias(column)))


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (flows({}).drop("dst_addr"), r"missing columns \['dst_addr'\]"),
        (flows({}).cast({"start_us": pl.String}), r"wrong type in columns \['start_us'\]"),
        (flows({"src_addr": None}), r"empty values in columns \['src_addr'\]"),
        (flows({}, {}), "a flow id occurs twice"),
        (flows({"src_addr": ""}), r"empty values in columns \['src_addr'\]"),
        (flows(), "the table has no rows"),
        (flows({"end_us": 999}), "small:0: ends before it starts"),
        (flows({"duration_us": 2}), "small:0: has another duration"),
        (flows({"fwd_packets": -1}), "small:0: has a negative feature"),
        (flows({"bwd_bytes": -1}), "small:0: has a negative feature"),
        (
            flows({"fwd_packets": 0, "fwd_bytes": 0, "bwd_packets": 0, "bwd_bytes": 0}),
            "small:0: has no packets",
        ),
        (flows({"bwd_packets": 0}), "small:0: has bytes without packets"),
        (
            flows({}, {"flow_id": "small:1", "src_port": 50_001}),
            "small:1: has other ends than its connection",
        ),
    ],
)
def test_broken_flows_are_rejected_with_the_reason(broken: pl.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_flows(broken)


@pytest.mark.parametrize(
    "row",
    [
        {"campaign": "scan-1"},
        {"attack_class": "dos", "campaign": None},
        {"attack_class": "dos", "campaign": "dos-1", "is_scored": False},
    ],
    ids=["benign flow in a campaign", "attack without a campaign", "not scored, in a campaign"],
)
def test_scored_attacks_and_no_other_flows_belong_to_a_campaign(row: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="belongs to a campaign"):
        check_labels(labels(row))


def test_an_unknown_column_in_the_labels_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"unknown columns \['severity'\]"):
        check_labels(labels({}).with_columns(severity=1))


@pytest.mark.parametrize(
    ("broken_flows", "broken_labels", "message"),
    [
        (flows({"fwd_packets": -1}), labels({}), "negative feature"),
        (flows({}), labels({"campaign": "scan-1"}), "belongs to a campaign"),
        (flows({}), labels({"flow_id": "small:1"}), "same flow ids"),
        (flows({}), labels({}, {"flow_id": "small:1"}), "same flow ids"),
        (flows({"flow_id": "small:2"}), labels({"flow_id": "small:2"}), "row of a source file"),
        (flows({"flow_id": "other:0"}), labels({"flow_id": "other:0"}), "row of a source file"),
        (flows({"flow_id": "small"}), labels({"flow_id": "small"}), "row of a source file"),
    ],
)
def test_flow_data_checks_both_tables_and_their_ids(
    broken_flows: pl.DataFrame, broken_labels: pl.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FlowData(broken_flows, broken_labels, (SourceFile("small", "0" * 64, rows=2),))


def test_a_file_name_is_the_same_on_windows_and_linux() -> None:
    assert SourceFile("day-1/flows.csv", "0" * 64, rows=2).name == "day-1/flows.csv"
    with pytest.raises(ValueError, match="has a backslash"):
        SourceFile("day-1\\flows.csv", "0" * 64, rows=2)


def test_a_campaign_with_a_break_of_half_an_hour_is_rejected() -> None:
    flow_data(attack(minute, "flood-1") for minute in (58, 0, 29))
    others = [attack(45, "scan-1"), attempt(45, "dos")]  # they do not fill the break of the flood
    with pytest.raises(ValueError, match=r"30 minutes or more inside \['flood-1'\]"):
        flow_data([attack(59, "flood-1"), *others, attack(0, "flood-1"), attack(29, "flood-1")])
