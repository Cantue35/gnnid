import polars as pl
import pytest

from gnnid.acquisition.tables import FLOWS, LABELS, FlowData, SourceFile, check_flows, check_labels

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
    "duration_us": 2_000,
    "fwd_packets": 3,
    "bwd_packets": 2,
    "fwd_bytes": 180,
    "bwd_bytes": 120,
}
LABEL = {"flow_id": "small:0", "label": "Normal", "attack_class": "benign", "campaign": None}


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
        (flows({"end_us": 999}), "a flow ends before it starts"),
    ],
)
def test_broken_flows_are_rejected_with_the_reason(broken: pl.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_flows(broken)


@pytest.mark.parametrize(
    "row",
    [{"campaign": "scan-1"}, {"attack_class": "dos", "campaign": None}],
    ids=["benign flow in a campaign", "attack without a campaign"],
)
def test_attacks_and_only_attacks_belong_to_a_campaign(row: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="belongs to a campaign"):
        check_labels(labels(row))


def test_flows_and_labels_must_have_the_same_ids() -> None:
    with pytest.raises(ValueError, match="same flow ids"):
        FlowData(flows({}), labels({"flow_id": "small:1"}), ())
