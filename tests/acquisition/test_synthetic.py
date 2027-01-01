"""Every trap that the synthetic traffic promises must really be in it."""

import polars as pl
import pytest

from gnnid.acquisition.synthetic import (
    ATTEMPT_MINUTES,
    ATTEMPTS_PER_MINUTE,
    DUPLICATES,
    FLOWS_WITHOUT_NAME,
    LONG_CONNECTIONS,
    MINUTE_US,
    OUTSIDE,
    RECORDS_PER_LONG_CONNECTION,
    SCAN_TARGETS,
    SELF_FLOWS,
    SyntheticFlows,
)
from gnnid.acquisition.tables import FEATURES, AttackClass, FlowData

ATTACK = pl.col("is_scored") & (pl.col("attack_class") != AttackClass.BENIGN)
SCAN = pl.col("is_scored") & (pl.col("attack_class") == AttackClass.RECONNAISSANCE)
MINUTE = pl.col("start_us") // MINUTE_US


@pytest.fixture(scope="module")
def data() -> FlowData:
    return SyntheticFlows(seed=0).load()


@pytest.fixture(scope="module")
def rows(data: FlowData) -> pl.DataFrame:
    return data.flows.join(data.labels, on="flow_id")


def test_the_same_seed_repeats_the_traffic(data: FlowData) -> None:
    again, other = SyntheticFlows(seed=0).load(), SyntheticFlows(seed=1).load()
    assert again.files == data.files
    assert again.flows.equals(data.flows)
    assert other.files != data.files


def test_rows_are_out_of_order_with_exact_duplicates(rows: pl.DataFrame) -> None:
    assert not rows["start_us"].is_sorted()
    assert len(rows) - rows.drop("flow_id").n_unique() == DUPLICATES


def test_some_flows_are_unanswered_long_or_from_a_host_to_itself(rows: pl.DataFrame) -> None:
    benign = rows.filter(~ATTACK)
    assert (benign["bwd_packets"] == 0).any()
    assert (benign["duration_us"] > MINUTE_US).any()
    assert len(benign.filter(pl.col("src_addr") == pl.col("dst_addr"))) >= SELF_FLOWS


def test_long_connections_are_cut_into_records_that_follow_each_other(rows: pl.DataFrame) -> None:
    records = rows.unique(subset=pl.selectors.exclude("flow_id")).sort("connection", "start_us")
    long = records.filter(pl.len().over("connection") > 1)
    assert long["connection"].value_counts()["count"].to_list() == (
        [RECORDS_PER_LONG_CONNECTION] * LONG_CONNECTIONS
    )
    pause = pl.col("start_us") - pl.col("end_us").shift(1).over("connection")
    assert long.select(pause.drop_nulls().unique()).to_series().to_list() == [1]


def test_scans_without_an_effect_happen_while_passwords_are_guessed(rows: pl.DataFrame) -> None:
    flows = rows.unique(subset=pl.selectors.exclude("flow_id")).with_columns(minute=MINUTE)
    not_scored = flows.filter(~pl.col("is_scored"))
    assert sorted(not_scored.group_by("label", "attack_class").len().rows()) == [
        ("no name", "benign", FLOWS_WITHOUT_NAME),
        ("scan - Attempted", "reconnaissance", len(ATTEMPT_MINUTES) * ATTEMPTS_PER_MINUTE),
    ]
    attempts = not_scored.filter(pl.col("label") == "scan - Attempted")
    meanwhile = flows.join(attempts, on="minute", how="semi")
    assert meanwhile["campaign"].drop_nulls().unique().to_list() == ["guessing-1"]


def test_quiet_minutes_separate_the_campaigns(rows: pl.DataFrame) -> None:
    spans = (
        rows.filter(ATTACK)
        .group_by("campaign", "attack_class")
        .agg(first=MINUTE.min(), last=MINUTE.max())
        .sort("first")
    )
    assert len(spans) == 4
    assert spans["attack_class"].n_unique() == 3
    assert (spans["first"].shift(-1) - spans["last"]).drop_nulls().to_list() == [11, 11, 11]


def test_only_a_scanner_contacts_many_hosts_in_a_minute(rows: pl.DataFrame) -> None:
    contacted = rows.group_by("src_addr", MINUTE.alias("minute")).agg(
        hosts=pl.col("dst_addr").n_unique(),
        scans=SCAN.any(),
    )
    assert contacted.filter("scans")["hosts"].min() == SCAN_TARGETS
    assert contacted.filter(~pl.col("scans")).select(pl.col("hosts").max()).item() < SCAN_TARGETS


def test_each_flow_of_a_scan_looks_like_normal_traffic(rows: pl.DataFrame) -> None:
    scan = rows.filter(SCAN)
    benign = rows.filter(~ATTACK)
    medians = pl.col(*FEATURES).median()
    assert scan.select(medians).row(0) == pytest.approx(benign.select(medians).row(0), rel=0.1)
    unanswered = (pl.col("bwd_packets") == 0).mean()
    assert scan.select(unanswered).item() == pytest.approx(0.05, abs=0.02)
    assert benign.select(unanswered).item() == pytest.approx(0.05, abs=0.02)


def test_a_flow_id_is_the_number_of_the_row(data: FlowData) -> None:
    expected = [f"synthetic:{row}" for row in range(data.files[0].rows)]
    assert data.flows["flow_id"].to_list() == expected


def test_no_address_gives_the_label_away(rows: pl.DataFrame) -> None:
    for address in ("src_addr", "dst_addr"):
        attack_share = rows.group_by(address).agg(share=ATTACK.mean())["share"]
        assert (attack_share < 0.5).all()


def test_an_outside_attacker_gives_every_label_away() -> None:
    data = SyntheticFlows(seed=0, outside_attacker=True).load()
    rows = data.flows.join(data.labels, on="flow_id")
    assert rows.filter(ATTACK)["src_addr"].unique().to_list() == [OUTSIDE]
    benign = rows.filter(pl.col("attack_class") == AttackClass.BENIGN)
    assert OUTSIDE not in benign["src_addr"]
