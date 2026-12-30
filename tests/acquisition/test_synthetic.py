"""Every trap that the synthetic traffic promises must really be in it."""

import polars as pl
import pytest

from gnnid.acquisition.synthetic import (
    DUPLICATES,
    MINUTE_US,
    SCAN_TARGETS,
    SELF_FLOWS,
    SyntheticFlows,
)
from gnnid.acquisition.tables import AttackClass, FlowData

ATTACK = pl.col("attack_class") != AttackClass.BENIGN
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
        scans=(pl.col("attack_class") == AttackClass.RECONNAISSANCE).any(),
    )
    assert contacted.filter("scans")["hosts"].min() == SCAN_TARGETS
    assert contacted.filter(~pl.col("scans")).select(pl.col("hosts").max()).item() < SCAN_TARGETS


@pytest.mark.parametrize("outside_attacker", [True, False])
def test_the_address_gives_the_label_away_only_with_an_outside_attacker(
    outside_attacker: bool,
) -> None:
    data = SyntheticFlows(seed=0, outside_attacker=outside_attacker).load()
    rows = data.flows.join(data.labels, on="flow_id")
    attack_share = rows.group_by("src_addr").agg(share=ATTACK.mean())["share"]
    assert attack_share.is_in([0.0, 1.0]).all() == outside_attacker
    assert (attack_share.max() == 1.0) == outside_attacker
