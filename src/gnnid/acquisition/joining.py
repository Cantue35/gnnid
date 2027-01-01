"""Joins the records of a connection to flows. docs/flow-tables.md gives the rules."""

import polars as pl

from gnnid.acquisition.tables import FEATURES, FLOWS, AttackClass, check_flows

MAX_FLOW_US = 120_000_000


def join_records(records: pl.DataFrame) -> pl.DataFrame:
    """One flow for each connection and stretch of 120 seconds, with the columns of `records`.

    Needs the columns of the flow table, label, attack_class and is_scored, in order of time.
    """
    _check(records)
    in_connection_us = pl.col("start_us") - pl.col("start_us").first().over("connection")
    # Attacks first, then scored flows, then the earliest.
    rank = 2 * (pl.col("attack_class") == AttackClass.BENIGN) + ~pl.col("is_scored")
    labels = ("label", "attack_class", "is_scored")
    added_up = [name for name in FEATURES if name != "duration_us"]
    flows = (
        records.lazy()
        .with_columns(stretch=in_connection_us // MAX_FLOW_US, rank=rank)
        .group_by("connection", "stretch", maintain_order=True)
        .agg(
            pl.col(*labels).sort_by("rank", maintain_order=True).first(),
            pl.col("end_us").max(),
            pl.col(*added_up).sum(),
            pl.exclude(*labels, "end_us", *added_up).first(),
        )
        .with_columns(duration_us=pl.col("end_us") - pl.col("start_us"))
        .select(records.columns)
    )
    return flows.collect()


def _check(records: pl.DataFrame) -> None:
    check_flows(records.select(*FLOWS))  # a joined flow would hide a mistake in one of its records
    if not records["start_us"].is_sorted():
        raise ValueError("the records are not in order of time")
    traffic = records.select(pl.col(*FLOWS).exclude("flow_id", "source_rule", "connection"))
    same_hash = traffic.hash_rows().is_duplicated()
    if traffic.filter(same_hash).is_duplicated().any():
        raise ValueError("some records are equal, so a joined flow would count them twice")
