"""Removes rows that a source file contains more than once."""

from dataclasses import replace

import polars as pl

from gnnid.acquisition.tables import FlowData


def remove_exact_duplicates(data: FlowData) -> FlowData:
    """Keep one row of each group that is equal in every column, times and label included.

    Of each group the row with the first flow id stays, so the order of the rows has no influence.
    Rows that differ only in their times all stay, because repeating is normal for an attack.

    Equal rows are the same record. If they name different connections, these become one. Otherwise
    the connection could go on with the number of a row that is gone, and end up in two parts.
    """
    from_source = pl.selectors.exclude("flow_id", "source_rule", "connection")
    # Equal rows have equal hashes. To compare only those rows in full saves most of the memory.
    hashes = data.flows.select(from_source).hash_rows()
    rows = data.flows.filter(hashes.is_duplicated()).join(data.labels, on="flow_id").sort("flow_id")
    equal = rows.select(from_source).columns
    rows = rows.select("flow_id", "connection", kept=pl.col("flow_id").first().over(equal))
    removed = rows.filter(pl.col("flow_id") != pl.col("kept"))["flow_id"]
    flows, labels = (
        table.filter(~pl.col("flow_id").is_in(removed.implode()))
        for table in (data.flows, data.labels)
    )
    numbers = _join_connections(rows)
    flows = flows.with_columns(pl.col("connection").replace(numbers["connection"], numbers["new"]))
    return replace(data, flows=flows, labels=labels)


def _join_connections(rows: pl.DataFrame) -> pl.DataFrame:
    """The `new` number of each connection: the lowest of all that equal rows link, in any chain."""
    numbers = rows.select("kept", "connection", new="connection")
    while True:
        lowest = pl.col("new").min()
        linked = numbers.with_columns(lowest.over("kept")).with_columns(lowest.over("connection"))
        if linked.equals(numbers):
            return numbers.select("connection", "new").unique()
        numbers = linked
