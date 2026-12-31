"""Removes rows that a source file contains more than once."""

from dataclasses import replace

import polars as pl

from gnnid.acquisition.tables import FlowData


def remove_exact_duplicates(data: FlowData) -> FlowData:
    """Keep one row of each group that is equal in every column, times and label included.

    Of each group the row with the first flow id stays, so the order of the rows has no influence.
    Rows that differ only in their times all stay, because repeating is normal for an attack.
    """
    from_source = pl.selectors.exclude("flow_id", "connection")
    # Equal rows have equal hashes. To compare only those rows in full saves most of the memory.
    hashes = data.flows.select(from_source).hash_rows()
    rows = data.flows.filter(hashes.is_duplicated()).join(data.labels, on="flow_id").sort("flow_id")
    kept = rows.unique(subset=from_source, keep="first")
    removed = rows.join(kept, on="flow_id", how="anti")["flow_id"]
    flows, labels = (
        table.filter(~pl.col("flow_id").is_in(removed.implode()))
        for table in (data.flows, data.labels)
    )
    return replace(data, flows=flows, labels=labels)
