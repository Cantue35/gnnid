"""Removes rows that a source file contains more than once."""

from dataclasses import replace

import polars as pl

from gnnid.acquisition.tables import FlowData


def remove_exact_duplicates(data: FlowData) -> FlowData:
    """Keep one row of each group that is equal in every column, times and label included.

    The row that comes first in the table stays. Rows that differ only in their times all stay,
    because repeating is normal for an attack.
    """
    rows = data.flows.join(data.labels, on="flow_id", maintain_order="left")
    kept = rows.unique(subset=pl.selectors.exclude("flow_id"), keep="first").select("flow_id")
    return replace(
        data,
        flows=data.flows.join(kept, on="flow_id", how="semi", maintain_order="left"),
        labels=data.labels.join(kept, on="flow_id", how="semi", maintain_order="left"),
    )
