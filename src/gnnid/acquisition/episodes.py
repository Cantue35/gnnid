"""Names the episodes of an attack. docs/flow-tables.md says why they need names of their own."""

import polars as pl

BREAK_US = 30 * 60_000_000


def name_episodes(attack_flows: pl.DataFrame) -> pl.DataFrame:
    """The `flow_id` and `campaign` of each row, such as "scan-1" for the first episode of "scan".

    Needs the columns flow_id, start_us and label. A flow belongs to a new episode if it starts 30
    minutes or more after the flow with the same label before it.
    """
    in_time = attack_flows.select("flow_id", "label", "start_us").sort("start_us")
    episode = 1 + (pl.col("start_us").diff() >= BREAK_US).fill_null(value=False).cum_sum()
    return in_time.select("flow_id", campaign=pl.format("{}-{}", "label", episode.over("label")))
