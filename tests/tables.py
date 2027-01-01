"""Builds small flow tables whose results can be worked out by hand."""

from collections.abc import Iterable

import polars as pl

from gnnid.acquisition.tables import FLOWS, LABELS, FlowData, SourceFile

MINUTE_US = 60_000_000

Row = dict[str, object]


def flow(minute: int, seconds: int = 1, **changes: object) -> Row:
    """An ordinary benign flow that starts with the given minute, with some columns changed."""
    start, duration = minute * MINUTE_US, seconds * 1_000_000
    return {
        "start_us": start,
        "end_us": start + duration,
        "duration_us": duration,
        "src_addr": "192.0.2.1",
        "dst_addr": "198.51.100.1",
        "src_port": 50_000,
        "dst_port": 443,
        "protocol": 6,
        "source_rule": "syn",
        "fwd_packets": 3,
        "bwd_packets": 2,
        "fwd_bytes": 180,
        "bwd_bytes": 120,
        "label": "a label",
        "attack_class": "benign",
        "is_scored": True,
        "campaign": None,
        **changes,
    }


def attack(
    minute: int, campaign: str, attack_class: str = "dos", seconds: int = 1, **changes: object
) -> Row:
    return flow(minute, seconds, campaign=campaign, attack_class=attack_class, **changes)


def attempt(minute: int, attack_class: str, seconds: int = 1, **changes: object) -> Row:
    """A flow of an attack that had no effect. It is not scored."""
    return flow(minute, seconds, attack_class=attack_class, is_scored=False, **changes)


def flow_data(rows: Iterable[Row]) -> FlowData:
    """The tables for these rows, with the flow ids small:0, small:1, ...

    Every row is a connection of its own, unless it names one.
    """
    rows = [{"connection": i, **row, "flow_id": f"small:{i}"} for i, row in enumerate(rows)]
    return FlowData(
        flows=pl.DataFrame([{name: row[name] for name in FLOWS} for row in rows], schema=FLOWS),
        labels=pl.DataFrame([{name: row[name] for name in LABELS} for row in rows], schema=LABELS),
        files=(SourceFile("small", "0" * 64, len(rows)),),
    )
