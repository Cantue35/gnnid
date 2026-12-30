"""The tables every flow source delivers. docs/flow-tables.md explains each column."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import polars as pl
from polars.datatypes import DataTypeClass


class AttackClass(StrEnum):
    """The classes a flow can have, whatever a dataset calls them."""

    BENIGN = "benign"
    DOS = "dos"
    RECONNAISSANCE = "reconnaissance"
    BOTNET = "botnet"
    BRUTE_FORCE = "brute_force"
    WEB_ATTACK = "web_attack"
    INFILTRATION = "infiltration"
    UNKNOWN = "unknown"


class SourceRule(StrEnum):
    """How it was decided which side of a flow is the source, most reliable first."""

    SYN = "syn"
    EARLIER_RECORD = "earlier_record"
    PORT = "port"
    FIRST_PACKET = "first_packet"


Schema = Mapping[str, pl.DataType | DataTypeClass]

# Columns that describe behaviour. Only these may become inputs of a model.
FEATURES: Schema = {
    "duration_us": pl.Int64,
    "fwd_packets": pl.Int64,
    "bwd_packets": pl.Int64,
    "fwd_bytes": pl.Int64,
    "bwd_bytes": pl.Int64,
}

# Columns that say which flow it is, or who sent it when. They are never inputs of a model.
IDENTITY: Schema = {
    "flow_id": pl.String,
    "start_us": pl.Int64,
    "end_us": pl.Int64,
    "src_addr": pl.String,
    "dst_addr": pl.String,
    "src_port": pl.UInt16,
    "dst_port": pl.UInt16,
    "protocol": pl.UInt8,
    "source_rule": pl.Enum(SourceRule),
}

FLOWS: Schema = {**IDENTITY, **FEATURES}
LABELS: Schema = {
    "flow_id": pl.String,
    "label": pl.String,
    "attack_class": pl.Enum(AttackClass),
    "campaign": pl.String,
}


@dataclass(frozen=True)
class SourceFile:
    """A file that flows were read from. Its name is the first half of their flow ids."""

    name: str
    sha256: str
    rows: int


@dataclass(frozen=True)
class FlowData:
    """Flows and their labels. The tables are checked when this is created."""

    flows: pl.DataFrame
    labels: pl.DataFrame
    files: tuple[SourceFile, ...]

    def __post_init__(self) -> None:
        check_flows(self.flows)
        check_labels(self.labels)
        if set(self.flows["flow_id"]) != set(self.labels["flow_id"]):
            raise ValueError("flows and labels do not have the same flow ids")


def check_flows(flows: pl.DataFrame) -> None:
    """Raise ValueError unless `flows` is a valid flow table, without labels or unknown columns."""
    _check_columns(flows, FLOWS, may_be_empty=())
    if (flows["end_us"] < flows["start_us"]).any():
        raise ValueError("flows: a flow ends before it starts")


def check_labels(labels: pl.DataFrame) -> None:
    """Raise ValueError unless `labels` is a valid label table."""
    _check_columns(labels, LABELS, may_be_empty=("campaign",))
    benign = labels["attack_class"] == AttackClass.BENIGN
    if (benign == labels["campaign"].is_not_null()).any():
        raise ValueError("labels: every attack flow, and no benign flow, belongs to a campaign")


def _check_columns(table: pl.DataFrame, schema: Schema, may_be_empty: tuple[str, ...]) -> None:
    unknown = sorted(set(table.columns) - set(schema))
    missing = sorted(set(schema) - set(table.columns))
    if unknown or missing:
        raise ValueError(f"unknown columns {unknown}, missing columns {missing}")
    wrong = [name for name, dtype in schema.items() if table.schema[name] != dtype]
    if wrong:
        raise ValueError(f"wrong type in columns {wrong}")
    empty = [name for name in schema if name not in may_be_empty and table[name].has_nulls()]
    if empty:
        raise ValueError(f"empty values in columns {empty}")
    if table["flow_id"].is_duplicated().any():
        raise ValueError("a flow id occurs twice")
