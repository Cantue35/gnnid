"""The tables every flow source delivers. docs/flow-tables.md explains each column."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import polars as pl
from polars.datatypes import DataTypeClass

from gnnid.acquisition.episodes import BREAK_US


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
    PORT = "port"
    FIRST_PACKET = "first_packet"


Schema = Mapping[str, pl.DataType | DataTypeClass]

# Columns that describe behaviour. Only these may become inputs of a model as they are.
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
    "connection": pl.Int64,
}

FLOWS: Schema = {**IDENTITY, **FEATURES}

NO_NAME = "no name"  # the label of a flow that has none in the dataset
LABELS: Schema = {
    "flow_id": pl.String,
    "label": pl.String,
    "attack_class": pl.Enum(AttackClass),
    "is_scored": pl.Boolean,
    "campaign": pl.String,
}


@dataclass(frozen=True)
class SourceFile:
    """A file that flows or labels were read from. Flow ids begin with the name of their file."""

    name: str
    sha256: str
    rows: int

    def __post_init__(self) -> None:
        # The name is part of every flow id, and so of the hashes of a split.
        if "\\" in self.name:
            raise ValueError(f"{self.name} has a backslash, but folders are separated by / here")


@dataclass(frozen=True)
class FlowData:
    """Flows and their labels. The tables are checked when this is created."""

    flows: pl.DataFrame
    labels: pl.DataFrame
    files: tuple[SourceFile, ...]

    def __post_init__(self) -> None:
        check_flows(self.flows)
        check_labels(self.labels)
        if not self.flows["flow_id"].sort().equals(self.labels["flow_id"].sort()):
            raise ValueError("flows and labels do not have the same flow ids")
        self._check_ids_lead_to_files()
        self._check_campaigns_have_no_break()

    def _check_ids_lead_to_files(self) -> None:
        files = pl.DataFrame(
            [(file.name, file.rows) for file in self.files],
            schema={"name": pl.String, "rows": pl.Int64},
            orient="row",
        )
        ids = self.flows["flow_id"].str.extract_groups(r"^(?<name>.+):(?<row>\d+)$").struct.unnest()
        rows = ids.join(files, on="name", how="left")
        exists = pl.col("row").cast(pl.Int64) < pl.col("rows")
        if not rows.select(exists.fill_null(value=False).all()).item():
            raise ValueError("a flow id does not name a row of a source file")

    def _check_campaigns_have_no_break(self) -> None:
        starts = (
            self.labels.filter(pl.col("campaign").is_not_null())
            .select("flow_id", "campaign")
            .join(self.flows.select("flow_id", "start_us"), on="flow_id")
            .sort("start_us")
        )
        waits = pl.col("start_us").diff().over("campaign")
        broken = starts.filter(waits >= BREAK_US)["campaign"].unique().sort().to_list()
        if broken:
            raise ValueError(f"a break of 30 minutes or more inside {broken}, see episodes.py")


def check_flows(flows: pl.DataFrame) -> None:
    """Raise ValueError unless `flows` is a valid flow table, without labels or unknown columns."""
    _check_columns(flows, FLOWS, may_be_empty=())
    mistakes = {
        "ends before it starts": pl.col("end_us") < pl.col("start_us"),
        "has another duration than its times": (
            pl.col("duration_us") != pl.col("end_us") - pl.col("start_us")
        ),
        "has a negative feature": pl.any_horizontal(pl.col(*FEATURES) < 0),
        "has no packets": pl.col("fwd_packets") + pl.col("bwd_packets") == 0,
        "has bytes without packets": pl.any_horizontal(
            (pl.col(f"{way}_packets") == 0) & (pl.col(f"{way}_bytes") > 0) for way in ("fwd", "bwd")
        ),
        "has other ends than its connection": pl.any_horizontal(
            pl.col(name) != pl.col(name).first().over("connection")
            for name in ("src_addr", "dst_addr", "src_port", "dst_port", "protocol")
        ),
    }
    for mistake, found in mistakes.items():
        broken = flows.filter(found)
        if not broken.is_empty():
            raise ValueError(f"{len(broken)} flows, such as {broken['flow_id'][0]}: {mistake}")


def check_labels(labels: pl.DataFrame) -> None:
    """Raise ValueError unless `labels` is a valid label table."""
    _check_columns(labels, LABELS, may_be_empty=("campaign",))
    needs_campaign = labels["is_scored"] & (labels["attack_class"] != AttackClass.BENIGN)
    if (needs_campaign != labels["campaign"].is_not_null()).any():
        raise ValueError("labels: every scored attack flow, and no other, belongs to a campaign")


def _check_columns(table: pl.DataFrame, schema: Schema, may_be_empty: tuple[str, ...]) -> None:
    unknown = sorted(set(table.columns) - set(schema))
    missing = sorted(set(schema) - set(table.columns))
    if unknown or missing:
        raise ValueError(f"unknown columns {unknown}, missing columns {missing}")
    wrong = [name for name, dtype in schema.items() if table.schema[name] != dtype]
    if wrong:
        raise ValueError(f"wrong type in columns {wrong}")
    if table.is_empty():
        raise ValueError("the table has no rows")
    empty = [
        name
        for name, dtype in schema.items()
        if (name not in may_be_empty and table[name].has_nulls())
        or (dtype == pl.String and (table[name] == "").any())
    ]
    if empty:
        raise ValueError(f"empty values in columns {empty}")
    if table["flow_id"].is_duplicated().any():
        raise ValueError("a flow id occurs twice")
