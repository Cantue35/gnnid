"""The public dataset CIC-IDS2017. docs/cic-ids2017.md says where the files and the classes come from."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from gnnid.acquisition.episodes import name_episodes
from gnnid.acquisition.joining import join_records
from gnnid.acquisition.tables import (
    FLOWS,
    LABELS,
    NO_NAME,
    AttackClass,
    FlowData,
    SourceFile,
    SourceRule,
)

RECORDS = "GenIDS-CIC17/GenIDS-CIC17.csv"
NAMED_FLOWS = ("monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv")

ICMP, TCP, UDP = 1, 6, 17
CONNECTION_PAUSE_US = 2 * 60_000_000
GAP_US = 2_000

BENIGN = "BENIGN"
ATTEMPTED = " - Attempted"
CLASSES = {
    BENIGN: AttackClass.BENIGN,
    NO_NAME: AttackClass.BENIGN,
    "FTP-Patator": AttackClass.BRUTE_FORCE,
    "SSH-Patator": AttackClass.BRUTE_FORCE,
    "DoS Slowloris": AttackClass.DOS,
    "DoS Slowhttptest": AttackClass.DOS,
    "DoS Hulk": AttackClass.DOS,
    "DoS GoldenEye": AttackClass.DOS,
    "DDoS": AttackClass.DOS,
    "Heartbleed": AttackClass.UNKNOWN,
    "Web Attack - Brute Force": AttackClass.WEB_ATTACK,
    "Web Attack - XSS": AttackClass.WEB_ATTACK,
    "Web Attack - SQL Injection": AttackClass.WEB_ATTACK,
    "Infiltration": AttackClass.INFILTRATION,
    "Infiltration - Portscan": AttackClass.RECONNAISSANCE,
    "Portscan": AttackClass.RECONNAISSANCE,
    "Botnet": AttackClass.BOTNET,
}

# The protocol and the two ends, whichever of them is called the source.
PAIR = ("protocol", "low_addr", "low_port", "high_addr", "high_port")


@dataclass(frozen=True)
class CicIds2017:
    """Reads the files of both archives, unpacked into the same folder."""

    folder: Path

    def load(self) -> FlowData:
        files = tuple(self._source_file(name) for name in (RECORDS, *NAMED_FLOWS))
        records = _find_connections(self._records())
        names = self._names(records)
        rows = _find_classes(records.join(names, on="row", how="left", maintain_order="left"))
        rows = rows.with_columns(flow_id=pl.format("{}:{}", pl.lit(RECORDS), "row"))
        rows = join_records(rows.drop("row"))
        is_attack = pl.col("attack_class") != AttackClass.BENIGN
        campaigns = name_episodes(rows.filter(is_attack & pl.col("is_scored")))
        labels = rows.select("flow_id", "label", "attack_class", "is_scored")
        return FlowData(
            flows=rows.select(*FLOWS),
            labels=labels.join(campaigns, on="flow_id", how="left").select(*LABELS),
            files=files,
        )

    def _source_file(self, name: str) -> SourceFile:
        path = self.folder / name
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return SourceFile(name, digest, pl.scan_csv(path).select(pl.len()).collect().item())

    def _records(self) -> pl.DataFrame:
        """All records in order of time. The source is still the sender of their first packet."""
        start, end = (pl.col(f"bidirectional_{time}_seen_ms") * 1_000 for time in ("first", "last"))
        columns = {
            "start_us": start,
            "end_us": end,
            "duration_us": end - start,
            "src_addr": pl.col("src_ip"),
            "src_port": pl.col("src_port"),
            "dst_addr": pl.col("dst_ip"),
            "dst_port": pl.col("dst_port"),
            "protocol": pl.col("protocol"),
            "fwd_packets": pl.col("src2dst_packets"),
            "fwd_bytes": pl.col("src2dst_bytes"),
            "bwd_packets": pl.col("dst2src_packets"),
            "bwd_bytes": pl.col("dst2src_bytes"),
            "source_rule": _source_rule(),
        }
        return (
            pl.scan_csv(self.folder / RECORDS, row_index_name="row")
            .select(
                "row",
                *(column.cast(FLOWS[name]).alias(name) for name, column in columns.items()),
                turned=_turned(),
            )
            .sort("start_us", "row")
            .collect(engine="streaming")
        )

    def _names(self, records: pl.DataFrame) -> pl.DataFrame:
        """The name of the flow that each record is a piece of. Records without one are missing."""
        ends = {
            "src_addr": pl.col("Src IP"),
            "src_port": pl.col("Src Port"),
            "dst_addr": pl.col("Dst IP"),
            "dst_port": pl.col("Dst Port"),
            "protocol": pl.col("Protocol"),
        }
        start = pl.col("Timestamp").str.to_datetime(time_unit="us").cast(pl.Int64)
        flows = pl.scan_csv([self.folder / name for name in NAMED_FLOWS]).select(
            *(column.cast(FLOWS[name]).alias(name) for name, column in ends.items()),
            flow_start_us=start,
            flow_end_us=start + pl.col("Flow Duration"),
            label=pl.col("Label"),
        )
        shared_us = pl.min_horizontal("end_us", "flow_end_us") - pl.max_horizontal(
            "start_us", "flow_start_us"
        )
        # Attacks first, then the longest time in common. The other two only settle a tie.
        order = (pl.col("label") == BENIGN, -pl.col("shared_us"), "flow_start_us", "label")
        # The second archive has protocol 0 for everything except these three.
        protocol = pl.col("protocol")
        as_named = pl.when(protocol.is_in([ICMP, TCP, UDP])).then(protocol).otherwise(0)
        return (
            _with_pair(records.lazy().select("row", "start_us", "end_us", *ends))
            .with_columns(protocol=as_named.cast(FLOWS["protocol"]))
            .join(_with_pair(flows), on=PAIR)
            .with_columns(shared_us=shared_us)
            .filter(pl.col("shared_us") >= -GAP_US)
            .group_by("row")
            .agg(pl.col("label").sort_by(*order).first())
            .collect(engine="streaming")
        )


def _has_syn(side: str) -> pl.Expr:
    return (pl.col("protocol") == TCP) & (pl.col(f"{side}_syn_packets") > 0)


def _one_low_port() -> pl.Expr:
    answered = pl.col("dst2src_packets") > 0
    is_usable = (pl.col("protocol") == TCP) | ((pl.col("protocol") == UDP) & answered)
    return is_usable & ((pl.col("src_port") < 1024) != (pl.col("dst_port") < 1024))


def _source_rule() -> pl.Expr:
    """The rule for a record that begins a connection."""
    return (
        pl.when(_has_syn("src2dst") | _has_syn("dst2src"))
        .then(pl.lit(SourceRule.SYN))
        .when(_one_low_port())
        .then(pl.lit(SourceRule.PORT))
        .otherwise(pl.lit(SourceRule.FIRST_PACKET))
    )


def _turned() -> pl.Expr:
    """Whether the source of a record that begins a connection is the end that the file calls dst."""
    src_had_ack, dst_had_ack = (
        pl.col(f"{side}_ack_packets") == pl.col(f"{side}_packets")
        for side in ("src2dst", "dst2src")
    )
    return (
        pl.when(_has_syn("src2dst"))
        .then(src_had_ack & ~(_has_syn("dst2src") & dst_had_ack))
        .when(_has_syn("dst2src"))
        .then(~dst_had_ack)
        .when(_one_low_port())
        .then(pl.col("src_port") < pl.col("dst_port"))
        .otherwise(pl.lit(value=False))
    )


def _with_pair(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Add the two ends in an order that is the same for both directions."""
    src_is_high = (pl.col("src_addr") > pl.col("dst_addr")) | (
        (pl.col("src_addr") == pl.col("dst_addr")) & (pl.col("src_port") > pl.col("dst_port"))
    )
    ends = {}
    for part in ("addr", "port"):
        src, dst = pl.col(f"src_{part}"), pl.col(f"dst_{part}")
        ends[f"low_{part}"] = pl.when(src_is_high).then(dst).otherwise(src)
        ends[f"high_{part}"] = pl.when(src_is_high).then(src).otherwise(dst)
    return rows.with_columns(**ends)


def _find_connections(records: pl.DataFrame) -> pl.DataFrame:
    """Number the connections, and give every record the source of the first one in its connection.

    The number of a connection is the row of its first record. Records must be in order of time.
    """
    pause = pl.col("start_us") - pl.col("end_us").shift(1).over(PAIR)
    goes_on = (
        pl.col("protocol").is_in([TCP, UDP])
        & (pl.col("source_rule") != SourceRule.SYN)
        & (pause <= CONNECTION_PAUSE_US)
    )
    turned = pl.any_horizontal(
        pl.col(f"src_{part}")
        != pl.when("turned").then(f"dst_{part}").otherwise(f"src_{part}").first().over("connection")
        for part in ("addr", "port")
    )
    either_way = (
        ("src_addr", "dst_addr"),
        ("src_port", "dst_port"),
        ("fwd_packets", "bwd_packets"),
        ("fwd_bytes", "bwd_bytes"),
    )
    return (
        _with_pair(records.lazy())
        .with_columns(begins=~goes_on.fill_null(value=False))
        .with_columns(connection=pl.when("begins").then("row").forward_fill().over(PAIR))
        .drop("begins", *PAIR[1:])
        .with_columns(turned=turned, source_rule=pl.col("source_rule").first().over("connection"))
        .with_columns(
            pl.when("turned").then(other).otherwise(name).alias(name)
            for names in either_way
            for name, other in (names, reversed(names))
        )
        .drop("turned")
        .cast({"connection": FLOWS["connection"]})
        .collect()
    )


def _find_classes(rows: pl.DataFrame) -> pl.DataFrame:
    """A record without a name gets that of the record before it in the same connection."""
    label = pl.col("label").forward_fill().over("connection").fill_null(NO_NAME)
    rows = rows.with_columns(label)
    attack = pl.col("label").str.strip_suffix(ATTEMPTED)
    unknown = rows.filter(~attack.is_in(list(CLASSES)))["label"].unique().sort().to_list()
    if unknown:
        raise ValueError(f"no class for the labels {unknown}, see CLASSES in cic_ids2017.py")
    return rows.with_columns(
        attack_class=attack.replace_strict(CLASSES, return_dtype=LABELS["attack_class"]),
        is_scored=(pl.col("label") != NO_NAME) & ~pl.col("label").str.ends_with(ATTEMPTED),
    )
