"""Small artificial traffic that exposes mistakes in the rest of the system.

It has attacks of several kinds, rows out of order, exact duplicates, unanswered flows, a host that
talks to itself, flows that last longer than a window, connections of an hour that are cut into many
records, and flows that are not scored. The scans can only be found by what a host does: each flow looks like normal traffic, but
one host contacts many others within a minute.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import polars as pl

from gnnid.acquisition.tables import (
    FLOWS,
    LABELS,
    NO_NAME,
    AttackClass,
    FlowData,
    SourceFile,
    SourceRule,
)
from gnnid.common.seeds import generator

MINUTE_US = 60_000_000
START_US = 1_767_571_200_000_000  # 5 January 2026, 00:00 UTC
MINUTES = 210

# Address ranges reserved for documentation (RFC 5737).
CLIENTS = [f"192.0.2.{i}" for i in range(1, 41)]
SERVERS = [f"198.51.100.{i}" for i in range(1, 31)]
OUTSIDE = "203.0.113.1"

BENIGN_PER_MINUTE = 60
SCAN_TARGETS = 20
FLOOD_PER_MINUTE = 30
GUESSES_PER_MINUTE = 15
DUPLICATES = 50
SELF_FLOWS = 3
LONG_CONNECTIONS = 5
RECORDS_PER_LONG_CONNECTION = 30
RECORD_MINUTES = 2
ATTEMPT_MINUTES = range(195, 200)  # the last minutes of guessing-1
ATTEMPTS_PER_MINUTE = 5
FLOWS_WITHOUT_NAME = 30


@dataclass(frozen=True)
class Campaign:
    name: str
    attack_class: AttackClass
    first_minute: int
    minutes: int = 40


# Ten quiet minutes lie before, between and after the campaigns.
CAMPAIGNS = (
    Campaign("scan-1", AttackClass.RECONNAISSANCE, 10),
    Campaign("flood-1", AttackClass.DOS, 60),
    Campaign("scan-2", AttackClass.RECONNAISSANCE, 110),
    Campaign("guessing-1", AttackClass.BRUTE_FORCE, 160),
)


BENIGN_LABELS = (
    pl.lit("Normal").alias("label"),
    pl.lit(AttackClass.BENIGN, LABELS["attack_class"]).alias("attack_class"),
    pl.lit(value=True).alias("is_scored"),
    pl.lit(None, pl.String).alias("campaign"),
)


@dataclass(frozen=True)
class SyntheticFlows:
    """Generates the traffic.

    With `outside_attacker`, one address sends every attack flow and nothing else, as in many public
    datasets, so the address alone gives the label away. Otherwise the attacks come from a different
    client every minute, and these clients also send normal traffic.
    """

    seed: int
    outside_attacker: bool = False

    def load(self) -> FlowData:
        attacks = [self._attack(campaign) for campaign in CAMPAIGNS]
        parts = [self._benign(), *attacks, self._not_scored()]
        rng = generator(self.seed, "synthetic: order and duplicates")
        short = sum(map(len, parts))
        long = np.repeat(np.arange(LONG_CONNECTIONS), RECORDS_PER_LONG_CONNECTION)
        rows = pl.concat([*parts, self._long_connections()]).with_columns(
            connection=pl.Series(np.concatenate([np.arange(short), short + long]))
        )
        rows = pl.concat([rows, rows[rng.choice(len(rows), DUPLICATES, replace=False)]])
        rows = rows[rng.permutation(len(rows))]
        digest = hashlib.sha256(rows.write_csv().encode("utf-8")).hexdigest()
        rows = rows.with_columns(flow_id=pl.format("synthetic:{}", pl.int_range(pl.len())))
        return FlowData(
            flows=rows.select(*FLOWS),
            labels=rows.select(*LABELS),
            files=(SourceFile("synthetic", digest, len(rows)),),
        )

    def _benign(self) -> pl.DataFrame:
        rng = generator(self.seed, "synthetic: benign")
        minute = np.repeat(np.arange(MINUTES), BENIGN_PER_MINUTE)
        src = rng.choice(CLIENTS, len(minute))
        dst = rng.choice(SERVERS, len(minute))
        dst[:SELF_FLOWS] = src[:SELF_FLOWS]
        return _rows(rng, minute, src, dst).with_columns(BENIGN_LABELS)

    def _long_connections(self) -> pl.DataFrame:
        rng = generator(self.seed, "synthetic: long connections")
        records = np.arange(RECORDS_PER_LONG_CONNECTION)
        last_start = MINUTES - RECORDS_PER_LONG_CONNECTION * RECORD_MINUTES
        connections = [
            _rows(
                rng,
                rng.integers(last_start) + records * RECORD_MINUTES,
                str(rng.choice(CLIENTS)),
                str(rng.choice(SERVERS)),
            ).with_columns(
                pl.col("src_port", "dst_port").first(),
                duration_us=pl.lit(RECORD_MINUTES * MINUTE_US - 1, pl.Int64),
            )
            for _ in range(LONG_CONNECTIONS)
        ]
        return pl.concat(connections).with_columns(
            BENIGN_LABELS,
            start_us=pl.col("start_us") // MINUTE_US * MINUTE_US,
            end_us=pl.col("start_us") // MINUTE_US * MINUTE_US + pl.col("duration_us"),
        )

    def _not_scored(self) -> pl.DataFrame:
        """Scans without an effect, while passwords are guessed, and flows that have no name."""
        rng = generator(self.seed, "synthetic: not scored")
        minute = np.repeat(ATTEMPT_MINUTES, ATTEMPTS_PER_MINUTE)
        attacker = OUTSIDE if self.outside_attacker else rng.choice(CLIENTS, len(minute))
        attempts = _rows(rng, minute, attacker, rng.choice(SERVERS, len(minute)))
        minute = rng.integers(MINUTES, size=FLOWS_WITHOUT_NAME)
        src, dst = (rng.choice(hosts, len(minute)) for hosts in (CLIENTS, SERVERS))
        rows = pl.concat([attempts, _rows(rng, minute, src, dst)]).with_columns(BENIGN_LABELS)
        is_attempt = pl.int_range(pl.len()) < len(attempts)
        scan = pl.lit(AttackClass.RECONNAISSANCE, LABELS["attack_class"])
        return rows.with_columns(
            label=pl.when(is_attempt).then(pl.lit("scan - Attempted")).otherwise(pl.lit(NO_NAME)),
            attack_class=pl.when(is_attempt).then(scan).otherwise("attack_class"),
            is_scored=pl.lit(value=False),
        )

    def _attack(self, campaign: Campaign) -> pl.DataFrame:
        rng = generator(self.seed, f"synthetic: {campaign.name}")
        first = campaign.first_minute
        minutes = [
            self._attack_minute(rng, campaign.attack_class, minute)
            for minute in range(first, first + campaign.minutes)
        ]
        return pl.concat(minutes).with_columns(
            label=pl.lit(campaign.name.rsplit("-", 1)[0]),
            attack_class=pl.lit(campaign.attack_class, LABELS["attack_class"]),
            is_scored=pl.lit(value=True),
            campaign=pl.lit(campaign.name),
        )

    def _attack_minute(
        self, rng: np.random.Generator, attack_class: AttackClass, minute: int
    ) -> pl.DataFrame:
        attacker = OUTSIDE if self.outside_attacker else str(rng.choice(CLIENTS))
        if attack_class is AttackClass.RECONNAISSANCE:
            targets = rng.choice(SERVERS, SCAN_TARGETS, replace=False)
            return _rows(rng, np.full(SCAN_TARGETS, minute), attacker, targets)

        server = str(rng.choice(SERVERS))
        if attack_class is AttackClass.DOS:
            flood = _rows(rng, np.full(FLOOD_PER_MINUTE, minute), attacker, server)
            return flood.with_columns(
                end_us="start_us",
                duration_us=pl.lit(0, pl.Int64),
                fwd_packets=pl.lit(1, pl.Int64),
                bwd_packets=pl.lit(0, pl.Int64),
                fwd_bytes=pl.lit(60, pl.Int64),
                bwd_bytes=pl.lit(0, pl.Int64),
            )

        guesses = _rows(rng, np.full(GUESSES_PER_MINUTE, minute), attacker, server)
        packets = pl.Series(rng.integers(11, 14, GUESSES_PER_MINUTE), dtype=pl.Int64)
        return guesses.with_columns(
            dst_port=pl.lit(22, pl.UInt16),
            fwd_packets=packets,
            bwd_packets=packets,
            fwd_bytes=packets * 90,
            bwd_bytes=packets * 80,
        )


def _rows(
    rng: np.random.Generator, minute: np.ndarray, src: np.ndarray | str, dst: np.ndarray | str
) -> pl.DataFrame:
    """One flow per entry of `minute`, with the behaviour of normal traffic."""
    n = len(minute)
    start = START_US + minute * MINUTE_US + rng.integers(0, MINUTE_US, n)
    # Half of the flows last less than half a second, and about 1 in 250 longer than a minute.
    duration = np.exp(rng.normal(np.log(500_000), 1.8, n)).astype(np.int64)
    fwd_packets = 1 + rng.poisson(6, n)
    bwd_packets = np.where(rng.random(n) < 0.05, 0, 1 + rng.poisson(8, n))
    columns = {
        "start_us": start,
        "end_us": start + duration,
        "src_addr": np.broadcast_to(src, n),
        "dst_addr": np.broadcast_to(dst, n),
        "src_port": rng.integers(49_152, 65_536, n),
        "dst_port": rng.choice([53, 80, 443], n),
        "protocol": np.full(n, 6),
        "source_rule": [SourceRule.SYN] * n,
        "duration_us": duration,
        "fwd_packets": fwd_packets,
        "bwd_packets": bwd_packets,
        "fwd_bytes": fwd_packets * rng.integers(60, 600, n),
        "bwd_bytes": bwd_packets * rng.integers(60, 1_400, n),
    }
    return pl.DataFrame(columns, schema_overrides={name: FLOWS[name] for name in columns})
