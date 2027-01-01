"""What each host did in a window, and what the whole window did. The protocol defines each number."""

from collections.abc import Iterator

import polars as pl

from gnnid.acquisition.tables import FEATURES

_ROLES = {"source": ("src_addr", "dst_addr"), "destination": ("dst_addr", "src_addr")}
_MEANS = tuple(f"mean_{name}" for name in FEATURES)

HOST_STATISTICS = tuple(
    f"as_{role}_{name}"
    for role in _ROLES
    for name in ("flows", "peers", "ports", "unanswered", *_MEANS)
)
WINDOW_TOTALS = ("flows", "sources", "destinations", "ports", "unanswered", *_MEANS)


def host_statistics(flows: pl.DataFrame) -> pl.DataFrame:
    """One row per window and host, with the columns HOST_STATISTICS."""
    as_source, as_destination = (
        flows.group_by("window", host=host)
        .agg(pl.col(peer).n_unique().alias("peers"), *_of_any_flows())
        .rename(lambda name, role=role: name if name in _KEY else f"as_{role}_{name}")
        for role, (host, peer) in _ROLES.items()
    )
    both = as_source.join(as_destination, on=_KEY, how="full", coalesce=True)
    return both.select(*_KEY, pl.col(*HOST_STATISTICS).cast(pl.Float64).fill_null(0))


def window_totals(flows: pl.DataFrame) -> pl.DataFrame:
    """One row per window, with the columns WINDOW_TOTALS."""
    return (
        flows.group_by("window")
        .agg(
            pl.col("src_addr").n_unique().alias("sources"),
            pl.col("dst_addr").n_unique().alias("destinations"),
            *_of_any_flows(),
        )
        .select("window", pl.col(*WINDOW_TOTALS).cast(pl.Float64))
    )


_KEY = ("window", "host")


def _of_any_flows() -> Iterator[pl.Expr]:
    yield pl.len().alias("flows")
    yield pl.col("dst_port").n_unique().alias("ports")
    yield (pl.col("bwd_packets") == 0).mean().alias("unanswered")
    yield pl.col(*FEATURES).mean().name.prefix("mean_")
