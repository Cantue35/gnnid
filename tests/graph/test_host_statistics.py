import polars as pl

from gnnid.graph.host_statistics import (
    HOST_STATISTICS,
    WINDOW_TOTALS,
    host_statistics,
    window_totals,
)
from tests.tables import flow, flow_data

A, B, C = "192.0.2.1", "192.0.2.2", "192.0.2.3"
SECOND = 1_000_000


def flows() -> pl.DataFrame:
    def one(seconds: int, src: str, dst: str, port: int, *numbers: int) -> dict[str, object]:
        names = ("fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes")
        values = dict(zip(names, numbers, strict=True))
        return flow(1, seconds, src_addr=src, dst_addr=dst, dst_port=port, **values)

    rows = [
        one(1, A, B, 80, 2, 0, 100, 0),  # no answer
        one(3, A, B, 80, 4, 2, 300, 50),
        one(2, A, C, 443, 6, 4, 200, 100),
        one(6, C, C, 443, 8, 2, 400, 10),  # to itself
        # In the next window, with an empty answer, which is an answer all the same.
        one(1, B, A, 22, 1, 1, 1, 0),
        one(1, C, A, 22, 1, 1, 1, 0),
    ]
    return flow_data(rows).flows.with_columns(window=pl.Series([1, 1, 1, 1, 2, 2]))


def test_host_statistics_worked_out_by_hand() -> None:
    found = {(row["window"], row["host"]): row for row in host_statistics(flows()).to_dicts()}
    nothing = [0.0] * 9
    # Flows, peers, ports, share without an answer, then the means: duration, packets, bytes.
    expected = {
        (1, A): [3, 2, 2, 1 / 3, 2 * SECOND, 4, 2, 200, 50, *nothing],
        (1, B): [*nothing, 2, 1, 1, 1 / 2, 2 * SECOND, 3, 1, 200, 25],
        (1, C): [1, 1, 1, 0, 6 * SECOND, 8, 2, 400, 10, 2, 2, 1, 0, 4 * SECOND, 7, 3, 300, 55],
        (2, A): [*nothing, 2, 2, 1, 0, SECOND, 1, 1, 1, 0],
        (2, B): [1, 1, 1, 0, SECOND, 1, 1, 1, 0, *nothing],
        (2, C): [1, 1, 1, 0, SECOND, 1, 1, 1, 0, *nothing],
    }
    assert {key: [row[name] for name in HOST_STATISTICS] for key, row in found.items()} == expected


def test_window_totals_worked_out_by_hand() -> None:
    first, second = window_totals(flows()).sort("window").select(WINDOW_TOTALS).rows()
    # Flows, sources, destinations, ports, share without an answer, then the means as above.
    assert first == (4, 2, 2, 2, 1 / 4, 3 * SECOND, 5, 2, 250, 40)
    assert second == (2, 2, 1, 1, 0, SECOND, 1, 1, 1, 0)
