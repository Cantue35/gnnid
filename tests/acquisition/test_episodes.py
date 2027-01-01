import polars as pl

from gnnid.acquisition.episodes import name_episodes
from tests.tables import MINUTE_US


def test_an_attack_that_returns_after_half_an_hour_gets_a_new_name() -> None:
    starts = {
        "scan": [0, 29 * MINUTE_US, 59 * MINUTE_US - 1, 89 * MINUTE_US - 1],
        "flood": [70 * MINUTE_US],  # it does not fill the break of the scan
    }
    rows = [(f"{label}:{i}", label, at) for label in starts for i, at in enumerate(starts[label])]
    flows = pl.DataFrame(rows, schema=["flow_id", "label", "start_us"], orient="row")
    found = dict(name_episodes(flows.reverse()).rows())
    # The breaks are 29 minutes, 30 minutes less a microsecond, and exactly 30 minutes.
    assert found == {
        "scan:0": "scan-1",
        "scan:1": "scan-1",
        "scan:2": "scan-1",
        "scan:3": "scan-2",
        "flood:0": "flood-1",
    }
