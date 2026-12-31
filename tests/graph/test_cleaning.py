from gnnid.graph.cleaning import remove_exact_duplicates
from tests.tables import attack, flow, flow_data


def test_only_rows_that_are_equal_in_every_column_are_removed() -> None:
    data = flow_data(
        [
            flow(5),
            flow(5),  # equal to the first in every column
            flow(6),  # another time
            flow(5, fwd_bytes=181),  # another value
            attack(5, "a"),  # another label
            flow(5),  # equal to the first again
        ]
    )
    unique = remove_exact_duplicates(data)
    assert unique.flows["flow_id"].to_list() == ["small:0", "small:2", "small:3", "small:4"]
    assert unique.labels["flow_id"].to_list() == ["small:0", "small:2", "small:3", "small:4"]
    assert len(data.flows) == 6


def test_connections_that_share_an_exact_duplicate_become_one() -> None:
    data = flow_data(
        [
            flow(1, connection=7),
            # Equal to the one before in every column of the source, so 7 and 5 are one connection.
            flow(1, connection=5, source_rule="port"),
            flow(2, connection=5),
            flow(2, connection=3),  # and so are 5 and 3
            flow(3, connection=7),  # has no duplicate itself
            flow(4, connection=9),  # the same addresses, but nothing equal
        ]
    )
    unique = remove_exact_duplicates(data)
    assert unique.flows["flow_id"].to_list() == ["small:0", "small:2", "small:4", "small:5"]
    assert unique.flows["connection"].to_list() == [3, 3, 3, 9]
