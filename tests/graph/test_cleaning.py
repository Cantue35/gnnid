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
