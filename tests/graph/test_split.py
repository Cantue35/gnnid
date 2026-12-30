from itertools import pairwise
from random import Random

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from gnnid.acquisition.tables import AttackClass, FlowData
from gnnid.graph.split import assign_parts, split_held_out, split_known_attacks
from gnnid.graph.split_manifest import Part, Segment, SplitManifest
from tests.tables import attack, flow, flow_data

TRAINING, VALIDATION, TEST = Part.TRAINING, Part.VALIDATION, Part.TEST


def spans(manifest: SplitManifest) -> list[tuple[int, Part, int, int]]:
    return [(s.block, s.part, s.first_window, s.last_window) for s in manifest.segments]


def two_campaigns() -> FlowData:
    """One benign flow a minute in minutes 0 to 39, and two campaigns, worked out by hand.

    Campaign a has one flow a minute in minutes 5 to 24, campaign b in minutes 30 to 33. Five quiet
    minutes lie between them (25 to 29), so block 0 ends with minute 26 and block 1 begins with 27.
    """
    benign = [flow(minute) for minute in range(40)]
    a = [attack(minute, "a") for minute in range(5, 25)]
    b = [attack(minute, "b", "botnet") for minute in range(30, 34)]
    return flow_data([*reversed(a), *benign, *b])


@pytest.mark.tc("TC-04")
def test_known_attacks_are_cut_at_70_and_85_percent_of_their_flows() -> None:
    manifest = split_known_attacks(two_campaigns())
    # Of the 20 flows of a, number 14 is in minute 19 and number 17 in minute 22. The minutes 18, 21
    # and 26 stay empty. Campaign b is too short to be cut, so its block is training.
    assert spans(manifest) == [
        (0, TRAINING, 0, 17),
        (0, VALIDATION, 19, 20),
        (0, TEST, 22, 25),
        (1, TRAINING, 27, 39),
    ]
    assert manifest.kept == {
        TRAINING: {"benign": 18 + 13, "dos": 13, "botnet": 4},
        VALIDATION: {"benign": 2, "dos": 2},
        TEST: {"benign": 4, "dos": 3},
    }
    assert manifest.dropped_in_empty_windows == {
        TRAINING: {"benign": 1, "dos": 1},
        VALIDATION: {"benign": 1, "dos": 1},
        TEST: {"benign": 1},
    }
    assert manifest.campaigns_not_tested == ("b",)


def test_an_attack_only_in_the_window_before_the_next_block_is_not_enough_to_test() -> None:
    # The cuts fall into minutes 12 and 15, and minute 15 has to stay empty before campaign b.
    rows = [attack(minute, "a") for minute in [*range(10), *[12] * 6, *[15] * 4]]
    rows += [attack(minute, "b") for minute in range(16, 36)]
    manifest = split_known_attacks(
        flow_data([{**row, "src_port": i} for i, row in enumerate(rows)])
    )
    assert spans(manifest)[0] == (0, TRAINING, 0, 15)
    assert manifest.campaigns_not_tested == ("a",)


def test_held_out_attacks_are_in_no_other_part() -> None:
    rows = [flow(minute) for minute in range(60)]
    rows += [attack(minute, "scan-1", "reconnaissance") for minute in (5, 6)]
    rows += [attack(minute, "flood", "dos") for minute in (20, 21)]
    rows += [attack(minute, "bot", "botnet") for minute in (35, 36)]
    rows += [attack(minute, "scan-2", "reconnaissance") for minute in (50, 51)]
    manifest = split_held_out(
        flow_data(rows), test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS
    )
    # 13 quiet minutes between neighbours: 6 go to the earlier block and 7 to the later one.
    assert spans(manifest) == [
        (0, TEST, 0, 11),
        (1, VALIDATION, 13, 26),
        (2, TRAINING, 28, 41),
        (3, TEST, 43, 59),
    ]
    assert {part: set(counts) for part, counts in manifest.kept.items()} == {
        TRAINING: {"benign", "botnet"},
        VALIDATION: {"benign", "dos"},
        TEST: {"benign", "reconnaissance"},
    }


def test_a_class_that_overlaps_a_held_out_class_is_held_out_too() -> None:
    rows = [flow(minute) for minute in range(60)]
    rows += [attack(minute, "scan", "reconnaissance") for minute in (5, 6)]
    rows += [attack(minute, "bot-1", "botnet") for minute in (6, 7)]
    rows += [attack(minute, "bot-2", "botnet") for minute in (20, 21)]
    rows += [attack(minute, "flood", "dos") for minute in (35, 36)]
    rows += [attack(minute, "guessing", "brute_force") for minute in (50, 51)]
    data = flow_data(rows)
    manifest = split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)
    assert set(manifest.kept[TEST]) == {"benign", "reconnaissance", "botnet"}
    assert set(manifest.kept[TRAINING]) == {"benign", "brute_force"}
    with pytest.raises(ValueError, match="cannot be separated"):
        split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.BOTNET)


def test_a_flow_that_runs_into_the_next_part_is_dropped_and_counted() -> None:
    # One attack flow a minute, so validation begins with minute 14 and the test with minute 17.
    rows = [attack(minute, "a", seconds=240 if minute == 10 else 1) for minute in range(20)]
    just_before, long, last = flow(10, 239), flow(3, 9_999), flow(19, 9_999)
    data = flow_data([*rows, just_before, long, last])
    manifest = split_known_attacks(data)
    assert spans(manifest) == [(0, TRAINING, 0, 12), (0, VALIDATION, 14, 15), (0, TEST, 17, 19)]
    assert manifest.dropped_still_running == {
        TRAINING: {"benign": 1, "dos": 1},
        VALIDATION: {},
        TEST: {},
    }
    kept = set(assign_parts(data, manifest)["flow_id"])
    assert kept & {"small:10", "small:20", "small:21", "small:22"} == {"small:20", "small:22"}


def test_duplicates_are_removed_first_and_near_duplicates_are_counted() -> None:
    rows = [attack(minute, "a", seconds=1 + minute) for minute in range(20)]
    rows += [flow(1), flow(1), flow(18), flow(18, fwd_bytes=999)]
    data = flow_data(rows)
    manifest = split_known_attacks(data)
    assert manifest.exact_duplicates_removed == 1
    kept = assign_parts(data, manifest)["flow_id"].to_list()
    assert "small:20" in kept
    assert "small:21" not in kept
    # flow(18) equals flow(1) except for its time. The attack flows differ in their duration.
    assert manifest.test_flows_with_near_duplicate_in_training == 1


def test_a_split_is_refused_for_other_flows() -> None:
    data = two_campaigns()
    manifest = split_known_attacks(data)
    shorter = FlowData(data.flows[1:], data.labels[1:], data.files)
    with pytest.raises(ValueError, match="not the flows that split 'known-attacks' was made from"):
        assign_parts(shorter, manifest)


@pytest.mark.parametrize(
    ("segments", "message"),
    [
        ([(0, TRAINING, 0, 5), (0, TEST, 6, 9)], "no empty window"),
        ([(0, TRAINING, 0, 5), (1, TRAINING, 5, 9)], "no empty window"),
        ([(0, VALIDATION, 0, 5), (0, TRAINING, 7, 9)], "out of order"),
    ],
)
def test_a_manifest_with_touching_or_unordered_parts_is_invalid(
    segments: list[tuple[int, Part, int, int]], message: str
) -> None:
    valid = split_known_attacks(two_campaigns()).model_dump()
    valid["segments"] = [
        Segment(block=block, part=part, first_window=first, last_window=last)
        for block, part, first, last in segments
    ]
    with pytest.raises(ValidationError, match=message):
        SplitManifest(**valid)


@settings(max_examples=50, deadline=None)
@given(
    st.lists(
        st.tuples(st.integers(0, 30), st.integers(1, 40), st.sampled_from(["dos", "botnet"])),
        min_size=1,
        max_size=5,
    ),
    st.randoms(use_true_random=False),
)
def test_no_window_is_in_two_parts_and_no_flow_reaches_the_next_part(
    campaigns: list[tuple[int, int, str]], random: Random
) -> None:
    rows, minute = [], 0
    for number, (quiet, length, attack_class) in enumerate(campaigns):
        minute += quiet
        rows += [attack(minute + i, f"{number}", attack_class) for i in range(length)]
        minute += length
    rows += [flow(m, seconds=random.choice([1, 59, 60, 130, 600])) for m in range(minute + 5)]
    random.shuffle(rows)
    data = flow_data(rows)
    split = assign_parts(data, split_known_attacks(data)).join(data.flows, on="flow_id")

    assert split["flow_id"].is_unique().all()
    parts = (
        split.group_by("window")
        .agg(
            pl.col("part").n_unique().alias("parts"), pl.col("part").first(), pl.col("end_us").max()
        )
        .sort("window")
    )
    assert parts["parts"].max() == 1
    for before, after in pairwise(parts.iter_rows(named=True)):
        if before["part"] != after["part"]:
            assert after["window"] - before["window"] >= 2
            assert before["end_us"] < after["window"] * 60_000_000
