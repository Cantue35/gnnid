from dataclasses import replace
from itertools import pairwise
from random import Random

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from gnnid.acquisition.synthetic import LONG_CONNECTIONS, SyntheticFlows
from gnnid.acquisition.tables import AttackClass, FlowData, SourceFile
from gnnid.graph.split import assign_parts, split_held_out, split_known_attacks
from gnnid.graph.split_manifest import Part, Segment, SplitManifest
from tests.tables import Row, attack, attempt, flow, flow_data

TRAINING, VALIDATION, TEST = Part.TRAINING, Part.VALIDATION, Part.TEST


def spans(manifest: SplitManifest) -> list[tuple[int, Part, int, int]]:
    return [(s.block, s.part, s.first_window, s.last_window) for s in manifest.segments]


def two_campaigns(*others: Row) -> FlowData:
    """One benign flow a minute in minutes 0 to 39, and two campaigns, worked out by hand.

    Campaign a has one flow a minute in minutes 5 to 24, campaign b in minutes 30 to 33. Five quiet
    minutes lie between them (25 to 29), so block 0 ends with minute 26 and block 1 begins with 27.
    """
    benign = [flow(minute) for minute in range(40)]
    a = [attack(minute, "a") for minute in range(5, 25)]
    b = [attack(minute, "b", "botnet") for minute in range(30, 34)]
    return flow_data([*reversed(a), *benign, *b, *others])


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


def test_flows_that_are_not_scored_move_no_block_and_no_cut() -> None:
    before = split_known_attacks(two_campaigns())
    manifest = split_known_attacks(
        two_campaigns(
            attempt(2, "dos"),
            attempt(16, "dos", seconds=400),  # runs into validation, so it is dropped
            *(attempt(24, "dos", src_port=port) for port in range(9)),
            attempt(27, "web_attack"),
            flow(20, is_scored=False),
        )
    )
    assert (manifest.segments, manifest.kept) == (before.segments, before.kept)
    assert manifest.dropped_in_empty_windows == before.dropped_in_empty_windows
    assert manifest.dropped_still_running == before.dropped_still_running
    assert manifest.kept_not_scored == {
        TRAINING: {"dos": 1, "web_attack": 1},
        VALIDATION: {"benign": 1},
        TEST: {"dos": 9},
    }
    assert manifest.windows_left_out == {TRAINING: 0, VALIDATION: 0, TEST: 0}


def test_the_cuts_are_exact_for_90_flows() -> None:
    # 70 % of 90 is 63 and 85 % is 76.5. A cut computed with 0.7 * 90 = 62.99 would start too early.
    manifest = split_known_attacks(flow_data([attack(minute, "a") for minute in range(90)]))
    assert spans(manifest) == [(0, TRAINING, 0, 61), (0, VALIDATION, 63, 74), (0, TEST, 76, 89)]


@pytest.mark.parametrize(
    ("block", "why"),
    [
        (
            [attack(minute, "a", src_port=i) for i, minute in enumerate([*range(10), *[12] * 10])],
            "the cuts fall into the same minute",
        ),
        (
            [attack(minute, "a", seconds=400) for minute in range(20)],
            "every attack flow of the validation part runs into the test",
        ),
        (
            [
                *(attack(minute, "a") for minute in range(16)),
                *(attack(minute, "b", "botnet") for minute in range(15, 20)),
            ],
            "campaign b would be in the test but not in training",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_block_that_cannot_be_tested_goes_to_training(block: list[Row], why: str) -> None:
    del why
    can_be_tested = [attack(minute, "c") for minute in range(60, 80)]
    manifest = split_known_attacks(flow_data([*block, *can_be_tested]))
    assert {part for number, part, *_ in spans(manifest) if number == 0} == {TRAINING}
    assert "a" in manifest.campaigns_not_tested
    assert "c" not in manifest.campaigns_not_tested


def test_a_split_that_tests_no_attack_is_refused() -> None:
    too_short = [attack(minute, "a") for minute in range(4)]
    with pytest.raises(ValueError, match="no attack can be tested"):
        split_known_attacks(flow_data([*too_short, flow(30)]))


def test_a_campaign_inside_a_longer_one_does_not_end_the_block() -> None:
    rows = [attack(minute, "long") for minute in range(30)]
    rows += [attack(minute, "short", "botnet") for minute in (3, 4)]
    rows += [attack(minute, "next", "brute_force") for minute in (12, 40)]
    assert len({s.block for s in split_known_attacks(flow_data(rows)).segments}) == 1


def test_a_campaign_with_two_classes_stays_in_one_block() -> None:
    rows = [attack(minute, "a", "reconnaissance") for minute in range(5, 10)]
    rows += [attack(minute, "a", "botnet") for minute in range(25, 30)]
    rows += [attack(minute, "b", "dos") for minute in (50, 51)]
    rows += [attack(minute, "c", "brute_force") for minute in (70, 71)]
    manifest = split_held_out(
        flow_data(rows), test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS
    )
    assert set(manifest.kept[TEST]) == {"reconnaissance", "botnet"}
    assert set(manifest.kept[TRAINING]) == {"brute_force"}


def four_campaigns(*others: Row) -> FlowData:
    """One benign flow a minute, small:0 to small:59, and four short campaigns of three classes."""
    rows = [flow(minute) for minute in range(60)]
    rows += [attack(minute, "scan-1", "reconnaissance") for minute in (5, 6)]
    rows += [attack(minute, "flood", "dos") for minute in (20, 21)]
    rows += [attack(minute, "bot", "botnet") for minute in (35, 36)]
    rows += [attack(minute, "scan-2", "reconnaissance") for minute in (50, 51)]
    return flow_data([*rows, *others])


def test_held_out_attacks_are_in_no_other_part() -> None:
    manifest = split_held_out(
        four_campaigns(), test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS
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


def test_windows_with_attempts_of_a_held_out_attack_leave_the_other_parts() -> None:
    data = four_campaigns(
        attempt(36, "reconnaissance"),  # the bot of this minute leaves with it
        attempt(30, "reconnaissance"),
        attempt(30, "dos"),
        attempt(16, "reconnaissance"),
        attempt(8, "dos"),
        flow(16, seconds=900),  # it also runs into the next part, but its window has left before
        attempt(27, "reconnaissance"),  # the window is empty anyway
        attempt(7, "reconnaissance"),  # in the part of its attack
        attempt(38, "botnet"),  # an attack that is not held out
        flow(39, is_scored=False),  # no name, so no attack
    )
    manifest = split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)
    # The parts are as above: test to minute 11, validation 13 to 26, training 28 to 41, then test.
    assert manifest.held_out == {"dos": VALIDATION, "reconnaissance": TEST}
    assert manifest.windows_left_out == {TRAINING: 2, VALIDATION: 1, TEST: 1}
    assert manifest.dropped_in_windows_left_out == {
        TRAINING: {"benign": 2, "botnet": 1},
        VALIDATION: {"benign": 2},
        TEST: {"benign": 1},
    }
    assert manifest.dropped_still_running[VALIDATION] == {}
    assert manifest.dropped_in_empty_windows[VALIDATION] == {"benign": 1}
    assert manifest.kept_not_scored == {
        TRAINING: {"benign": 1, "botnet": 1},
        VALIDATION: {},
        TEST: {"reconnaissance": 1},
    }
    kept = set(assign_parts(data, manifest)["window"])
    assert set(range(60)) - kept == {8, 12, 16, 27, 30, 36, 42}


def test_attempts_of_an_attack_that_is_held_out_with_another_leave_too() -> None:
    rows = [attack(5, "scan", "reconnaissance"), attack(5, "bot", "botnet")]
    rows += [attack(20, "flood", "dos"), attack(40, "guessing", "brute_force")]
    data = flow_data([*rows, attempt(41, "botnet")])
    manifest = split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)
    assert manifest.windows_left_out[TRAINING] == 1


def test_attempts_alone_do_not_make_a_test() -> None:
    attempts = [attempt(minute, "dos") for minute in (5, 6, 50, 51)]  # every scan leaves with them
    data = four_campaigns(*attempts, attempt(8, "reconnaissance"))
    with pytest.raises(ValueError, match="no attack is left for the test part"):
        split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)


def test_classes_that_share_a_block_are_held_out_together() -> None:
    rows = [attack(minute, "scan", "reconnaissance") for minute in (5, 6)]
    rows += [attack(minute, "bot-1", "botnet") for minute in (6, 7)]
    rows += [attack(minute, "bot-2", "botnet") for minute in (20, 21)]
    rows += [attack(minute, "web", "web_attack") for minute in (21, 22)]
    rows += [attack(minute, "flood", "dos") for minute in (35, 36)]
    rows += [attack(minute, "guessing", "brute_force") for minute in (50, 51)]
    data = flow_data(rows)
    # The scan brings the botnet, and the botnet brings the web attack from another block.
    manifest = split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)
    assert set(manifest.kept[TEST]) == {"reconnaissance", "botnet", "web_attack"}
    assert set(manifest.kept[TRAINING]) == {"brute_force"}
    with pytest.raises(ValueError, match="cannot be separated"):
        split_held_out(data, test=AttackClass.RECONNAISSANCE, validation=AttackClass.WEB_ATTACK)


@pytest.mark.parametrize(
    ("scan_minutes", "others", "part"),
    [
        ((10, 12), ["dos"], "training"),
        ((10,), ["dos", "botnet"], "test"),  # minute 10 stays empty before the next block
    ],
)
def test_a_held_out_split_needs_an_attack_in_every_part(
    scan_minutes: tuple[int, ...], others: list[str], part: str
) -> None:
    rows = [attack(minute, "scan", "reconnaissance") for minute in scan_minutes]
    for i, attack_class in enumerate(others):
        first = max(scan_minutes) + 1 + 20 * i
        rows += [attack(minute, attack_class, attack_class) for minute in (first, first + 5)]
    with pytest.raises(ValueError, match=f"no attack is left for the {part} part"):
        split_held_out(flow_data(rows), test=AttackClass.RECONNAISSANCE, validation=AttackClass.DOS)


def test_a_flow_that_runs_past_a_whole_block_into_another_part_is_dropped() -> None:
    rows = [attack(minute, "a", "dos") for minute in (0, 1)]
    rows += [attack(minute, "b", "botnet") for minute in (10, 11)]
    rows += [attack(minute, "c", "brute_force") for minute in (20, 21)]
    rows += [attack(minute, "d", "reconnaissance") for minute in (40, 41)]
    # Blocks a and b are training, c is validation from minute 16 on. The benign flow lasts to 17.
    rows.append(flow(2, 15 * 60))
    manifest = split_held_out(flow_data(rows), AttackClass.RECONNAISSANCE, AttackClass.BRUTE_FORCE)
    assert manifest.dropped_still_running[TRAINING] == {"benign": 1}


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


def test_all_kept_records_of_a_connection_are_in_one_part() -> None:
    # As above: training ends with minute 12, validation is 14 to 15, and the test begins with 17.
    rows = [attack(minute, "a") for minute in range(20)]
    rows += [flow(minute, connection=100) for minute in (3, 11, 18)]  # the last one is in the test
    rows += [flow(minute, connection=101) for minute in (4, 14)]  # the last one is in validation
    rows += [flow(minute, connection=102) for minute in (5, 12)]  # both are in training
    rows += [flow(minute) for minute in (6, 19)]  # the same addresses, but two connections
    data = flow_data(rows)
    manifest = split_known_attacks(data)
    assert spans(manifest) == [(0, TRAINING, 0, 12), (0, VALIDATION, 14, 15), (0, TEST, 17, 19)]
    assert manifest.dropped_still_running[TRAINING] == {"benign": 3}
    kept = (
        assign_parts(data, manifest).filter(pl.col("flow_id").str.contains(r":2\d")).sort("flow_id")
    )
    assert dict(kept.select("flow_id", "part").iter_rows()) == {
        "small:22": TEST,
        "small:24": VALIDATION,
        "small:25": TRAINING,
        "small:26": TRAINING,
        "small:27": TRAINING,
        "small:28": TEST,
    }


def test_an_exact_duplicate_does_not_separate_a_connection() -> None:
    # Validation begins with minute 14 and the test with 17. Flows 20 and 21 are equal, but the
    # importer gave them different numbers. The connection goes on in the test, with the second one.
    rows = [attack(minute, "a") for minute in range(20)]
    rows += [flow(3, connection=999), flow(3, connection=100), flow(18, connection=100)]
    data = flow_data(rows)
    manifest = split_known_attacks(data)
    assert manifest.dropped_still_running[TRAINING] == {"benign": 1}
    kept = set(assign_parts(data, manifest)["flow_id"])
    assert kept & {"small:20", "small:21", "small:22"} == {"small:22"}


def test_long_connections_of_the_synthetic_traffic_stay_together() -> None:
    data = SyntheticFlows(seed=0).load()
    alone = replace(data, flows=data.flows.with_columns(connection=pl.int_range(pl.len())))
    in_two_parts = []
    for numbered in (data, alone):
        split = assign_parts(numbered, split_known_attacks(numbered))
        parts = split.join(data.flows, on="flow_id").group_by("connection").n_unique()["part"]
        in_two_parts.append(int((parts > 1).sum()))
    assert in_two_parts[0] == 0
    assert in_two_parts[1] == LONG_CONNECTIONS  # so the traffic can show this mistake


def test_exact_duplicates_are_removed_before_every_split() -> None:
    rows = [attack(minute, "a", "dos") for minute in range(20)]
    rows += [attack(minute, "b", "brute_force") for minute in (40, 41)]
    rows += [attack(minute, "c", "botnet") for minute in (60, 61)]
    rows += [flow(1), flow(1), flow(1), attack(2, "a", "dos")]
    data = flow_data(rows)
    held_out = split_held_out(data, AttackClass.BRUTE_FORCE, AttackClass.BOTNET)
    for manifest in (split_known_attacks(data), held_out):
        assert manifest.exact_duplicates_removed == 3
        assert manifest.kept[TRAINING]["benign"] == 1
        kept = set(assign_parts(data, manifest)["flow_id"])
        assert kept & {"small:2", "small:24", "small:25", "small:26", "small:27"} == {
            "small:2",
            "small:24",
        }


def test_near_duplicates_in_the_test_are_counted() -> None:
    rows = [attack(minute, "a", seconds=2 + minute) for minute in range(20)]
    # In minute 18 the first equals the flow of minute 1 except for its time. The second has other
    # bytes, and the third has another label.
    rows += [flow(1), flow(18), flow(18, fwd_bytes=999), attack(18, "a", label="DoS")]
    rows += [flow(minute, label="no name", is_scored=False) for minute in (1, 18)]
    manifest = split_known_attacks(flow_data(rows))
    assert manifest.test_flows_with_near_duplicate_in_training == 1


def test_a_split_is_refused_for_other_flows() -> None:
    data = two_campaigns()
    manifest = split_known_attacks(data)
    changed = data.flows.with_columns(start_us=pl.col("start_us") + 1, end_us=pl.col("end_us") + 1)
    moved = data.flows.with_columns(
        start_us=pl.col("start_us") + 60_000_000, end_us=pl.col("end_us") + 60_000_000
    )
    other_file = SourceFile("small", "1" * 64, data.files[0].rows)
    assert len(assign_parts(data, manifest)) > 0
    assert len(assign_parts(FlowData(changed, data.labels, data.files), manifest)) > 0
    for other in (
        FlowData(data.flows[1:], data.labels[1:], data.files),
        FlowData(moved, data.labels, data.files),
        FlowData(data.flows, data.labels, (other_file,)),
    ):
        with pytest.raises(ValueError, match="not the flows that split 'known-attacks' was made"):
            assign_parts(other, manifest)


def test_the_order_of_the_rows_changes_nothing() -> None:
    data = flow_data([flow(3), flow(3), *(attack(minute, "a") for minute in range(20))])
    turned = FlowData(data.flows.reverse(), data.labels.reverse(), data.files)
    manifest = split_known_attacks(data)
    assert split_known_attacks(turned) == manifest
    assert (
        assign_parts(turned, manifest)
        .sort("flow_id")
        .equals(assign_parts(data, manifest).sort("flow_id"))
    )


@pytest.mark.parametrize(
    ("segments", "message"),
    [
        ([(0, TRAINING, 0, 5), (0, TEST, 6, 9)], "no empty window"),
        ([(0, TRAINING, 0, 5), (1, TRAINING, 5, 9)], "no empty window"),
        ([(0, VALIDATION, 0, 5), (0, TRAINING, 7, 9)], "out of order"),
        ([(0, TRAINING, 0, 12), (0, VALIDATION, 14, 3), (0, TEST, 5, 19)], "ends before it starts"),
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


@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.tuples(st.integers(-20, 30), st.integers(1, 40), st.sampled_from(["dos", "botnet"])),
        min_size=1,
        max_size=5,
    ),
    st.randoms(use_true_random=False),
)
def test_no_window_is_in_two_parts_and_no_flow_reaches_the_next_part(
    campaigns: list[tuple[int, int, str]], random: Random
) -> None:
    """Campaigns may follow each other, overlap, or lie inside another one."""
    rows, minute, seconds = [], 0, [1, 59, 60, 130, 600]
    for number, (quiet, length, attack_class) in enumerate(campaigns):
        first = max(0, minute + quiet)
        rows += [
            attack(first + i, str(number), attack_class, random.choice(seconds))
            for i in range(length)
        ]
        minute = first + length
    # One more class at the end leaves something to train on when botnets are held out.
    rows += [attack(minute + 100 + i, "last", "brute_force") for i in range(30)]
    rows += [attack(minute + 200 + i, "scan", "reconnaissance") for i in range(30)]
    rows += [
        flow(m, random.choice(seconds), connection=random.choice([-m, -m // 9]))
        for m in range(1, minute + 235)
    ]
    random.shuffle(rows)
    data = flow_data(rows)
    held_out = split_held_out(data, AttackClass.RECONNAISSANCE, AttackClass.BRUTE_FORCE)
    for manifest in (split_known_attacks(data), held_out):
        split = assign_parts(data, manifest).join(data.flows, on="flow_id")
        assert split["flow_id"].is_unique().all()
        assert (split.group_by("connection").n_unique()["part"] == 1).all()
        windows = (
            split.group_by("window")
            .agg(pl.col("part").unique(), pl.col("end_us").max())
            .sort("window")
        )
        assert (windows["part"].list.len() == 1).all()
        for before, after in pairwise(windows.iter_rows(named=True)):
            if before["part"] != after["part"]:
                assert after["window"] - before["window"] >= 2
        for part in Part:
            other = windows.filter(pl.col("part").list.first() != part)
            for window in windows.filter(pl.col("part").list.first() == part).iter_rows(named=True):
                later = other.filter(pl.col("window") > window["window"])["window"]
                assert later.is_empty() or window["end_us"] < later[0] * 60_000_000
