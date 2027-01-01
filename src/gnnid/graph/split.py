"""Splits flows by time. docs/evaluation-protocol.md defines window, block, part and campaign."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from gnnid.acquisition.tables import AttackClass, FlowData
from gnnid.graph.cleaning import remove_exact_duplicates
from gnnid.graph.split_manifest import VERSION, Counts, Part, Segment, SplitManifest

# Where validation and test begin, in percent of the attack flows of a block.
CUTS = (70, 85)

KEPT, EMPTY_WINDOW, LEFT_OUT, STILL_RUNNING = "kept", "empty window", "left out", "still running"


@dataclass(frozen=True)
class Block:
    """The windows around one campaign, or around several that share a window."""

    first_window: int
    last_window: int
    attack_classes: frozenset[str]


@dataclass(frozen=True)
class _Plan:
    """What decides where a flow goes."""

    segments: Sequence[Segment]
    held_out: Mapping[str, Part]
    window_seconds: int


def split_known_attacks(data: FlowData, window_seconds: int = 60) -> SplitManifest:
    """Cut every block in time, so that each attack is in training, validation and test.

    A block for which that fails goes to training as a whole. If none is left, there is no split.
    """
    flows = _times_and_labels(remove_exact_duplicates(data), window_seconds)
    blocks = find_blocks(flows)
    attack_windows = flows.drop_nulls("campaign")["window"].sort()
    cut = [_cut_in_time(number, block, attack_windows) for number, block in enumerate(blocks)]
    testable = _testable_blocks(
        _place(flows, _Plan([segment for block in cut for segment in block], {}, window_seconds))
    )
    if not testable:
        raise ValueError(
            "no attack can be tested: each block lacks one in training, validation or test, or has "
            "a campaign in its test that is not in its training; check the times and the campaigns"
        )
    segments = [
        segment
        for number, block in enumerate(blocks)
        for segment in (cut[number] if number in testable else [_whole(number, block)])
    ]
    return _manifest("known-attacks", data, flows, _Plan(segments, {}, window_seconds))


def split_held_out(
    data: FlowData, test: AttackClass, validation: AttackClass, window_seconds: int = 60
) -> SplitManifest:
    """Give whole blocks to one part, so that the attacks in the test are new to the model.

    A class that shares a block with a held-out class is held out with it. Otherwise the test would
    mix known and unknown attacks. Windows in which a held-out class has flows that are not scored
    leave the other parts.
    """
    flows = _times_and_labels(remove_exact_duplicates(data), window_seconds)
    blocks = find_blocks(flows)
    tested, validated = _held_out_together(blocks, test), _held_out_together(blocks, validation)
    if tested & validated:
        raise ValueError(f"{test} and {validation} cannot be separated, they share a block")

    held_out = dict.fromkeys(tested, Part.TEST) | dict.fromkeys(validated, Part.VALIDATION)

    def part(block: Block) -> Part:
        # All classes of a block are held out together, so any of them tells the part.
        return held_out.get(next(iter(block.attack_classes)), Part.TRAINING)

    segments = [_whole(number, block, part(block)) for number, block in enumerate(blocks)]
    plan = _Plan(segments, held_out, window_seconds)
    manifest = _manifest(f"held-out-{test}", data, flows, plan)
    for name, counts in manifest.kept.items():
        if not set(counts) - {AttackClass.BENIGN}:
            raise ValueError(f"no attack is left for the {name} part")
    return manifest


def assign_parts(data: FlowData, manifest: SplitManifest) -> pl.DataFrame:
    """The split table: `flow_id`, `window`, `block` and `part` of every flow that is kept."""
    flows = _times_and_labels(remove_exact_duplicates(data), manifest.window_seconds)
    plan = _Plan(manifest.segments, manifest.held_out, manifest.window_seconds)
    placed = _place(flows, plan)
    if data.files != manifest.files or _hash_placement(placed) != manifest.placement_sha256:
        raise ValueError(f"these are not the flows that split {manifest.name!r} was made from")
    return placed.filter(pl.col("fate") == KEPT).select("flow_id", "window", "block", "part")


def find_blocks(flows: pl.DataFrame) -> list[Block]:
    """Cover the whole recording with one block per group of campaigns that share a window."""
    campaigns = (
        flows.drop_nulls("campaign")
        .group_by("campaign")
        .agg(
            pl.col("attack_class").unique(),
            first=pl.col("window").min(),
            last=pl.col("window").max(),
        )
        .sort("first", "campaign")
    )
    if campaigns.is_empty():
        raise ValueError("there is no attack in this data")
    is_apart = pl.col("first") > pl.col("last").cum_max().shift(1)
    groups = (
        campaigns.with_columns(group=is_apart.fill_null(value=True).cum_sum())
        .group_by("group")
        .agg(pl.col("first").min(), pl.col("last").max(), pl.col("attack_class").explode())
        .sort("first")
    )
    quiet_windows = pl.col("first").shift(-1) - pl.col("last") - 1
    ends = groups.select(pl.col("last") + quiet_windows // 2)["last"].drop_nulls().to_list()
    starts = [flows.select(pl.col("window").min()).item(), *(end + 1 for end in ends)]
    ends.append(flows.select(pl.col("window").max()).item())
    return [
        Block(first_window=start, last_window=end, attack_classes=frozenset(classes))
        for start, end, classes in zip(starts, ends, groups["attack_class"], strict=True)
    ]


def _times_and_labels(data: FlowData, window_seconds: int) -> pl.DataFrame:
    """Only the columns that decide the split, because the tables can be large."""
    times = data.flows.select(
        "flow_id",
        window=pl.col("start_us") // (window_seconds * 1_000_000),
        connection_end_us=pl.col("end_us").max().over("connection"),
    )
    return times.join(data.labels.drop("label"), on="flow_id")


def _whole(number: int, block: Block, part: Part = Part.TRAINING) -> Segment:
    return Segment(
        block=number, part=part, first_window=block.first_window, last_window=block.last_window
    )


def _cut_in_time(number: int, block: Block, attack_windows: pl.Series) -> list[Segment]:
    inside = attack_windows.is_between(block.first_window, block.last_window)
    attacks = attack_windows.filter(inside)
    validation, test = (attacks[len(attacks) * percent // 100] for percent in CUTS)
    spans = {
        Part.TRAINING: (block.first_window, validation - 1),
        Part.VALIDATION: (validation, test - 1),
        Part.TEST: (test, block.last_window),
    }
    return [
        Segment(block=number, part=part, first_window=first, last_window=last)
        for part, (first, last) in spans.items()
    ]


def _testable_blocks(placed: pl.DataFrame) -> set[int]:
    """Blocks with an attack in every part, whose test has only campaigns that training has too."""
    campaigns = (
        placed.filter(pl.col("fate") == KEPT)
        .drop_nulls("campaign")
        .group_by("block", "part")
        .agg(pl.col("campaign").unique())
    )
    found = {(block, Part(part)): set(names) for block, part, names in campaigns.iter_rows()}
    return {
        block
        for block, _ in found
        if all((block, part) in found for part in Part)
        and found[block, Part.TEST] <= found[block, Part.TRAINING]
    }


def _held_out_together(blocks: Sequence[Block], attack_class: AttackClass) -> frozenset[str]:
    """The class, and every class that shares a block with it, directly or through a third one."""
    together = frozenset({str(attack_class)})
    while True:
        sharing = [block.attack_classes for block in blocks if block.attack_classes & together]
        larger = together.union(*sharing)
        if larger == together:
            return together
        together = larger


def _leave_empty_windows(segments: Sequence[Segment]) -> list[Segment]:
    """End a segment one window earlier if the next one follows at once and has another part.

    A segment of a single window then ends before it starts: it holds nothing.
    """
    separated = []
    for segment, following in zip(segments, [*segments[1:], None], strict=True):
        last = segment.last_window
        if following and following.part != segment.part and following.first_window == last + 1:
            last = max(last, segment.first_window) - 1
        separated.append(segment.model_copy(update={"last_window": last}))
    return separated


def _place(flows: pl.DataFrame, plan: _Plan) -> pl.DataFrame:
    """Add the block and part of every flow, and its fate: kept, or why it is dropped.

    A flow counts as running for as long as its connection, so all records of a connection that are
    kept are in one part. A dropped flow is listed under the part that loses it.
    """
    segments = _leave_empty_windows(plan.segments)
    window_us = plan.window_seconds * 1_000_000
    next_part_us = [
        next((s.first_window * window_us for s in segments[i:] if s.part != segment.part), None)
        for i, segment in enumerate(segments)
    ]
    table = pl.DataFrame(
        [segment.model_dump() for segment in segments], schema_overrides={"part": pl.Enum(Part)}
    ).with_columns(next_part_us=pl.Series(next_part_us, dtype=pl.Int64))
    part_of_class = pl.col("attack_class").replace_strict(
        plan.held_out, default=None, return_dtype=pl.Enum(Part)
    )
    # The blocks put scored flows into the part of their class, so these are flows without a score.
    is_misplaced = part_of_class != pl.col("part")
    fate = (
        pl.when(pl.col("window") > pl.col("last_window"))
        .then(pl.lit(EMPTY_WINDOW))
        .when(is_misplaced.any().over("window"))
        .then(pl.lit(LEFT_OUT))
        .when(pl.col("connection_end_us") >= pl.col("next_part_us"))
        .then(pl.lit(STILL_RUNNING))
        .otherwise(pl.lit(KEPT))
    )
    return (
        flows.sort("window")
        .join_asof(table, left_on="window", right_on="first_window", strategy="backward")
        .with_columns(fate=fate)
        .drop("first_window", "last_window", "next_part_us")
    )


def _manifest(name: str, data: FlowData, flows: pl.DataFrame, plan: _Plan) -> SplitManifest:
    placed = _place(flows, plan)
    left_out = placed.filter(pl.col("fate") == LEFT_OUT).unique(["part", "window"])
    scored, not_scored = placed.filter("is_scored"), placed.filter(~pl.col("is_scored"))
    kept = scored.filter(pl.col("fate") == KEPT)
    tested = kept.filter(pl.col("part") == Part.TEST)["campaign"]
    return SplitManifest(
        name=name,
        version=VERSION,
        files=data.files,
        window_seconds=plan.window_seconds,
        segments=tuple(_leave_empty_windows(plan.segments)),
        held_out=dict(sorted(plan.held_out.items())),
        windows_left_out={part: int((left_out["part"] == part).sum()) for part in Part},
        kept=_count(scored, KEPT),
        kept_not_scored=_count(not_scored, KEPT),
        dropped_in_empty_windows=_count(scored, EMPTY_WINDOW),
        dropped_in_windows_left_out=_count(scored, LEFT_OUT),
        dropped_still_running=_count(scored, STILL_RUNNING),
        exact_duplicates_removed=len(data.flows) - len(flows),
        test_flows_with_near_duplicate_in_training=_near_duplicates(data, kept),
        campaigns_not_tested=tuple(
            sorted(set(flows["campaign"].drop_nulls()) - set(tested.drop_nulls()))
        ),
        placement_sha256=_hash_placement(placed),
    )


def _count(placed: pl.DataFrame, fate: str) -> Counts:
    counted = (
        placed.filter(pl.col("fate") == fate)
        .group_by("part", "attack_class")
        .len()
        .sort("part", "attack_class")
    )
    counts: Counts = {part: {} for part in Part}
    for part, attack_class, flows in counted.iter_rows():
        counts[Part(part)][attack_class] = flows
    return counts


def _near_duplicates(data: FlowData, kept: pl.DataFrame) -> int:
    """How many test flows equal a training flow in everything except their times."""
    own = ("flow_id", "start_us", "end_us", "connection")
    same = [name for name in data.flows.columns if name not in own]
    # As in cleaning.py: only rows with an equal hash in the other part are compared in full.
    hashes = data.flows.select("flow_id", hash=data.flows.select(same).hash_rows())
    test, training = (
        hashes.join(kept.filter(pl.col("part") == part), on="flow_id", how="semi")
        for part in (Part.TEST, Part.TRAINING)
    )
    test, training = (
        data.flows.join(some.join(others, on="hash", how="semi"), on="flow_id", how="semi").join(
            data.labels.select("flow_id", "label"), on="flow_id"
        )
        for some, others in ((test, training), (training, test))
    )
    return len(test.join(training, on=[*same, "label"], how="semi"))


def _hash_placement(placed: pl.DataFrame) -> str:
    """A hash of where every flow went, dropped ones included, whatever the order of the rows."""
    digest = hashlib.sha256()
    rows = placed.select("flow_id", "window", "block", "part", "fate")
    order = rows["flow_id"].arg_sort()
    for first in range(0, len(order), 1_000_000):
        some = rows[order[first : first + 1_000_000]]
        digest.update(some.write_csv(include_header=False).encode("utf-8"))
    return digest.hexdigest()
