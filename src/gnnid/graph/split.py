"""Splits flows by time. docs/evaluation-protocol.md defines window, block, part and campaign."""

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from gnnid.acquisition.tables import AttackClass, FlowData
from gnnid.graph.cleaning import remove_exact_duplicates
from gnnid.graph.split_manifest import VERSION, Counts, Part, Segment, SplitManifest, hash_flow_ids

# Where validation and test begin, as a share of the attack flows of a block.
CUTS = (0.70, 0.85)

KEPT, EMPTY_WINDOW, STILL_RUNNING = "kept", "empty window", "still running"


@dataclass(frozen=True)
class Block:
    """The windows around one campaign, or around several that share a window."""

    first_window: int
    last_window: int
    attack_classes: frozenset[str]


def split_known_attacks(data: FlowData, window_seconds: int = 60) -> SplitManifest:
    """Cut every block in time, so that each attack is in training, validation and test.

    A block that is too short for that goes to training as a whole.
    """
    unique = remove_exact_duplicates(data)
    attacks = _with_window(unique, window_seconds).drop_nulls("campaign")
    segments = [
        segment
        for number, block in enumerate(find_blocks(unique, window_seconds))
        for segment in _cut_in_time(number, block, attacks["window"])
    ]
    return _manifest("known-attacks", data, unique, segments, window_seconds)


def split_held_out(
    data: FlowData, test: AttackClass, validation: AttackClass, window_seconds: int = 60
) -> SplitManifest:
    """Give whole blocks to one part, so that the attacks in the test are new to the model.

    A class that shares a block with a held-out class is held out with it. Otherwise the test would
    mix known and unknown attacks.
    """
    unique = remove_exact_duplicates(data)
    blocks = find_blocks(unique, window_seconds)
    tested, validated = _held_out_together(blocks, test), _held_out_together(blocks, validation)
    if tested & validated:
        raise ValueError(f"{test} and {validation} cannot be separated, they share a block")

    def part(block: Block) -> Part:
        if block.attack_classes & tested:
            return Part.TEST
        return Part.VALIDATION if block.attack_classes & validated else Part.TRAINING

    segments = [
        Segment(
            block=number,
            part=part(block),
            first_window=block.first_window,
            last_window=block.last_window,
        )
        for number, block in enumerate(blocks)
    ]
    if {segment.part for segment in segments} != set(Part):
        raise ValueError("no attack is left for training")
    return _manifest(f"held-out-{test}", data, unique, segments, window_seconds)


def assign_parts(data: FlowData, manifest: SplitManifest) -> pl.DataFrame:
    """The split table: `flow_id`, `window`, `block` and `part` of every flow that is kept."""
    flows = remove_exact_duplicates(data).flows
    placed = _place(flows, manifest.segments, manifest.window_seconds)
    split = placed.filter(pl.col("fate") == KEPT).drop("fate")
    if _hash_parts(split) != manifest.flow_ids_sha256:
        raise ValueError(f"these are not the flows that split {manifest.name!r} was made from")
    return split


def find_blocks(data: FlowData, window_seconds: int) -> list[Block]:
    """Cover the whole recording with one block per group of campaigns that share a window."""
    rows = _with_window(data, window_seconds)
    campaigns = (
        rows.drop_nulls("campaign")
        .group_by("campaign", "attack_class")
        .agg(first=pl.col("window").min(), last=pl.col("window").max())
        .sort("first", "campaign")
    )
    if campaigns.is_empty():
        raise ValueError("there is no attack in this data")
    is_apart = pl.col("first") > pl.col("last").cum_max().shift(1)
    groups = (
        campaigns.with_columns(group=is_apart.fill_null(value=True).cum_sum())
        .group_by("group")
        .agg(pl.col("first").min(), pl.col("last").max(), "attack_class")
        .sort("first")
    )
    quiet_windows = pl.col("first").shift(-1) - pl.col("last") - 1
    ends = groups.select(pl.col("last") + quiet_windows // 2)["last"].drop_nulls().to_list()
    starts = [rows.select(pl.col("window").min()).item(), *(end + 1 for end in ends)]
    ends.append(rows.select(pl.col("window").max()).item())
    return [
        Block(first_window=start, last_window=end, attack_classes=frozenset(classes))
        for start, end, classes in zip(starts, ends, groups["attack_class"], strict=True)
    ]


def _with_window(data: FlowData, window_seconds: int) -> pl.DataFrame:
    window = pl.col("start_us") // (window_seconds * 1_000_000)
    return data.flows.with_columns(window=window).join(data.labels, on="flow_id")


def _cut_in_time(number: int, block: Block, attack_windows: pl.Series) -> list[Segment]:
    first, last = block.first_window, block.last_window
    attacks = attack_windows.filter(attack_windows.is_between(first, last)).sort()
    validation, test = (attacks[int(cut * len(attacks))] for cut in CUTS)
    spans = {
        Part.TRAINING: (first, validation - 1),
        Part.VALIDATION: (validation, test - 1),
        Part.TEST: (test, last),
    }
    # Every part may lose its last window to the next one, so an attack only there is not enough.
    if not all(attacks.is_between(start, end - 1).any() for start, end in spans.values()):
        spans = {Part.TRAINING: (first, last)}
    return [
        Segment(block=number, part=part, first_window=span[0], last_window=span[1])
        for part, span in spans.items()
    ]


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
    """End a segment one window earlier if the next one follows at once and has another part."""
    separated = []
    for segment, following in zip(segments, [*segments[1:], None], strict=True):
        last = segment.last_window
        if following and following.part != segment.part and following.first_window == last + 1:
            last -= 1
        separated.append(segment.model_copy(update={"last_window": last}))
    return separated


def _place(flows: pl.DataFrame, segments: Sequence[Segment], window_seconds: int) -> pl.DataFrame:
    """The segment of every flow, and its fate: kept, or why it is dropped.

    A dropped flow is listed under the part that loses it.
    """
    window_us = window_seconds * 1_000_000
    next_part_us = [
        next(
            (s.first_window * window_us for s in segments[i:] if s.part != segment.part),
            None,
        )
        for i, segment in enumerate(segments)
    ]
    table = pl.DataFrame(
        [segment.model_dump() for segment in segments],
        schema_overrides={"part": pl.Enum(Part)},
    ).with_columns(next_part_us=pl.Series(next_part_us, dtype=pl.Int64))
    fate = (
        pl.when(pl.col("window") > pl.col("last_window"))
        .then(pl.lit(EMPTY_WINDOW))
        .when(pl.col("end_us") >= pl.col("next_part_us"))
        .then(pl.lit(STILL_RUNNING))
        .otherwise(pl.lit(KEPT))
    )
    return (
        flows.select("flow_id", "end_us", window=pl.col("start_us") // window_us)
        .sort("window", maintain_order=True)
        .join_asof(table, left_on="window", right_on="first_window", strategy="backward")
        .select("flow_id", "window", "block", "part", fate=fate)
    )


def _manifest(
    name: str,
    data: FlowData,
    unique: FlowData,
    segments: Sequence[Segment],
    window_seconds: int,
) -> SplitManifest:
    segments = _leave_empty_windows(segments)
    placed = _place(unique.flows, segments, window_seconds).join(unique.labels, on="flow_id")
    kept = placed.filter(pl.col("fate") == KEPT)
    tested = kept.filter(pl.col("part") == Part.TEST)["campaign"]
    return SplitManifest(
        name=name,
        version=VERSION,
        files=data.files,
        window_seconds=window_seconds,
        segments=tuple(segments),
        kept=_count(placed, KEPT),
        dropped_in_empty_windows=_count(placed, EMPTY_WINDOW),
        dropped_still_running=_count(placed, STILL_RUNNING),
        exact_duplicates_removed=len(data.flows) - len(unique.flows),
        test_flows_with_near_duplicate_in_training=_near_duplicates(unique, kept),
        campaigns_not_tested=tuple(
            sorted(set(unique.labels["campaign"].drop_nulls()) - set(tested.drop_nulls()))
        ),
        flow_ids_sha256=_hash_parts(kept),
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
    same = [c for c in data.flows.columns if c not in ("flow_id", "start_us", "end_us")]
    rows = data.flows.join(kept.select("flow_id", "part", "label"), on="flow_id")
    training = rows.filter(pl.col("part") == Part.TRAINING)
    test = rows.filter(pl.col("part") == Part.TEST)
    return len(test.join(training, on=[*same, "label"], how="semi"))


def _hash_parts(split: pl.DataFrame) -> dict[Part, str]:
    return {part: hash_flow_ids(split.filter(pl.col("part") == part)["flow_id"]) for part in Part}
