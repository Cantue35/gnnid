"""Compares two models on the same test flows, from their stored predictions (E12)."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from gnnid.common.metrics import BENIGN, Frozen
from gnnid.common.seeds import generator
from gnnid.evaluation.results_table import MIN_SEEDS, setting_of
from gnnid.evaluation.run_record import RunRecord, hash_predictions

WINDOWS_PER_STRETCH = 10
# If one model is ahead in all of k stretches, chance alone does that in 2 / 2**k of all cases. From
# six on, this is below 5 %.
MIN_STRETCHES_WITH_ATTACKS = 6
DRAWS = 1_000
PERCENT = (2.5, 97.5)
NO_CLEAR_DIFFERENCE = "no clear difference"


class Comparison(Frozen):
    """The average precision of the first model minus that of the second, with its 95 % interval."""

    difference: float
    low: float
    high: float
    stretches: int
    stretches_with_attacks: int

    def verdict(self, first: str, second: str) -> str:
        if self.stretches_with_attacks < MIN_STRETCHES_WITH_ATTACKS:
            return "too few stretches with attacks to say"
        if self.low <= 0 <= self.high:
            return NO_CLEAR_DIFFERENCE
        return f"ahead: {first if self.low > 0 else second}"


def compare_runs(
    first: Sequence[RunRecord], second: Sequence[RunRecord], folder: Path
) -> Comparison:
    """Compare all runs of one model on a split with those of another. Predictions are in `folder`."""
    runs = [*first, *second]
    if len({setting_of(run) for run in runs}) != 1:
        raise ValueError("these runs differ in more than the model and the seed")
    seeds, others = (sorted(run.seed for run in of_model) for of_model in (first, second))
    if seeds != others or len(set(seeds)) < max(len(seeds), MIN_SEEDS):
        raise ValueError(f"both models need the same {MIN_SEEDS} seeds or more: {seeds}, {others}")
    flows, _ = _predictions(runs[0], folder)

    def mean_score(of_model: Sequence[RunRecord]) -> np.ndarray:
        total = np.zeros(len(flows))
        for run in of_model:
            others, score = _predictions(run, folder)
            if not others.equals(flows):
                raise ValueError("the predictions are not of the same flows in the same order")
            total += score
        # The sum depends a little on the order of the seeds. Without these last digits, flows with
        # the same mean have the same score.
        return (total[scored] / len(of_model)).astype(np.float32)

    scored = flows["is_scored"].to_numpy()
    windows = flows["window"].to_numpy()[scored]
    is_attack = flows["attack_class"].to_numpy()[scored] != BENIGN
    return compare(windows, is_attack, mean_score(first), mean_score(second))


def compare(
    windows: np.ndarray, is_attack: np.ndarray, first: np.ndarray, second: np.ndarray
) -> Comparison:
    """Each argument has one entry per scored flow. The last two are scores averaged over the seeds."""
    stretch = np.unique(windows, return_inverse=True)[1] // WINDOWS_PER_STRETCH
    n = int(stretch.max()) + 1
    has_attack, has_benign = (np.bincount(stretch, some, n) > 0 for some in (is_attack, ~is_attack))
    if not has_attack.any() or not has_benign.any():
        raise ValueError("a comparison needs both attack flows and benign flows")
    rng = generator(0, "paired comparison")
    precisions = [_AveragePrecision(stretch, is_attack, score) for score in (first, second)]
    differences = []
    while len(differences) < DRAWS:
        times = np.bincount(rng.integers(n, size=n), minlength=n)  # how often each stretch is drawn
        if times[has_attack].any() and times[has_benign].any():
            differences.append(precisions[0](times) - precisions[1](times))
    once = np.ones(n, dtype=int)
    low, high = np.percentile(differences, PERCENT)
    return Comparison(
        difference=precisions[0](once) - precisions[1](once),
        low=low,
        high=high,
        stretches=n,
        stretches_with_attacks=int(has_attack.sum()),
    )


class _AveragePrecision:
    """Average precision if every stretch counts a given number of times. It sorts only once."""

    def __init__(self, stretch: np.ndarray, is_attack: np.ndarray, score: np.ndarray) -> None:
        order = np.argsort(-score, kind="stable")
        self._stretch, self._is_attack = stretch[order], is_attack[order]
        # Flows with the same score count together, so only the last one of each score matters.
        self._last = np.flatnonzero(np.append(np.diff(score[order]) != 0, True))

    def __call__(self, times: np.ndarray) -> float:
        weight = times[self._stretch]
        flagged = np.cumsum(weight)[self._last]
        attacks = np.cumsum(weight * self._is_attack)[self._last]
        precision = attacks / np.maximum(flagged, 1)
        return float(np.sum(np.diff(attacks, prepend=0) * precision) / attacks[-1])


def _predictions(run: RunRecord, folder: Path) -> tuple[pl.DataFrame, np.ndarray]:
    table = pl.read_parquet((folder / run.file_name).with_suffix(".parquet"))
    score = table["attack_score"].to_numpy()
    if hash_predictions(table["predicted"].to_numpy(), score) != run.predictions_sha256:
        raise ValueError(f"the predictions next to {run.file_name} are not those of this run")
    return table.select("flow_id", "window", "attack_class", "is_scored"), score
