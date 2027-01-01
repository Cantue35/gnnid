from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gnnid.common.metrics import measure_at
from gnnid.common.seeds import generator
from gnnid.evaluation.comparison import Comparison, compare, compare_runs
from gnnid.evaluation.run_record import RunRecord, hash_predictions
from tests.evaluation.equal_models import share_with_zero
from tests.evaluation.test_results_table import CHANGED_CODE, OTHER_CODE, run

# Two stretches: the windows 5 to 14 and 40 to 49. Each starts with an attack flow and a benign one
# that the models rank. All other flows are benign, with a score so low that they change nothing.
WINDOWS = np.array([5, 5, *range(6, 15), 40, 40, *range(41, 50)])
IS_ATTACK = np.isin(np.arange(22), [0, 11])


def scores(attack: float, benign: float, later_attack: float, later_benign: float) -> np.ndarray:
    return np.array([attack, benign, *[0] * 9, later_attack, later_benign, *[0] * 9], dtype=float)


def test_the_interval_worked_out_by_hand() -> None:
    # From the highest score down, with a for an attack and b for a benign flow, 1 and 2 for the
    # stretch: the first model has a1 b1 a2 b2, the second has b2 a1 b1 a2.
    found = compare(WINDOWS, IS_ATTACK, scores(4, 3, 2, 1), scores(3, 2, 1, 4))
    # Average precision: (1/1 + 2/3) / 2 = 5/6 and (1/2 + 2/4) / 2 = 1/2.
    assert found.difference == pytest.approx(1 / 3)
    # Of two stretches, the first is drawn twice, or each once, or the second twice. The chances are
    # 1/4, 1/2 and 1/4. Only the first: a1 is above b1 in both, so the difference is 0. Only the
    # second: 1 minus 2/4, because both copies of b2 are above both of a2. So the differences are 0,
    # 1/3 and 1/2, and far more than 2.5 % of the draws have the lowest and the highest one.
    assert (found.low, found.high) == (0, pytest.approx(1 / 2))
    assert (found.stretches, found.stretches_with_attacks) == (2, 2)


def test_a_model_that_is_ahead_everywhere_is_clearly_ahead() -> None:
    perfect, wrong = scores(4, 3, 2, 1), scores(3, 4, 1, 2)  # a1 b1 a2 b2 and b1 a1 b2 a2
    ahead, behind = (
        compare(WINDOWS, IS_ATTACK, *both) for both in ((perfect, wrong), (wrong, perfect))
    )
    # Drawn alone, each stretch has 1 minus 1/2. Together it is 5/6 minus (1/2 + 2/4) / 2.
    assert (ahead.low, ahead.high) == pytest.approx((1 / 3, 1 / 2))
    assert (behind.low, behind.high) == pytest.approx((-1 / 2, -1 / 3))


def test_rare_draws_lie_outside_the_interval() -> None:
    # Five stretches, each with an attack. The first model is perfect. The second gives the same
    # score to all attacks, and a higher one to a single benign flow. If its stretch is drawn k
    # times, the average precision is 5 / (5 + k), so the difference is k / (5 + k).
    windows = np.repeat(np.arange(50), 3)
    is_attack = (windows % 10 == 0) & (np.arange(150) % 3 == 0)
    above = np.arange(150) == 1
    found = compare(windows, is_attack, is_attack * 1.0, is_attack + above * 2.0)
    assert found.difference == pytest.approx(1 / 6)
    # Three times or more happens in 5.8 % of the draws, four times or more in 0.7 %. So of the
    # highest 2.5 %, most have k = 3.
    assert (found.low, found.high) == (0, pytest.approx(3 / 8))


@pytest.mark.parametrize(
    ("difference", "low", "high", "stretches", "verdict"),
    [
        (0.2, 0.1, 0.3, 6, "ahead: A"),
        (-0.2, -0.3, -0.1, 6, "ahead: B"),
        (-0.01, 0.1, 0.3, 6, "ahead: A"),  # the interval decides
        (0.2, 0, 0.3, 6, "no clear difference"),
        (-0.2, -0.3, 0, 6, "no clear difference"),
        (0.2, 0.1, 0.3, 5, "too few stretches with attacks to say"),
    ],
)
def test_the_interval_gives_the_verdict(
    difference: float, low: float, high: float, stretches: int, verdict: str
) -> None:
    found = Comparison(
        difference=difference, low=low, high=high, stretches=40, stretches_with_attacks=stretches
    )
    assert found.verdict("A", "B") == verdict


def test_a_draw_without_an_attack_or_without_a_benign_flow_is_repeated() -> None:
    only_first = np.arange(22) == 0
    found = compare(WINDOWS, only_first, scores(4, 3, 2, 1), scores(3, 4, 1, 2))
    # The first model is always perfect. For the second one, b1 is above a1, as often as a1 is drawn.
    assert (found.difference, found.low, found.high) == (1 / 2, 1 / 2, 1 / 2)
    assert (found.stretches, found.stretches_with_attacks) == (2, 1)
    # One stretch has only benign flows, the other only an attack. So each has to be drawn once. The
    # second model puts one benign flow above the attack.
    attack_at_end = np.arange(11) == 10
    one_above = attack_at_end + 2.0 * (np.arange(11) == 0)
    found = compare(np.arange(11), attack_at_end, attack_at_end * 1.0, one_above)
    assert (found.difference, found.low, found.high) == (1 / 2, 1 / 2, 1 / 2)
    for only_one_kind in (np.zeros(11, dtype=bool), np.ones(11, dtype=bool)):
        with pytest.raises(ValueError, match="both attack flows and benign flows"):
            compare(np.arange(11), only_one_kind, attack_at_end * 1.0, one_above)


def test_the_difference_is_that_of_the_metric_also_with_equal_scores() -> None:
    rng = generator(0, "equal scores")
    windows, is_attack = np.sort(rng.integers(0, 50, 2_000)), rng.random(2_000) < 0.2
    first, second = (rng.integers(0, 9, 2_000) + is_attack * shift for shift in (1, 2))
    truth = np.where(is_attack, "dos", "benign")
    one, other = (measure_at(0, truth, some).average_precision.value for some in (first, second))
    assert one is not None
    assert other is not None
    assert compare(windows, is_attack, first, second).difference == pytest.approx(one - other)


def store(folder: Path, model: str, seed_scores: Sequence[np.ndarray]) -> list[RunRecord]:
    """Five runs with their predictions. A flow without a score would spoil the result."""
    records = []
    for seed, score in enumerate(seed_scores):
        table = pl.DataFrame(
            {
                "flow_id": [f"small:{i}" for i in range(23)],
                "window": [*WINDOWS, 49],
                "attack_class": [*np.where(IS_ATTACK, "dos", "benign"), "dos"],
                "is_scored": [*[True] * 22, False],
                "predicted": "dos",
                "attack_score": [*score, -1],
            }
        )
        digest = hash_predictions(
            *(table[name].to_numpy() for name in ("predicted", "attack_score"))
        )
        records.append(run(model, seed, 1, predictions_sha256=digest))
        table.write_parquet((folder / records[-1].file_name).with_suffix(".parquet"))
    return records


def test_the_scores_of_all_seeds_are_averaged_first(tmp_path: Path) -> None:
    # The first and the last seed alone have another order. The mean is that of the example above.
    off = scores(5, 0, 0, 0)
    of_seeds = [scores(4, 3, 2, 1) + shift * off for shift in (-2, 0, 1, 2, -1)]
    first = store(tmp_path, "forest", of_seeds)
    second = store(tmp_path, "network", [scores(3, 2, 1, 4)] * 5)
    expected = compare(WINDOWS, IS_ATTACK, scores(4, 3, 2, 1), scores(3, 2, 1, 4))
    assert compare_runs(first, second, tmp_path) == expected


def test_flows_with_the_same_mean_have_the_same_score(tmp_path: Path) -> None:
    # Both means are 0.3, but a computer gets 0.30000000000000004 and 0.29999999999999993. So the
    # attack would be above the benign flow.
    of_attack, of_benign = (0.1, 0.2, 0.4, 0.5, 0.3), (0.1, 0.5, 0.3, 0.4, 0.2)
    of_seeds = [scores(a, b, 2, 0.1) for a, b in zip(of_attack, of_benign, strict=True)]
    first = store(tmp_path, "forest", of_seeds)
    second = store(tmp_path, "network", [scores(3, 2, 1, 4)] * 5)
    expected = compare(WINDOWS, IS_ATTACK, scores(0.3, 0.3, 2, 0.1), scores(3, 2, 1, 4))
    assert compare_runs(first, second, tmp_path) == expected


def test_runs_that_do_not_belong_together_are_refused(tmp_path: Path) -> None:
    first = store(tmp_path, "forest", [scores(4, 3, 2, 1)] * 6)
    second = store(tmp_path, "network", [scores(3, 2, 1, 4)] * 6)
    assert isinstance(compare_runs(first, second, tmp_path), Comparison)
    for code in (OTHER_CODE, CHANGED_CODE):
        others = [one.model_copy(update={"code": code}) for one in second]
        with pytest.raises(ValueError, match="more than the model and the seed"):
            compare_runs(first, others, tmp_path)
    twice = ([*first, first[0]], [*second, second[0]])
    for some in ((first[:5], second[1:]), (first[:4], second[:4]), twice):
        with pytest.raises(ValueError, match="the same 5 seeds or more"):
            compare_runs(*some, tmp_path)

    path = (tmp_path / second[3].file_name).with_suffix(".parquet")
    table = pl.read_parquet(path)
    for other in (pl.col("window") + 1, pl.col("flow_id") + "0", ~pl.col("is_scored")):
        table.with_columns(other).write_parquet(path)
        with pytest.raises(ValueError, match="not of the same flows"):
            compare_runs(first, second, tmp_path)
    table.with_columns(attack_score=pl.col("attack_score") + 1).write_parquet(path)
    with pytest.raises(
        ValueError, match=r"held-out-dos\.network\.3\.json are not those of this run"
    ):
        compare_runs(first, second, tmp_path)


def test_two_equally_good_models_seldom_differ_clearly() -> None:
    """The short version of equal_models.py. The neighbouring windows are alike, as in an attack.

    If each interval contains zero with a chance of 95 %, 34 or more of 40 do in 99.7 % of all tries.
    """
    assert share_with_zero(datasets=40, attack_windows=300, alike=0.8) >= 34 / 40
