import numpy as np
import pytest

from gnnid.common.metrics import measure, measure_at
from gnnid.evaluation.results_table import make_table
from gnnid.evaluation.run_record import Code, Measured, RunRecord


def run(model: str, seed: int, found: int, **changes: object) -> RunRecord:
    """A run on two benign and four dos flows that finds the first `found` of the attacks."""
    truth = np.array(["benign"] * 2 + ["dos"] * 4)
    score = np.array([0.0, 0.0] + [1.0] * found + [0.0] * (4 - found))
    predicted = np.where(score > 0, "dos", "benign")
    fields: dict[str, object] = {
        "data": "synthetic",
        "split": "held-out-dos",
        "split_sha256": "a" * 64,
        "split_version": 1,
        "metrics_version": 1,
        "model": model,
        "seed": seed,
        "code": Code(commit="c" * 40, has_local_changes=False),
        "libraries": {},
        "predictions_sha256": "",
        "metrics": measure(truth, predicted, score, {"benign"}),
        "unseen_attacks": measure_at(0.5, truth, score),
        "measured": Measured(training_seconds=1, prediction_seconds=1, hardware=""),
    }
    return RunRecord.model_validate(fields | changes)


def test_a_table_worked_out_by_hand() -> None:
    runs = [
        run("forest", 0, found=1),
        run("forest", 1, found=3),
        run("rule", 0, 2),
        run("rule", 1, 2),
    ]
    text = make_table(reversed(runs))
    # Recall 1/4 and 3/4 have the mean 0.5 and the deviation sqrt(2 * 0.25 ** 2 / 1) = 0.354.
    # Average precision with 1 of 4 found: 1/4 * 1 + 3/4 * 4/6 = 0.75, with 3 of 4: 11/12, so
    # the mean is 0.833 and the deviation 0.118. With 2 of 4: 1/2 + 1/2 * 4/6 = 0.833.
    assert "| forest | 0.833 ± 0.118 | 0.500 ± 0.354 | 0.000 ± 0.000 |" in text
    assert "| rule | 0.833 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 |" in text
    assert text.count("\n## ") == 1
    assert "seeds: 2, commit ccccccc." in text


@pytest.mark.parametrize(
    "change", [{"split_sha256": "b" * 64}, {"metrics_version": 2}, {"data": "other"}]
)
def test_runs_that_cannot_be_compared_never_share_a_table(change: dict[str, object]) -> None:
    text = make_table([run("forest", 0, 1), run("rule", 0, 2, **change)])
    assert text.count("\n## ") == 2


def test_a_metric_that_is_undefined_shows_its_reason() -> None:
    only_attacks = measure_at(0.5, np.array(["dos"]), np.array([1.0]))
    # One seed without a value is enough. An average over the others would hide it.
    text = make_table([run("forest", 0, 1, unseen_attacks=only_attacks), run("forest", 1, 1)])
    assert "| there is no benign flow |" in text


def test_unfair_or_unrepeatable_runs_are_refused() -> None:
    with pytest.raises(ValueError, match="same seeds"):
        make_table([run("forest", 0, 1), run("forest", 1, 1), run("rule", 0, 1)])
    changed = Code(commit="c" * 40, has_local_changes=True)
    with pytest.raises(ValueError, match="local changes"):
        make_table([run("forest", 0, 1, code=changed)])


def test_without_runs_the_page_says_so() -> None:
    assert "No run is stored yet." in make_table([])
