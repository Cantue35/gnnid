from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnnid.common.metrics import measure, measure_at
from gnnid.evaluation.results_table import LOOKUP_RULES, make_table, read_runs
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
        "threads": 1,
        "predictions_sha256": "",
        "threshold": 0.5,
        "metrics": measure(truth, predicted, score, {"benign"}),
        "unseen_attacks": measure_at(0.5, truth, score),
        "measured": Measured(training_seconds=1, prediction_seconds=1, processor=""),
    }
    return RunRecord.model_validate(fields | changes)


def runs(
    model: str = "forest", found: Sequence[int] = (1, 3, 2, 2, 2), **changes: object
) -> list[RunRecord]:
    """Seeds 0 to 4 of the model, and of the lookup rules that every table needs."""
    of_model = [run(model, seed, n, **changes) for seed, n in enumerate(found)]
    of_rules = [
        run(rule, seed, 2, **changes) for rule in LOOKUP_RULES for seed in range(len(found))
    ]
    return of_model + of_rules


def test_a_table_worked_out_by_hand() -> None:
    text = make_table(reversed(runs()))
    # Recall 1/4, 3/4 and three times 2/4 have the mean 1/2 and the deviation
    # sqrt(2 * 0.25 ** 2 / 4) = 0.177. Average precision is 3/4 with 1 of 4 found, 11/12 with 3 and
    # 5/6 with 2. The mean is 5/6 and the deviation sqrt(2 * (1/12) ** 2 / 4) = 0.059.
    assert "| forest | 0.833 ± 0.059 | 0.500 ± 0.177 | 0.000 ± 0.000 |" in text
    assert "| majority class | 0.833 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 |" in text
    assert text.count("\n## ") == 1
    assert "commit ccccccc, seeds 0, 1, 2, 3, 4." in text


OTHER_CODE = Code(commit="d" * 40, has_local_changes=False)


@pytest.mark.parametrize(
    "change",
    [{"split_sha256": "b" * 64}, {"metrics_version": 2}, {"data": "other"}, {"code": OTHER_CODE}],
    ids=["split", "metrics", "data", "code"],
)
def test_runs_that_cannot_be_compared_never_share_a_table(change: dict[str, Any]) -> None:
    assert make_table(runs() + runs(**change)).count("\n## ") == 2


def test_a_metric_that_is_undefined_shows_its_reason() -> None:
    # One seed without a value is enough. An average over the others would hide it.
    only_attacks = measure_at(0.5, np.array(["dos"]), np.array([1.0]))
    some = runs()
    some[0] = run("forest", 0, 1, unseen_attacks=only_attacks)
    assert "| there is no benign flow |" in make_table(some)


CHANGED_CODE = Code(commit="c" * 40, has_local_changes=True)


@pytest.mark.parametrize(
    ("unfair", "message"),
    [
        (runs()[1:], "same seeds"),
        (runs() + runs(), "each once"),
        (runs(found=(1, 1, 1, 1)), "needs 5"),
        ([one for one in runs() if one.model != "address pair"], "address pair"),
        (runs(code=CHANGED_CODE), "local changes"),
    ],
    ids=["another seed missing", "seeds twice", "too few seeds", "no rule", "local changes"],
)
def test_unfair_or_unrepeatable_runs_are_refused(unfair: list[RunRecord], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_table(unfair)


def test_a_number_that_contradicts_its_confusion_matrix_is_refused(tmp_path: Path) -> None:
    text = run("forest", 0, found=2).model_dump_json()
    (tmp_path / "run.json").write_text(text, encoding="utf-8")
    assert len(read_runs(tmp_path)) == 1
    # Recall 2/4 and precision 2/2 give an F1 of 2/3 for the attacks, and 2/3 for the benign flows.
    invented = text.replace('"macro_f1":{"value":0.6666666666666666', '"macro_f1":{"value":0.99')
    assert invented != text
    (tmp_path / "run.json").write_text(invented, encoding="utf-8")
    with pytest.raises(ValueError, match="confusion matrix"):
        read_runs(tmp_path)


def test_without_runs_the_page_says_so() -> None:
    assert "No run is stored yet." in make_table([])
