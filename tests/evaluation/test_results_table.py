from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnnid.common.metrics import Metric, measure, measure_at
from gnnid.evaluation.results_table import LOOKUP_RULES, make_table, read_runs, read_unused
from gnnid.evaluation.run_record import (
    Attempt,
    Code,
    Measured,
    NotScored,
    RunRecord,
    UnusedRun,
    store,
)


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
        "libraries": {"torch": "1.0"},
        "threads": 1,
        "predictions_sha256": "",
        "threshold": 0.5,
        "metrics": measure(truth, predicted, score, {"benign"}),
        "unseen_attacks": measure_at(0.5, truth, score),
        "not_scored": {},
        "attacks_with_known_address": Metric(value=0.25),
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
    assert "Threads: 1. Libraries: torch 1.0." in text
    assert "attack flows that have a known address (E7): 0.250." in text


@pytest.mark.parametrize(
    ("split", "row"), [("known-attacks", "0.250 | 1.000"), ("held-out-dos", "0.750 | 0.500")]
)
def test_flows_that_are_not_scored_have_a_table_of_their_own(split: str, row: str) -> None:
    found = {
        "benign": NotScored(flows=8, called_attack=2, above_threshold=6),
        "dos": NotScored(flows=2, called_attack=2, above_threshold=1),
    }
    text = make_table(runs(split=split, not_scored=found))
    assert "| Model | benign, 8 flows | dos, 2 flows |" in text
    assert f"| forest | {row.replace(' |', ' ± 0.000 |')} ± 0.000 |" in text
    assert "not scored" not in make_table(runs())


OTHER_CODE = Code(commit="d" * 40, has_local_changes=False)


@pytest.mark.parametrize(
    "change",
    [
        {"split_sha256": "b" * 64},
        {"metrics_version": 2},
        {"data": "other"},
        {"code": OTHER_CODE},
        {"libraries": {"torch": "2.0"}},
        {"threads": 2},
    ],
    ids=lambda change: next(iter(change)),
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
        (runs(code=CHANGED_CODE), "local changes"),
    ],
    ids=["another seed missing", "seeds twice", "too few seeds", "local changes"],
)
def test_unfair_or_unrepeatable_runs_are_refused(unfair: list[RunRecord], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_table(unfair)


@pytest.mark.parametrize(
    "rule", ["majority class", "address pair", "either end", "best single column"]
)
def test_a_table_without_one_of_the_lookup_rules_is_refused(rule: str) -> None:
    with pytest.raises(ValueError, match=rf"lookup rules are missing: \['{rule}'\]"):
        make_table([one for one in runs() if one.model != rule])


def test_runs_in_every_folder_are_read(tmp_path: Path) -> None:
    """Two sets of runs have equal file names, so each set has a folder of its own."""
    stored = [run("forest", 0, 2), run("forest", 0, 2, code=OTHER_CODE)]
    for name, one in zip(("first", "second"), stored, strict=True):
        (tmp_path / name).mkdir()
        (tmp_path / name / one.file_name).write_text(one.model_dump_json(), encoding="utf-8")
    assert read_runs(tmp_path) == stored


def test_an_unused_run_is_listed_with_its_reason_and_without_a_score(tmp_path: Path) -> None:
    tmp_path /= "unused"  # what is above the folder that is read does not matter
    for one in runs():
        store(one, tmp_path / "first")
    before = make_table(read_runs(tmp_path))
    finished = run("other model", 7, 4, code=CHANGED_CODE)
    failed = Attempt.model_validate(finished.model_dump(include=set(Attempt.model_fields)))
    store(UnusedRun(reason="It failed:\nno memory", run=failed), tmp_path / "first")
    store(UnusedRun(reason="wrong split", run=finished), tmp_path / "second")
    (tmp_path / "unused").mkdir()  # the folder may also be above the sets of runs
    (tmp_path / "second" / "unused").rename(tmp_path / "unused" / "second")
    assert read_runs(tmp_path) == sorted(runs(), key=lambda one: one.file_name)
    assert make_table(read_runs(tmp_path), read_unused(tmp_path)) == before + (
        "\n## Runs that are not used\n\n"
        "- synthetic, held-out-dos: other model, seed 7, commit ccccccc with local changes. "
        "It failed: no memory\n"
        "- synthetic, held-out-dos: other model, seed 7, commit ccccccc with local changes. "
        "wrong split\n"
    )


def test_without_runs_the_page_says_so() -> None:
    assert "No run is stored yet." in make_table([])
