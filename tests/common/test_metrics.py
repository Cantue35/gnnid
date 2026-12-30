import numpy as np
import pytest
from pydantic import ValidationError

from gnnid.common.metrics import Metric, Metrics, measure, measure_at, threshold_for
from gnnid.common.seeds import generator

# Ten flows. One benign flow is called dos, one dos flow is called benign, both scans are missed.
TRUTH = np.array(["benign"] * 5 + ["dos"] * 3 + ["scan"] * 2)
PREDICTED = np.array([*["benign"] * 4, "dos", "dos", "dos", "benign", "benign", "dos"])
SCORE = np.array([0.0, 0.1, 0.2, 0.3, 0.9, 1.0, 0.8, 0.25, 0.05, 0.7])


def value(metric: Metric) -> float:
    assert metric.value is not None
    return metric.value


@pytest.mark.tc("TC-12")
def test_every_metric_worked_out_by_hand() -> None:
    found = measure(TRUTH, PREDICTED, SCORE, training_classes={"benign", "dos"})

    # Called benign: 6, of which 4 are. Called dos: 4, of which 2 are. Called scan: none.
    of = found.per_class
    assert {name: of[name].flows for name in of} == {"benign": 5, "dos": 3, "scan": 2}
    assert value(of["benign"].precision) == pytest.approx(4 / 6)
    assert value(of["benign"].recall) == pytest.approx(4 / 5)
    assert value(of["benign"].f1) == pytest.approx(8 / 11)
    assert value(of["dos"].precision) == pytest.approx(2 / 4)
    assert value(of["dos"].recall) == pytest.approx(2 / 3)
    assert value(of["dos"].f1) == pytest.approx(4 / 7)
    assert of["scan"].precision == Metric(undefined_because="no flow was called scan")
    assert (value(of["scan"].recall), value(of["scan"].f1)) == (0, 0)
    assert value(found.macro_f1) == pytest.approx((8 / 11 + 4 / 7 + 0) / 3)
    assert value(found.macro_f1_known_classes) == pytest.approx((8 / 11 + 4 / 7) / 2)

    assert found.confusion == {
        "benign": {"benign": 4, "dos": 1, "scan": 0},
        "dos": {"benign": 1, "dos": 2, "scan": 0},
        "scan": {"benign": 1, "dos": 1, "scan": 0},
    }
    # 6 correct of 10. True classes 5, 3, 2 and predicted classes 6, 4, 0.
    # (6 * 10 - 5 * 6 - 3 * 4) / sqrt((100 - 36 - 16) * (100 - 25 - 9 - 4)) = 18 / sqrt(48 * 62)
    assert value(found.matthews_correlation) == pytest.approx(18 / np.sqrt(48 * 62))
    assert found.false_alarms == 1
    assert value(found.false_alarm_rate) == pytest.approx(1 / 5)

    # From the highest score down: dos, benign, dos, scan, benign, dos, benign, benign, scan, benign.
    # The attacks stand at the places 1, 3, 4, 6 and 9.
    assert value(found.average_precision) == pytest.approx(
        (1 / 1 + 2 / 3 + 3 / 4 + 4 / 6 + 5 / 9) / 5
    )
    # Benign flows below each attack: 5, 4, 4, 3 and 1 of 5.
    assert value(found.roc_auc) == pytest.approx((5 + 4 + 4 + 3 + 1) / 25)


def test_recall_and_false_alarms_at_a_threshold_worked_out_by_hand() -> None:
    truth = np.array(["benign", "benign", "dos", "dos", "dos"])
    found = measure_at(0.5, truth, np.array([0.1, 0.9, 0.9, 0.8, 0.2]))
    assert value(found.recall) == pytest.approx(2 / 3)
    assert value(found.false_alarm_rate) == pytest.approx(1 / 2)
    # At 0.9 one of two is an attack, at 0.8 two of three, at 0.2 three of four.
    expected = (1 / 2 + 2 / 3 + 3 / 4) / 3
    assert value(found.average_precision) == pytest.approx(expected)


def test_half_precision_scores_give_the_same_metrics() -> None:
    rng = generator(0, "half precision")
    truth = np.where(rng.random(150_000) < 0.5, "benign", "dos")
    score = (rng.integers(0, 64, len(truth)) + 8 * (truth == "dos")) / 128
    half = measure_at(0.5, truth, score.astype(np.float16))
    assert half == measure_at(0.5, truth, score)


def test_flows_with_the_same_score_count_together() -> None:
    truth = np.array(["dos", "benign", "benign", "dos"])
    found = measure(truth, truth, np.zeros(4), training_classes={"dos"})
    assert value(found.average_precision) == 0.5
    assert value(found.roc_auc) == 0.5


def test_a_metric_that_is_undefined_says_why() -> None:
    benign = np.array(["benign", "benign"])
    found = measure(benign, benign, np.array([0.1, 0.2]), training_classes={"dos"})
    for metric in (
        found.average_precision,
        found.roc_auc,
        found.matthews_correlation,
        found.macro_f1_known_classes,
    ):
        assert metric.value is None
        assert metric.undefined_because
    assert value(found.false_alarm_rate) == 0
    always_benign = measure(np.array(["benign", "dos"]), benign, np.zeros(2), ())
    assert always_benign.matthews_correlation.value is None
    only_attacks = measure_at(0.5, np.array(["dos", "dos"]), np.array([0.1, 0.9]))
    assert value(only_attacks.recall) == 0.5
    assert only_attacks.false_alarm_rate == Metric(undefined_because="there is no benign flow")


def test_a_class_without_test_flows_does_not_enter_the_macro_f1() -> None:
    truth, predicted = np.array(["benign", "dos"]), np.array(["benign", "scan"])
    found = measure(truth, predicted, np.array([0.0, 1.0]), training_classes={"benign", "scan"})
    assert found.per_class["scan"].recall.value is None
    assert value(found.macro_f1) == 0.5
    assert value(found.macro_f1_known_classes) == 1


@pytest.mark.parametrize(
    ("scores", "rate", "threshold"),
    [
        (range(100), 0.01, 98),  # only 99 is above it
        (range(100), 0.0, 99),
        (range(99), 0.01, 98),  # one of 99 would already be more than 1 %
        ([1, 5, 5, 5], 0.5, 5),  # a threshold of 1 would let three of four through
        ([3], 1.0, 3),
    ],
)
def test_the_threshold_keeps_false_alarms_below_the_rate(
    scores: list[int], rate: float, threshold: float
) -> None:
    benign = np.array(scores, dtype=float)
    assert threshold_for(rate, generator(0, "order").permutation(benign)) == threshold
    truth = np.full(len(benign), "benign")
    assert value(measure_at(threshold, truth, benign).false_alarm_rate) <= rate


@pytest.mark.parametrize(
    ("truth", "score", "message"),
    [
        (["dos"], [0.5, 0.5], "one score"),
        (["dos", "benign"], [0.5, float("nan")], "missing"),
        ([], [], "no flows"),
    ],
)
def test_predictions_that_cannot_be_measured_are_refused(
    truth: list[str], score: list[float], message: str
) -> None:
    classes = np.array(truth, dtype=str)
    with pytest.raises(ValueError, match=message):
        measure(classes, classes, np.array(score), training_classes=())
    for scores in ([], [0.1, float("nan")], [0.1, float("inf")]):
        with pytest.raises(ValueError, match="benign flows"):
            threshold_for(0.01, np.array(scores))


def test_metrics_survive_being_stored() -> None:
    found = measure(TRUTH, PREDICTED, SCORE, training_classes={"benign"})
    assert Metrics.model_validate_json(found.model_dump_json()) == found
    with pytest.raises(ValidationError, match="either a value or a reason"):
        Metric()
