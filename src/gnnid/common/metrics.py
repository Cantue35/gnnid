"""The metrics of docs/evaluation-protocol.md (E10, E15). They need only predictions, no model."""

from collections.abc import Callable, Collection, Mapping
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)

VERSION = 1  # raise it when a change here could change a result
BENIGN = "benign"


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Metric(Frozen):
    """A number, or the reason why there is none."""

    value: float | None = None
    undefined_because: str | None = None

    @model_validator(mode="after")
    def _is_either_defined_or_explained(self) -> Self:
        if (self.value is None) == (self.undefined_because is None):
            raise ValueError("a metric has either a value or a reason why it has none")
        return self


class ClassMetrics(Frozen):
    flows: int
    precision: Metric
    recall: Metric
    f1: Metric


class Metrics(Frozen):
    """How well the classes were named, and how well attacks were told from benign flows."""

    per_class: Mapping[str, ClassMetrics]
    macro_f1: Metric  # over the classes that have test flows
    macro_f1_known_classes: Metric  # over those that also occur in training
    matthews_correlation: Metric
    confusion: Mapping[str, Mapping[str, int]]  # true class, then predicted class
    average_precision: Metric
    roc_auc: Metric
    false_alarms: int  # benign flows that were called an attack
    false_alarm_rate: Metric


class UnseenAttackMetrics(Frozen):
    """How well attacks were noticed that no model has a name for (E15).

    Recall and false alarms belong to a threshold that was chosen on other flows.
    """

    average_precision: Metric
    recall: Metric
    false_alarm_rate: Metric


def measure(
    truth: np.ndarray,
    predicted: np.ndarray,
    attack_score: np.ndarray,
    training_classes: Collection[str],
) -> Metrics:
    """Compare the predicted class and the attack score of every flow with its true class."""
    _check(truth, predicted, attack_score)
    names = sorted({*truth.tolist(), *predicted.tolist()})
    cells = np.searchsorted(names, truth) * len(names) + np.searchsorted(names, predicted)
    counts = np.bincount(cells, minlength=len(names) ** 2).reshape(len(names), -1).tolist()
    per_class = {
        name: _of_class(name, counts[i][i], sum(counts[i]), sum(row[i] for row in counts))
        for i, name in enumerate(names)
    }
    tested = [name for name in names if per_class[name].flows]
    known = [name for name in tested if name in training_classes]
    is_attack, benign = truth != BENIGN, truth == BENIGN
    false_alarms = int((benign & (predicted != BENIGN)).sum())
    return Metrics(
        per_class=per_class,
        macro_f1=_mean_f1(per_class, tested),
        macro_f1_known_classes=_mean_f1(per_class, known),
        matthews_correlation=_matthews(truth, predicted),
        confusion={name: dict(zip(names, counts[i], strict=True)) for i, name in enumerate(names)},
        average_precision=_if_both_kinds(average_precision_score, is_attack, attack_score),
        roc_auc=_if_both_kinds(roc_auc_score, is_attack, attack_score),
        false_alarms=false_alarms,
        false_alarm_rate=_share(false_alarms, int(benign.sum()), "there is no benign flow"),
    )


def threshold_for(false_alarm_rate: float, benign_scores: np.ndarray) -> float:
    """The lowest threshold that at most this share of the benign scores exceeds."""
    if not len(benign_scores) or not np.isfinite(benign_scores).all():
        raise ValueError("a threshold needs benign flows, each with a finite score")
    allowed = int(false_alarm_rate * len(benign_scores))
    return float(np.sort(benign_scores)[::-1][min(allowed, len(benign_scores) - 1)])


def measure_at(
    threshold: float, truth: np.ndarray, attack_score: np.ndarray
) -> UnseenAttackMetrics:
    """Call every flow an attack whose score exceeds the threshold."""
    _check(truth, truth, attack_score)
    alarm, benign = attack_score > threshold, truth == BENIGN
    return UnseenAttackMetrics(
        average_precision=_if_both_kinds(average_precision_score, ~benign, attack_score),
        recall=_share(int(alarm[~benign].sum()), int((~benign).sum()), "there is no attack flow"),
        false_alarm_rate=_share(
            int(alarm[benign].sum()), int(benign.sum()), "there is no benign flow"
        ),
    )


def _check(truth: np.ndarray, predicted: np.ndarray, attack_score: np.ndarray) -> None:
    if not truth.shape == predicted.shape == attack_score.shape or truth.ndim != 1:
        raise ValueError("every flow needs one true class, one predicted class and one score")
    if not len(truth):
        raise ValueError("there are no flows to measure")
    if not np.isfinite(attack_score).all():
        raise ValueError("a score is missing or infinite")


def _of_class(name: str, correct: int, flows: int, predicted: int) -> ClassMetrics:
    return ClassMetrics(
        flows=flows,
        precision=_share(correct, predicted, f"no flow was called {name}"),
        recall=_share(correct, flows, f"no flow is {name}"),
        f1=_share(2 * correct, flows + predicted, f"no flow is {name} or was called so"),
    )


def _share(part: int, whole: int, if_nothing: str) -> Metric:
    return Metric(value=part / whole) if whole else Metric(undefined_because=if_nothing)


def _mean_f1(per_class: Mapping[str, ClassMetrics], names: Collection[str]) -> Metric:
    values = [value for name in names if (value := per_class[name].f1.value) is not None]
    if not values:
        return Metric(undefined_because="no class of the training part has test flows")
    return Metric(value=float(np.mean(values)))


def _matthews(truth: np.ndarray, predicted: np.ndarray) -> Metric:
    if len(np.unique(truth)) == 1 or len(np.unique(predicted)) == 1:
        return Metric(undefined_because="all flows have, or were given, the same class")
    return Metric(value=float(matthews_corrcoef(truth, predicted)))


def _if_both_kinds(
    metric: Callable[[np.ndarray, np.ndarray], float], is_attack: np.ndarray, score: np.ndarray
) -> Metric:
    if is_attack.all() or not is_attack.any():
        return Metric(undefined_because="it needs both attack flows and benign flows")
    # scikit-learn counts flows in the type of the score, and half precision ends at 65,504.
    return Metric(value=float(metric(is_attack, score.astype(np.float64))))
