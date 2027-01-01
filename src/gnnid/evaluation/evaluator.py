"""Trains a model on one split and measures it on the test part."""

import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from gnnid.acquisition.tables import FlowData
from gnnid.common import metrics
from gnnid.common.metrics import BENIGN, Metric, measure, measure_at, threshold_for
from gnnid.evaluation.run_record import (
    Attempt,
    Code,
    Measured,
    NotScored,
    RunRecord,
    hash_predictions,
    libraries,
    processor,
)
from gnnid.graph.split import assign_parts
from gnnid.graph.split_manifest import Part, SplitManifest
from gnnid.graph.window_graphs import prepare
from gnnid.model.detector import Detector, Examples, Predictions, with_classes
from gnnid.model.lookup import share_with_known_address

FALSE_ALARM_RATE = 0.01  # E15


@dataclass(frozen=True)
class Task:
    """A split with its graphs and true classes, ready for any model."""

    data_name: str
    manifest: SplitManifest
    parts: dict[Part, Examples]
    test_classes: np.ndarray  # of every test flow, also of those that are not scored
    attacks_with_known_address: Metric


def make_task(data_name: str, data: FlowData, manifest: SplitManifest) -> Task:
    graphs = prepare(data.flows, assign_parts(data, manifest)).graphs
    parts = {part: with_classes(graphs[part], data.labels) for part in Part}
    every_flow = with_classes(graphs[Part.TEST], data.labels.with_columns(is_scored=True))
    known = share_with_known_address(parts[Part.TRAINING], parts[Part.TEST])
    return Task(data_name, manifest, parts, every_flow.classes, known)


def describe(task: Task, model: Detector, seed: int, code: Code) -> Attempt:
    return Attempt(
        data=task.data_name,
        split=task.manifest.name,
        split_sha256=task.manifest.sha256,
        split_version=task.manifest.version,
        model=model.name,
        seed=seed,
        code=code,
        libraries=libraries(),
        threads=torch.get_num_threads(),
    )


def evaluate(task: Task, model: Detector, seed: int, code: Code) -> tuple[RunRecord, pl.DataFrame]:
    """The record of the run, and the prediction for every flow of the test part.

    The predictions come with everything that a metric or a comparison needs, so both can be
    calculated again without the dataset.
    """
    training, validation, test = (task.parts[part] for part in Part)
    started = time.perf_counter()
    model.fit(training, validation, seed)
    trained = time.perf_counter()
    found = model.predict(test.graphs)
    predicted = time.perf_counter()

    benign_scores = model.predict(validation.graphs).attack_score[validation.classes == BENIGN]
    threshold = threshold_for(FALSE_ALARM_RATE, benign_scores)
    truth, scores = test.classes[test.is_scored], found.attack_score[test.is_scored]
    record = RunRecord(
        **dict(describe(task, model, seed, code)),
        metrics_version=metrics.VERSION,
        predictions_sha256=hash_predictions(found.classes, found.attack_score),
        threshold=threshold,
        metrics=measure(
            truth,
            found.classes[test.is_scored],
            scores,
            set(training.classes.tolist()),
        ),
        unseen_attacks=measure_at(threshold, truth, scores),
        not_scored=_not_scored(task, found, threshold),
        attacks_with_known_address=task.attacks_with_known_address,
        measured=Measured(
            training_seconds=trained - started,
            prediction_seconds=predicted - trained,
            processor=processor(),
        ),
    )
    predictions = pl.DataFrame(
        {
            "flow_id": pl.concat([graph.flow_ids for graph in test.graphs]),
            "window": np.concatenate(
                [np.full(len(graph.flow_ids), graph.window) for graph in test.graphs]
            ),
            "attack_class": task.test_classes,
            "is_scored": test.is_scored,
            "predicted": found.classes,
            "attack_score": found.attack_score,
        }
    )
    return record, predictions


def _not_scored(task: Task, found: Predictions, threshold: float) -> dict[str, NotScored]:
    is_scored, classes = task.parts[Part.TEST].is_scored, task.test_classes
    counts = {}
    for name in np.unique(classes[~is_scored]).tolist():
        flows = ~is_scored & (classes == name)
        counts[name] = NotScored(
            flows=int(flows.sum()),
            called_attack=int((found.classes[flows] != BENIGN).sum()),
            above_threshold=int((found.attack_score[flows] > threshold).sum()),
        )
    return counts
