from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import AttackClass
from gnnid.common.metrics import BENIGN, Metric, measure, measure_at, threshold_for
from gnnid.evaluation.evaluator import evaluate, make_task
from gnnid.evaluation.run_record import Code, RunRecord, hash_predictions
from gnnid.graph.split import split_held_out, split_known_attacks
from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions
from tests.tables import attack, attempt, flow, flow_data


class Witness:
    """A model that remembers what it was given. Its score is the size of a flow, rounded."""

    name = "witness"

    def __init__(self, decimals: int) -> None:
        self.decimals = decimals

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        self.given = (training, validation, seed)

    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        score = np.round(np.concatenate([graph.features[:, 3] for graph in graphs]), self.decimals)
        return Predictions(np.where(score > 0, "dos", "benign"), score)


def test_a_task_knows_the_share_of_attacks_with_a_known_address() -> None:
    campaigns = (("scan", "reconnaissance", 5), ("flood", "dos", 20), ("bot", "botnet", 35))
    hosts = {"scan": ("A", "B"), "flood": ("C", "D"), "bot": ("A", "E")}
    rows = [
        attack(minute, name, attack_class, src_addr=hosts[name][0], dst_addr=hosts[name][1])
        for name, attack_class, minute in campaigns
    ]
    # Two flows that are not scored would change the shares if they counted.
    rows += [attempt(6, "reconnaissance", src_addr="F"), attempt(21, "dos", src_addr="A")]
    data = flow_data([*rows, *(flow(minute) for minute in range(50))])
    # The bot is in training. The scan has the same source, and the flood has hosts of its own.
    scan, flood = AttackClass.RECONNAISSANCE, AttackClass.DOS
    for test, validation, share in ((scan, flood, 1), (flood, scan, 0)):
        task = make_task("small", data, split_held_out(data, test, validation))
        assert task.attacks_with_known_address == Metric(value=share)


@pytest.mark.tc("TC-12")
@pytest.mark.parametrize("is_known", [True, False])
def test_every_number_can_be_calculated_again_from_the_predictions(*, is_known: bool) -> None:
    data = SyntheticFlows(seed=0).load()
    held_out = (AttackClass.DOS, AttackClass.RECONNAISSANCE)
    split = split_known_attacks(data) if is_known else split_held_out(data, *held_out)
    task = make_task("synthetic", data, split)
    model = Witness(0 if is_known else 9)  # once with scores that equal the threshold
    code = Code(commit="c" * 40, has_local_changes=False)
    record, predictions = evaluate(task, model, 3, code)
    assert model.given == (task.parts[Part.TRAINING], task.parts[Part.VALIDATION], 3)

    labels = data.labels.with_columns(pl.col("attack_class").cast(pl.String))
    given = ["attack_class", "is_scored"]
    own = predictions.select("flow_id", *given)
    assert own.equals(
        own.select("flow_id")
        .join(labels, on="flow_id", maintain_order="left")
        .select("flow_id", *given)
    )
    rows = predictions.join(labels, on=["flow_id", *given], maintain_order="left", validate="1:1")
    starts = rows.join(data.flows, on="flow_id", maintain_order="left")["start_us"]
    assert rows["window"].equals(starts.rename("window") // 60_000_000)
    truth, not_scored = rows.filter("is_scored"), rows.filter(~pl.col("is_scored"))
    classes = truth["attack_class"].to_numpy().astype(str)
    predicted, score = truth["predicted"].to_numpy().astype(str), truth["attack_score"].to_numpy()
    assert len(truth) == sum(split.kept[Part.TEST].values())
    assert record.metrics == measure(classes, predicted, score, split.kept[Part.TRAINING])
    everything = (rows[name].to_numpy() for name in ("predicted", "attack_score"))
    assert record.predictions_sha256 == hash_predictions(*everything)

    validation = task.parts[Part.VALIDATION]
    benign = model.predict(validation.graphs).attack_score[validation.classes == BENIGN]
    assert record.threshold == threshold_for(0.01, benign)
    assert record.unseen_attacks == measure_at(record.threshold, classes, score)
    assert set(record.not_scored) == ({"benign", "reconnaissance"} if is_known else {"benign"})
    for name, found in record.not_scored.items():
        flows = not_scored.filter(pl.col("attack_class") == name)
        assert found.flows == len(flows) == split.kept_not_scored[Part.TEST][name]
        assert found.called_attack == (flows["predicted"] != BENIGN).sum() > 0
        assert found.above_threshold == (flows["attack_score"] > record.threshold).sum()

    assert (record.split_sha256, record.seed) == (split.sha256, 3)
    assert RunRecord.model_validate_json(record.model_dump_json()) == record
