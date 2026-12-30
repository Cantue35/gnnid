import pytest

from gnnid.acquisition.synthetic import SyntheticFlows
from gnnid.acquisition.tables import AttackClass
from gnnid.common.metrics import BENIGN, measure, measure_at, threshold_for
from gnnid.evaluation.evaluator import evaluate, make_task
from gnnid.evaluation.run_record import RunRecord, hash_predictions
from gnnid.graph.split import split_held_out
from gnnid.graph.split_manifest import Part
from gnnid.model.lookup import BestColumn


@pytest.mark.tc("TC-12")
def test_every_number_can_be_calculated_again_from_the_predictions() -> None:
    data = SyntheticFlows(seed=0).load()
    split = split_held_out(data, AttackClass.DOS, AttackClass.RECONNAISSANCE)
    task = make_task("synthetic", data, split)
    model = BestColumn()
    record, predictions = evaluate(task, model, seed=3)

    truth = predictions.join(data.labels, on="flow_id", maintain_order="left", validate="1:1")
    classes = truth["attack_class"].to_numpy().astype(str)
    predicted, score = truth["predicted"].to_numpy().astype(str), truth["attack_score"].to_numpy()
    assert len(predictions) == sum(split.kept[Part.TEST].values())
    assert record.metrics == measure(classes, predicted, score, split.kept[Part.TRAINING])
    assert record.predictions_sha256 == hash_predictions(predicted, score)

    validation = task.parts[Part.VALIDATION]
    benign = model.predict(validation.graphs).attack_score[validation.classes == BENIGN]
    assert record.unseen_attacks == measure_at(threshold_for(0.01, benign), classes, score)
    assert (record.split_sha256, record.seed) == (split.sha256, 3)
    assert RunRecord.model_validate_json(record.model_dump_json()) == record
