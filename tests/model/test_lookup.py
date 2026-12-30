import numpy as np
import pytest

from gnnid.common.metrics import measure
from gnnid.graph.split_manifest import Part
from gnnid.model.detector import Detector
from gnnid.model.lookup import BestColumn, address_pair, majority_class
from tests.examples import examples, synthetic_parts

TRAINING = examples(
    [
        ("a", "b", "dos"),
        ("a", "b", "dos"),
        ("a", "b", "benign"),
        ("b", "a", "benign"),
        ("c", "b", "dos"),
        ("c", "b", "botnet"),
        ("d", "b", "benign"),
        ("d", "b", "benign"),
    ]
)


def test_the_majority_rule_gives_every_flow_the_same_answer() -> None:
    rule = majority_class()
    rule.fit(TRAINING, TRAINING, seed=0)
    found = rule.predict(examples([("a", "b", "dos"), ("x", "y", "dos")]).graphs)
    assert found.classes.tolist() == ["benign", "benign"]
    assert found.attack_score.tolist() == [0.5, 0.5]  # 4 of 8


def test_the_address_pair_rule_worked_out_by_hand() -> None:
    rule = address_pair()
    rule.fit(TRAINING, TRAINING, seed=0)
    flows = [("c", "b", "?"), ("b", "a", "?"), ("a", "b", "?"), ("a", "c", "?")]
    found = rule.predict(examples(flows).graphs)
    # c to b is a tie, so the alphabet decides. a to c never occurred, so it gets the majority.
    assert found.classes.tolist() == ["botnet", "benign", "dos", "benign"]
    np.testing.assert_allclose(found.attack_score, [1, 0, 2 / 3, 1 / 2])


def test_the_best_column_is_chosen_on_validation() -> None:
    flows = [("a", "b", "benign"), ("a", "b", "dos")] * 4
    first, last = np.zeros((8, 5)), np.zeros((8, 5))
    first[1::2, 0] = first[1::2, 3] = 1  # in training, columns 0 and 3 are both perfect
    last[1::2, 3] = 1  # in validation, only column 3 is
    rule = BestColumn()
    rule.fit(examples(flows, first), examples(flows, last), seed=0)
    assert rule.column == 3
    assert rule.predict(examples(flows, last).graphs).classes.tolist() == ["benign", "dos"] * 4


def test_a_column_cannot_be_chosen_without_attacks_in_validation() -> None:
    with pytest.raises(ValueError, match="needs attacks and benign flows"):
        BestColumn().fit(TRAINING, examples([("a", "b", "benign")] * 2), seed=0)


def attack_ranking(rule: Detector, *, outside_attacker: bool) -> float:
    parts = synthetic_parts(outside_attacker=outside_attacker)
    rule.fit(parts[Part.TRAINING], parts[Part.VALIDATION], seed=0)
    test = parts[Part.TEST]
    found = rule.predict(test.graphs)
    precision = measure(test.classes, found.classes, found.attack_score, ()).average_precision
    assert precision.value is not None
    return precision.value


def test_the_address_pair_gives_attacks_away_only_if_the_attacker_has_its_own_address() -> None:
    assert attack_ranking(address_pair(), outside_attacker=True) > 0.8
    assert attack_ranking(address_pair(), outside_attacker=False) < 0.4
