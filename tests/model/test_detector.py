import numpy as np
import polars as pl
import pytest

from gnnid.graph.split_manifest import Part
from gnnid.graph.window_graphs import prepare
from gnnid.model.detector import NOT_SCORED, from_probabilities, with_classes
from tests.graph.test_window_graphs import split_table
from tests.tables import attack, flow, flow_data


def test_every_flow_gets_its_own_class() -> None:
    data = flow_data([attack(2, "a", "botnet"), flow(1), attack(1, "b", "dos", seconds=2)])
    split = split_table((2, Part.TRAINING), (1, Part.TRAINING), (1, Part.TRAINING))
    graphs = prepare(data.flows, split).graphs[Part.TRAINING]
    # Window 1 comes first, with small:1 and small:2. Then window 2 with small:0.
    assert with_classes(graphs, data.labels).classes.tolist() == ["benign", "dos", "botnet"]
    labels = data.labels.with_columns(is_scored=pl.col("flow_id") != "small:0")
    assert with_classes(graphs, labels).classes.tolist() == ["benign", "dos", NOT_SCORED]
    with pytest.raises(ValueError, match="no label"):
        with_classes(graphs, data.labels[1:])


def test_the_attack_score_adds_up_all_attack_classes() -> None:
    classes = np.array(["benign", "botnet", "dos"])
    found = from_probabilities(classes, np.array([[0.4, 0.3, 0.3], [0.2, 0.1, 0.7]]))
    assert found.classes.tolist() == ["benign", "dos"]
    np.testing.assert_allclose(found.attack_score, [0.6, 0.8])
