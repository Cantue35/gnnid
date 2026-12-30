import numpy as np

from gnnid.graph.scaling import Scaler
from tests.tables import flow, flow_data


def test_scaling_worked_out_by_hand() -> None:
    # log(1 + x) of 0 and e^2 - 1 is 0 and 2, so the mean is 1 and the deviation is 1.
    training = flow_data([flow(0, fwd_bytes=0), flow(1, fwd_bytes=round(np.exp(2) - 1))]).flows
    scaler = Scaler.fit(training)
    column = 3  # fwd_bytes
    exact = np.log1p([0, 6])
    np.testing.assert_allclose(scaler.mean[column], exact.mean())
    np.testing.assert_allclose(scaler.transform(training)[:, column], [-1, 1], atol=1e-6)


def test_a_feature_that_never_changes_becomes_zero() -> None:
    training = flow_data([flow(0), flow(1)]).flows
    assert (Scaler.fit(training).transform(training) == 0).all()
