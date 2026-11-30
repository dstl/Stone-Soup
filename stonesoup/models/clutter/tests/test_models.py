import numpy as np
import pytest
import datetime

from ..clutter import ClutterModel
from ...measurement.nonlinear import CartesianToBearingRange, CartesianToElevationBearingRange
from ....types.array import StateVector
from ....types.state import State


@pytest.mark.parametrize("clutter_rate", [5, 10])
@pytest.mark.parametrize("dist_params, meas_model", [
        (((-50, 50), (-50, 50)),
            CartesianToBearingRange(ndim_state=6,
                                    mapping=[0, 2],
                                    noise_covar=np.eye(2))),
        (((-50, 50), (-50, 50), (-50, 50)),
            CartesianToElevationBearingRange(ndim_state=6,
                                             mapping=[0, 2, 4],
                                             noise_covar=np.eye(4)))
    ],
    ids=["Clutter2D", "Clutter3D"]
)
def test_model(clutter_rate, dist_params, meas_model):
    model_test = ClutterModel(clutter_rate=clutter_rate,
                              ndim_state=meas_model.ndim_state,
                              mapping=meas_model.mapping,
                              distribution=np.random.default_rng().uniform,
                              dist_params=dist_params)

    # Test on 0 groundtruths
    clutter = model_test.function(set())
    assert not clutter

    # Test on 1 groundtruth
    truth1 = State(StateVector([1, 1, 1, 1, 1, 1]), timestamp=datetime.datetime.now())
    clutter = model_test.function({truth1})

    # Test on +1 groundtruth
    truth2 = State(StateVector([1, 1, 1, 1, 1, 1]), timestamp=datetime.datetime.now())
    clutter = model_test.function({truth1, truth2})


@pytest.mark.parametrize("clutter_rate", [5])
@pytest.mark.parametrize("dist_params, meas_model", [
        (((-50, 50), (-50, 50)),
            CartesianToBearingRange(ndim_state=6,
                                    mapping=[0, 2],
                                    noise_covar=np.eye(2))),
        (((-50, 50), (-50, 50), (-50, 50)),
            CartesianToElevationBearingRange(ndim_state=6,
                                             mapping=[0, 2, 4],
                                             noise_covar=np.eye(4)))
    ],
    ids=["Clutter2D", "Clutter3D"]
)
def test_ndim(clutter_rate, dist_params, meas_model):
    model_test = ClutterModel(clutter_rate=clutter_rate,
                              ndim_state=meas_model.ndim_state,
                              mapping=meas_model.mapping,
                              distribution=np.random.default_rng().uniform,
                              dist_params=dist_params)
    assert model_test.ndim == model_test.ndim_state


def test_seeding():
    from ....random import make_random_state
    from ....tests.seeding import check_seeding
    truths = {State(StateVector([0., 0.]), timestamp=datetime.datetime(2026, 1, 1))}

    def call(model, random_state):
        random_state = random_state if random_state is None else make_random_state(random_state)
        return [sorted(np.ravel(state.state_vector).tolist()
                       for state in model.function(truths, random_state=random_state))
                for _ in range(5)]

    check_seeding(
        lambda seed: ClutterModel(ndim_state=2, mapping=(0, 1), clutter_rate=3, seed=seed), call)
