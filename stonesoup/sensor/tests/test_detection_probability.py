import pytest
import numpy as np

from ..detection_probability import (
    ConstantDetectionProbability, ExponentialDecayDetectionProbability,
    SigmoidDetectionProbability)
from ...types.state import State
from ...models.measurement.nonlinear import (CartesianToBearingRange,
                                             CartesianToElevationBearingRange)


@pytest.mark.parametrize("p_d", [0.3, 0.7, 1.])
def test_constant_detection_probability(p_d):
    detection_probability = ConstantDetectionProbability(p_d=p_d)
    assert detection_probability() == p_d


@pytest.mark.parametrize("measurement_model", [
    CartesianToBearingRange(mapping=(0, 1),
                            noise_covar=np.diag([1, 1]),
                            ndim_state=3),
    CartesianToElevationBearingRange(mapping=(0, 1, 2),
                                     noise_covar=np.diag([1, 1, 1]),
                                     ndim_state=3)])
@pytest.mark.parametrize("state", [State([0, 1, 0]), State([1, 0, 0]),
                                   State([10, 0, 0]), State([0, 10, 0]),
                                   State([100, 0, 0]), State([0, 100, 0])])
def test_exponential_decay_detection_probability(measurement_model, state):
    detection_probability = ExponentialDecayDetectionProbability(decay_rate=10)
    p_d = detection_probability(state, measurement_model=measurement_model)
    assert p_d == np.exp(-np.linalg.norm(state.state_vector)/10)


@pytest.mark.parametrize("measurement_model", [
    CartesianToBearingRange(mapping=(0, 1),
                            noise_covar=np.diag([1, 1]),
                            ndim_state=3),
    CartesianToElevationBearingRange(mapping=(0, 1, 2),
                                     noise_covar=np.diag([1, 1, 1]),
                                     ndim_state=3)])
@pytest.mark.parametrize("state", [State([0, 1, 0]), State([1, 0, 0]),
                                   State([10, 0, 0]), State([0, 10, 0]),
                                   State([100, 0, 0]), State([0, 100, 0])])
def test_sigmoid_detection_probability(measurement_model, state):
    detection_probability = SigmoidDetectionProbability(decay_rate=10, midpoint=10)
    p_d = detection_probability(state, measurement_model=measurement_model)
    assert p_d == 1 - 1/(1 + np.exp(-(np.linalg.norm(state.state_vector)-10)/10))
