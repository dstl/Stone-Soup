"""Test for updater.ensemble module"""
import datetime

import numpy as np
import pytest

from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.types.array import StateVectors
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.prediction import EnsembleStatePrediction
from stonesoup.tests.seeding import check_seeding
from stonesoup.updater.ensemble import EnsembleUpdater, EnsembleSqrtUpdater, \
    LinearisedEnsembleUpdater


@pytest.fixture(params=[True, False])
def model_on_detection(request):
    return request.param


@pytest.mark.parametrize(
        'ensemble_updater', [EnsembleUpdater, EnsembleSqrtUpdater, LinearisedEnsembleUpdater])
def test_ensemble(ensemble_updater, model_on_detection):

    # Initialize variables
    measurement_model = LinearGaussian(ndim_state=2, mapping=[0],
                                       noise_covar=np.array([[0.04]]), seed=2)
    timestamp = datetime.datetime(2021, 3, 5, 22, 3, 17)
    num_vectors = 200

    # Sample the ensemble from a local generator, and seed the measurement model's noise, so the
    # noise/no-noise covariance comparison below is deterministic
    rng = np.random.default_rng(1)
    test_ensemble = StateVectors(rng.multivariate_normal(
        [-6.45, 0.7], [[4.1123, 0.0013], [0.0013, 0.0365]], size=num_vectors).T)

    # Create Prediction, Measurement, and Updater
    prediction = EnsembleStatePrediction(test_ensemble,
                                         timestamp=timestamp)
    if model_on_detection:
        measurement = Detection(
            np.array([[-6.23]]), timestamp, measurement_model=measurement_model)
        updater = ensemble_updater(None)
    else:
        measurement = Detection(np.array([[-6.23]]), timestamp)
        updater = ensemble_updater(measurement_model)

    # Construct hypothesis

    hypothesis = SingleHypothesis(prediction=prediction,
                                  measurement=measurement)

    # Run updater

    updated_state = updater.update(hypothesis)

    assert updated_state.timestamp == timestamp
    assert updated_state.hypothesis.prediction == prediction
    assert updated_state.hypothesis.measurement == measurement
    assert updated_state.ndim == updated_state.hypothesis.prediction.ndim
    assert updated_state.num_vectors == \
           updated_state.hypothesis.prediction.num_vectors
    assert np.allclose(updated_state.sqrt_covar @ updated_state.sqrt_covar.T,
                       updated_state.covar)

    # Test updater runs with measurement prediction already in hypothesis.
    test_measurement_prediction = updater.predict_measurement(
        prediction, measurement_model=measurement.measurement_model)
    hypothesis = SingleHypothesis(prediction=prediction,
                                  measurement=measurement,
                                  measurement_prediction=test_measurement_prediction)
    updated_state = updater.update(hypothesis)

    assert updated_state.timestamp == timestamp
    assert updated_state.hypothesis.prediction == prediction
    assert updated_state.hypothesis.measurement == measurement
    assert updated_state.ndim == updated_state.hypothesis.prediction.ndim
    assert updated_state.num_vectors == \
           updated_state.hypothesis.prediction.num_vectors
    assert np.allclose(updated_state.sqrt_covar @ updated_state.sqrt_covar.T,
                       updated_state.covar)

    measurement_model.noise_covar += 1.  # Increase noise to confirm test
    if model_on_detection:
        updater = ensemble_updater(None)
    else:
        updater = ensemble_updater(measurement_model)
    noise_measurement_prediction = updater.predict_measurement(
        prediction, measurement_model=measurement.measurement_model)
    no_noise_measurement_prediction = updater.predict_measurement(
        prediction, measurement_model=measurement.measurement_model, measurement_noise=False)
    assert np.sum(np.trace(no_noise_measurement_prediction.covar)) \
        < np.sum(np.trace(noise_measurement_prediction.covar))


@pytest.mark.parametrize('ensemble_updater', [EnsembleUpdater, EnsembleSqrtUpdater])
def test_ensemble_seeding(ensemble_updater):
    timestamp = datetime.datetime(2026, 1, 1)
    ensemble = StateVectors(np.linspace([[-8.], [0.5]], [[-5.], [0.9]], 20, axis=1)[..., 0])
    measurement = Detection(np.array([[-6.23]]), timestamp)

    def call(updater, random_state):
        hypothesis = SingleHypothesis(
            prediction=EnsembleStatePrediction(ensemble, timestamp=timestamp),
            measurement=measurement)
        return updater.update(hypothesis, random_state=random_state).state_vector

    check_seeding(
        lambda seed: ensemble_updater(
            # Model unseeded, so its noise must be driven by the updater's random state
            LinearGaussian(ndim_state=2, mapping=[0], noise_covar=np.array([[0.04]])),
            seed=seed),
        call)
