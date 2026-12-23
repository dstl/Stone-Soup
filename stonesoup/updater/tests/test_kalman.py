import datetime

import pytest
import numpy as np

from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.prediction import (
    GaussianStatePrediction, GaussianMeasurementPrediction)
from stonesoup.types.state import GaussianState, SqrtGaussianState
from stonesoup.updater.kalman import (KalmanUpdater,
                                      ExtendedKalmanUpdater,
                                      UnscentedKalmanUpdater,
                                      SqrtKalmanUpdater,
                                      IteratedKalmanUpdater,
                                      SchmidtKalmanUpdater,
                                      CubatureKalmanUpdater,
                                      StochasticIntegrationUpdater)
from stonesoup.predictor.kalman import CubatureKalmanPredictor
from stonesoup.models.transition.linear import (CombinedLinearGaussianTransitionModel,
                                                ConstantVelocity)


@pytest.fixture(params=[KalmanUpdater, ExtendedKalmanUpdater, UnscentedKalmanUpdater,
                        IteratedKalmanUpdater, SchmidtKalmanUpdater, CubatureKalmanUpdater,
                        StochasticIntegrationUpdater])
def updater_class(request):
    return request.param


@pytest.fixture(params=[True, False])
def use_joseph_cov(request):
    return request.param


def test_kalman_covariance_stability():
    # input data
    measurement_model = LinearGaussian(
        ndim_state=6,
        mapping=[0, 2, 4],
        noise_covar=np.zeros((3, 3)),
    )
    prediction = GaussianStatePrediction(
        state_vector=np.zeros((6, 1)),
        covar=np.array([
            [1.64385383e+06,  1.00001250e+06, -2.48073899e+05,
                -5.86573934e-08, -4.03756199e+05, -5.86573934e-08],
            [1.00001250e+06,  1.00002500e+06,  5.24472545e-09,
                0.00000000e+00, -3.90355011e-08,  0.00000000e+00],
            [-2.48073899e+05,  5.24472545e-09,  2.03087457e+06,
                1.92001250e+06,  1.58877383e+05,  1.34045255e-08],
            [-5.86573934e-08,  0.00000000e+00,  1.92001250e+06,
                1.92002500e+06, -2.38775732e-09,  0.00000000e+00],
            [-4.03756199e+05, -3.90355011e-08,  1.58877383e+05,
                -2.38775732e-09,  2.19190854e+06,  1.92001250e+06],
            [-5.86573934e-08,  0.00000000e+00,  1.34045255e-08,
                0.00000000e+00,  1.92001250e+06,  1.92002500e+06]
        ])
    )
    measurement_prediction = GaussianMeasurementPrediction(
        state_vector=np.zeros((3, 1)),
        covar=np.array([
            [4.25607853e-02,  3.37582173e-03, -1.40573707e+00],
            [3.37582173e-03,  4.18898195e-02, -2.22353400e+01],
            [-1.40573707e+00, -2.22353400e+01,  3.24759672e+06],
        ]),
        cross_covar=np.array([
            [-6.70207286e+01,  2.17782708e+02,  3.13723904e+06],
            [-6.13505872e+01,  1.99344484e+02,  1.56529358e+06],
            [-5.19907012e+02,  7.23354556e+01, -1.70022791e+06],
            [-5.18271180e+02,  7.80151873e+01, -1.08255080e+06],
            [1.95377768e+02,  4.52672009e+02, -2.79383465e+06],
            [1.90861853e+02,  4.59621649e+02, -1.78870865e+06],
        ]),
    )
    measurement = Detection(
        state_vector=np.zeros((3, 1)),
        timestamp=datetime.datetime.fromtimestamp(0),
    )

    # check assumptions, all covariances are positive definite
    assert np.all(np.linalg.eigvals(prediction.covar) > 0)
    assert np.all(np.linalg.eigvals(measurement_prediction.covar) > 0)

    # create cubature kalman filter
    transition_model = CombinedLinearGaussianTransitionModel([
        ConstantVelocity(0),
        ConstantVelocity(0),
        ConstantVelocity(0),
    ])
    updater = CubatureKalmanUpdater(
        measurement_model=measurement_model,
        force_positive_definite_covariance=True,
    )
    predictor = CubatureKalmanPredictor(transition_model)

    # compute update
    update = updater.update(SingleHypothesis(
        prediction=prediction,
        measurement=measurement,
        measurement_prediction=measurement_prediction,
    ))

    # predict state
    predicted_state = predictor.predict(update, timestamp=datetime.datetime.fromtimestamp(1))

    # check results
    assert np.all(np.isfinite(predicted_state.state_vector))
    assert np.all(np.isfinite(predicted_state.covar))
    assert np.all(np.linalg.eigvals(predicted_state.covar) > 0)


def test_kalman(updater_class, use_joseph_cov):
    measurement_model = LinearGaussian(ndim_state=2, mapping=[0],
                                       noise_covar=np.array([[0.04]]))
    prediction = GaussianStatePrediction(np.array([[-6.45], [0.7]]),
                                         np.array([[4.1123, 0.0013],
                                                   [0.0013, 0.0365]]))
    measurement = Detection(np.array([[-6.23]]))

    # Calculate evaluation variables
    eval_measurement_prediction = GaussianMeasurementPrediction(
        measurement_model.matrix() @ prediction.mean,
        measurement_model.matrix() @ prediction.covar
        @ measurement_model.matrix().T
        + measurement_model.covar(),
        cross_covar=prediction.covar @ measurement_model.matrix().T)
    kalman_gain = eval_measurement_prediction.cross_covar @ np.linalg.inv(
        eval_measurement_prediction.covar)
    eval_posterior = GaussianState(
        prediction.mean
        + kalman_gain @ (measurement.state_vector
                         - eval_measurement_prediction.mean),
        prediction.covar
        - kalman_gain@eval_measurement_prediction.covar @ kalman_gain.T)

    # Initialise a kalman updater
    updater = updater_class(measurement_model=measurement_model, use_joseph_cov=use_joseph_cov)

    # Get and assert measurement prediction without measurement noise
    measurement_prediction = updater.predict_measurement(prediction, measurement_noise=False)
    assert np.allclose(measurement_prediction.mean,
                       eval_measurement_prediction.mean,
                       0, atol=1.e-13)
    assert np.allclose(measurement_prediction.covar,
                       eval_measurement_prediction.covar - measurement_model.covar(),
                       0, atol=1.e-13)
    assert np.allclose(measurement_prediction.cross_covar,
                       eval_measurement_prediction.cross_covar,
                       0, atol=1.e-13)

    # Get and assert measurement prediction
    measurement_prediction = updater.predict_measurement(prediction)
    assert np.allclose(measurement_prediction.mean,
                       eval_measurement_prediction.mean,
                       0, atol=1.e-13)
    assert np.allclose(measurement_prediction.covar,
                       eval_measurement_prediction.covar,
                       0, atol=1.e-13)
    assert np.allclose(measurement_prediction.cross_covar,
                       eval_measurement_prediction.cross_covar,
                       0, atol=1.e-13)

    # Perform and assert state update (without measurement prediction)
    posterior = updater.update(SingleHypothesis(
        prediction=prediction,
        measurement=measurement))
    assert np.allclose(posterior.mean, eval_posterior.mean, 0, atol=1.e-13)
    assert np.allclose(posterior.covar, eval_posterior.covar, 0, atol=1.e-13)
    assert np.array_equal(posterior.hypothesis.prediction, prediction)
    assert np.allclose(
        posterior.hypothesis.measurement_prediction.state_vector,
        measurement_prediction.state_vector, 0, atol=1.e-13)
    assert np.allclose(posterior.hypothesis.measurement_prediction.covar,
                       measurement_prediction.covar, 0, atol=1.e-13)
    assert np.array_equal(posterior.hypothesis.measurement, measurement)
    assert posterior.timestamp == prediction.timestamp

    # Perform and assert state update
    posterior = updater.update(SingleHypothesis(
        prediction=prediction,
        measurement=measurement,
        measurement_prediction=measurement_prediction))
    assert np.allclose(posterior.mean, eval_posterior.mean, 0, atol=1.e-13)
    assert np.allclose(posterior.covar, eval_posterior.covar, 0, atol=1.e-13)
    assert np.array_equal(posterior.hypothesis.prediction, prediction)
    assert np.allclose(
        posterior.hypothesis.measurement_prediction.state_vector,
        measurement_prediction.state_vector, 0, atol=1.e-13)
    assert np.allclose(posterior.hypothesis.measurement_prediction.covar,
                       measurement_prediction.covar, 0, atol=1.e-13)
    assert np.array_equal(posterior.hypothesis.measurement, measurement)
    assert posterior.timestamp == prediction.timestamp


def test_sqrt_kalman():
    measurement_model = LinearGaussian(ndim_state=2, mapping=[0],
                                       noise_covar=np.array([[0.04]]))
    prediction = GaussianStatePrediction(np.array([[-6.45], [0.7]]),
                                         np.array([[4.1123, 0.0013],
                                                   [0.0013, 0.0365]]))
    sqrt_prediction = SqrtGaussianState(prediction.state_vector,
                                        np.linalg.cholesky(prediction.covar))
    measurement = Detection(np.array([[-6.23]]))

    # Calculate evaluation variables
    eval_measurement_prediction = GaussianMeasurementPrediction(
        measurement_model.matrix() @ prediction.mean,
        measurement_model.matrix() @ prediction.covar
        @ measurement_model.matrix().T
        + measurement_model.covar(),
        cross_covar=prediction.covar @ measurement_model.matrix().T)
    kalman_gain = eval_measurement_prediction.cross_covar @ np.linalg.inv(
        eval_measurement_prediction.covar)
    eval_posterior = GaussianState(
        prediction.mean
        + kalman_gain @ (measurement.state_vector
                         - eval_measurement_prediction.mean),
        prediction.covar
        - kalman_gain @ eval_measurement_prediction.covar @ kalman_gain.T)

    # Test Square root form returns the same as standard form
    updater = KalmanUpdater(measurement_model=measurement_model)
    sqrt_updater = SqrtKalmanUpdater(measurement_model=measurement_model, qr_method=False)
    qr_updater = SqrtKalmanUpdater(measurement_model=measurement_model, qr_method=True)

    posterior = updater.update(SingleHypothesis(prediction=prediction,
                                                measurement=measurement))
    posterior_s = sqrt_updater.update(SingleHypothesis(prediction=sqrt_prediction,
                                                       measurement=measurement))
    posterior_q = qr_updater.update(SingleHypothesis(prediction=sqrt_prediction,
                                                     measurement=measurement))

    assert np.allclose(posterior_s.mean, eval_posterior.mean, 0, atol=1.e-14)
    assert np.allclose(posterior_q.mean, eval_posterior.mean, 0, atol=1.e-14)
    assert np.allclose(posterior.covar, eval_posterior.covar, 0, atol=1.e-14)
    assert np.allclose(eval_posterior.covar,
                       posterior_s.sqrt_covar@posterior_s.sqrt_covar.T, 0,
                       atol=1.e-14)
    assert np.allclose(posterior.covar,
                       posterior_s.sqrt_covar@posterior_s.sqrt_covar.T, 0,
                       atol=1.e-14)
    assert np.allclose(posterior.covar,
                       posterior_q.sqrt_covar@posterior_q.sqrt_covar.T, 0,
                       atol=1.e-14)
    # I'm not sure this is going to be true in all cases. Keep in order to find edge cases
    assert np.allclose(posterior_s.covar, posterior_q.covar, 0, atol=1.e-14)

    # Next create a prediction with a covariance that will cause problems
    prediction = GaussianStatePrediction(np.array([[-6.45], [0.7]]),
                                         np.array([[1e24, 1e-24],
                                                   [1e-24, 1e24]]))
    sqrt_prediction = SqrtGaussianState(prediction.state_vector,
                                        np.linalg.cholesky(prediction.covar))

    posterior = updater.update(SingleHypothesis(prediction=prediction,
                                                measurement=measurement))
    posterior_s = sqrt_updater.update(SingleHypothesis(
        prediction=sqrt_prediction, measurement=measurement))
    posterior_q = qr_updater.update(SingleHypothesis(prediction=sqrt_prediction,
                                                     measurement=measurement))

    # The new posterior will  be
    eval_posterior = GaussianState(
        prediction.mean
        + kalman_gain @ (measurement.state_vector
                         - eval_measurement_prediction.mean),
        np.array([[0.04, 0],
                  [0, 1e24]]))  # Accessed by looking through the Decimal() quantities...
    # It's actually [0.039999999999 1e-48], [1e-24 1e24 + 1e-48]] ish

    # Test that the square root form succeeds where the standard form fails
    assert not np.allclose(posterior.covar, eval_posterior.covar, rtol=5.e-3)
    assert np.allclose(posterior_s.sqrt_covar@posterior_s.sqrt_covar.T,
                       eval_posterior.covar, rtol=5.e-3)
    assert np.allclose(posterior_q.sqrt_covar@posterior_s.sqrt_covar.T,
                       eval_posterior.covar, rtol=5.e-3)


def test_schmidtkalman():
    """Ensure that the SKF returns the same as the KF for a sensible set of consider parameters."""

    nelements = 100
    # Create a state vector with a bunch of consider variables
    consider = np.ones(nelements, dtype=bool)
    consider[0] = False
    consider[2] = False

    state_vector = np.ones(nelements) * 10
    state_vector[0] = -6.45
    state_vector[2] = 0.7

    covariance = np.diag(np.ones(nelements))
    covariance_con = np.diag(np.ones(nelements-2))
    covariance_noncon = np.array([[4.1123, 0.0013], [0.0013, 0.0365]])
    covariance[np.ix_(~consider, ~consider)] = covariance_noncon
    covariance[np.ix_(consider, consider)] = covariance_con

    prediction = GaussianStatePrediction(state_vector, covariance)
    measurement_model = LinearGaussian(ndim_state=nelements, mapping=[0],
                                       noise_covar=np.array([[0.04]]))
    measurement = Detection(np.array([[-6.23]]))

    hypothesis = SingleHypothesis(prediction, measurement)

    updater = KalmanUpdater(measurement_model)
    sk_updater = SchmidtKalmanUpdater(measurement_model, consider=consider)
    update = updater.update(hypothesis)
    sk_update = sk_updater.update(hypothesis)

    assert np.allclose(update.mean, sk_update.mean)
    assert np.allclose(update.covar, sk_update.covar)


def test_stochastic_integration_seeding():
    from ...tests.seeding import check_seeding
    from ...models.measurement.nonlinear import CartesianToBearingRange
    timestamp = datetime.datetime(2026, 1, 1)
    prediction = GaussianStatePrediction(
        np.array([[10.], [1.], [5.], [1.]]), np.diag([1., 0.5, 1., 0.5]), timestamp=timestamp)
    measurement_model = CartesianToBearingRange(4, (0, 2), np.diag([0.01, 1]))
    measurement = Detection(np.array([[0.46], [11.]]), timestamp, measurement_model)

    check_seeding(
        lambda seed: StochasticIntegrationUpdater(SIorder=3, seed=seed),
        lambda updater, random_state: updater.update(
            SingleHypothesis(prediction, measurement), random_state=random_state).covar)
