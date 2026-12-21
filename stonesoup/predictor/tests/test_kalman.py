import datetime
import pytest
import numpy as np

from ...models.transition.linear import ConstantVelocity
from ...predictor.kalman import (
    KalmanPredictor, ExtendedKalmanPredictor, UnscentedKalmanPredictor,
    SqrtKalmanPredictor, CubatureKalmanPredictor, StochasticIntegrationPredictor,
    IteratedKalmanPredictor
    )
from ...types.prediction import GaussianStatePrediction
from ...types.state import GaussianState, SqrtGaussianState
from ...types.track import Track


@pytest.mark.parametrize(
    "PredictorClass, transition_model, prior_mean, prior_covar",
    [
        (   # Standard Kalman
            KalmanPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        ),
        (   # Extended Kalman
            ExtendedKalmanPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        ),
        (   # Unscented Kalman
            UnscentedKalmanPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        ),
        (   # cubature Kalman
            CubatureKalmanPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        ),
        (   # Stochastic Integration
            StochasticIntegrationPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        ),
        (   # Iterated
            IteratedKalmanPredictor,
            ConstantVelocity(noise_diff_coeff=0.1),
            np.array([[-6.45], [0.7]]),
            np.array([[4.1123, 0.0013],
                      [0.0013, 0.0365]])
        )
    ],
    ids=["standard", "extended", "unscented", "cubature", "stochasticIntegration", "iterated"]
)
def test_kalman(PredictorClass, transition_model,
                prior_mean, prior_covar):

    # Define time related variables
    timestamp = datetime.datetime.now()
    timediff = 2  # 2sec
    new_timestamp = timestamp + datetime.timedelta(seconds=timediff)
    time_interval = new_timestamp - timestamp

    # Define prior state
    prior = GaussianState(prior_mean,
                          prior_covar,
                          timestamp=timestamp)

    transition_model_matrix = transition_model.matrix(time_interval=time_interval)
    transition_model_covar = transition_model.covar(time_interval=time_interval)
    # Calculate evaluation variables
    eval_prediction = GaussianStatePrediction(
        transition_model_matrix @ prior.mean,
        transition_model_matrix@prior.covar@transition_model_matrix.T + transition_model_covar)

    # Initialise a kalman predictor
    predictor = PredictorClass(transition_model=transition_model)

    # Perform and assert state prediction
    prediction = predictor.predict(prior=prior,
                                   timestamp=new_timestamp)

    # Assert presence of transition model
    assert hasattr(prediction, 'transition_model')

    assert np.allclose(prediction.mean,
                       eval_prediction.mean, 0, atol=1.e-14)
    assert np.allclose(prediction.covar,
                       eval_prediction.covar, 0, atol=1.e-14)
    assert prediction.timestamp == new_timestamp

    # TODO: Test with Control Model


def test_lru_cache():
    predictor = KalmanPredictor(ConstantVelocity(noise_diff_coeff=0))

    timestamp = datetime.datetime.now()
    state = GaussianState([[0.], [1.]], np.diag([1., 1.]), timestamp)
    track = Track([state])

    prediction_time = timestamp + datetime.timedelta(seconds=1)
    prediction1 = predictor.predict(track, prediction_time)
    assert np.array_equal(prediction1.state_vector, np.array([[1.], [1.]]))

    prediction2 = predictor.predict(track, prediction_time)
    assert prediction2 is prediction1

    track.append(GaussianState([[1.], [1.]], np.diag([1., 1.]), prediction_time))
    prediction3 = predictor.predict(track, prediction_time)
    assert prediction3 is not prediction1


def test_sqrt_kalman():
    # Define time related variables
    timestamp = datetime.datetime.now()
    timediff = 2  # 2sec
    new_timestamp = timestamp + datetime.timedelta(seconds=timediff)

    # Define prior state
    prior_mean = np.array([[-6.45], [0.7]])
    prior_covar = np.array([[4.1123, 0.0013],
                            [0.0013, 0.0365]])
    prior = GaussianState(prior_mean,
                          prior_covar,
                          timestamp=timestamp)
    sqrt_prior_covar = np.linalg.cholesky(prior_covar)
    sqrt_prior = SqrtGaussianState(prior_mean, sqrt_prior_covar,
                                   timestamp=timestamp)

    transition_model = ConstantVelocity(noise_diff_coeff=0.1)

    # Initialise a kalman predictor
    predictor = KalmanPredictor(transition_model=transition_model)
    sqrt_predictor = SqrtKalmanPredictor(transition_model=transition_model)
    # Can swap out this method
    sqrt_predictor = SqrtKalmanPredictor(transition_model=transition_model, qr_method=True)

    # Perform and assert state prediction
    prediction = predictor.predict(prior=prior, timestamp=new_timestamp)
    sqrt_prediction = sqrt_predictor.predict(prior=sqrt_prior,
                                             timestamp=new_timestamp)

    # Assert presence of transition model
    assert hasattr(prediction, 'transition_model')

    assert np.allclose(prediction.mean, sqrt_prediction.mean, 0, atol=1.e-14)
    assert np.allclose(prediction.covar,
                       sqrt_prediction.sqrt_covar@sqrt_prediction.sqrt_covar.T, 0,
                       atol=1.e-14)
    assert np.allclose(prediction.covar, sqrt_prediction.covar, 0, atol=1.e-14)
    assert prediction.timestamp == sqrt_prediction.timestamp


def test_iterated():
    # Test that the iterated kalman predictor returns same result as the EKF for number of
    # iterations = 1. And then doesn't for a larger number of iterations.

    # Define time related variables
    timestamp = datetime.datetime.now()
    timediff = 2  # 2sec
    new_timestamp = timestamp + datetime.timedelta(seconds=timediff)
    time_interval = new_timestamp - timestamp

    # Define prior state
    prior_mean = np.array([[-6.45], [0.7]])
    prior_covar = np.array([[4.1123, 0.0013],
                            [0.0013, 0.0365]])
    prior = GaussianState(prior_mean,
                          prior_covar,
                          timestamp=timestamp)

    # TODO: wait for suitable 1d non-linear model to be implemented. For now, just use a linear
    # model.
    transition_model = ConstantVelocity(noise_diff_coeff=0.1)

    transition_model_matrix = transition_model.matrix(time_interval=time_interval)
    transition_model_covar = transition_model.covar(time_interval=time_interval)

    # Calculate evaluation variables
    eval_prediction = GaussianStatePrediction(
        transition_model_matrix @ prior.mean,
        transition_model_matrix@prior.covar@transition_model_matrix.T + transition_model_covar)

    # Initialise an iterated predictor
    predictor = IteratedKalmanPredictor(transition_model=transition_model, nsteps=25)

    # Perform and assert state prediction
    prediction = predictor.predict(prior=prior, timestamp=new_timestamp)

    # Assert presence of transition model
    assert hasattr(prediction, 'transition_model')

    assert np.allclose(prediction.mean,
                       eval_prediction.mean, 0, atol=1.e-14)
    # TODO: When the non-linear model is implemented change the following assertion to be False.
    # TODO: For now, it is True as the EKF and Iterated KF will return the same for a linear model.
    assert np.allclose(prediction.covar,
                       eval_prediction.covar, 0, atol=1.e-14)
    assert prediction.timestamp == new_timestamp


def test_stochastic_integration_seeding():
    from ...models.transition.nonlinear import ConstantTurn
    from ...tests.seeding import check_seeding
    timestamp = datetime.datetime(2026, 1, 1)
    prior = GaussianState(np.array([[0.], [1.], [0.], [1.], [0.1]]),
                          np.diag([1., 0.5, 1., 0.5, 0.01]), timestamp=timestamp)
    # Nonlinear model, as stochastic integration is exact (independent of seed) for linear models
    transition_model = ConstantTurn(
        linear_noise_coeffs=np.array([0.1, 0.1]), turn_noise_coeff=0.01)
    check_seeding(
        lambda seed: StochasticIntegrationPredictor(transition_model, SIorder=3, seed=seed),
        lambda predictor, random_state: predictor.predict(
            prior, timestamp + datetime.timedelta(seconds=1),
            random_state=random_state).covar)
