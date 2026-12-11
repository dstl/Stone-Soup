"""Tests the various Kalman-based smoothers. This test replicates that the exists/existed in
test_lineargaussian"""

import pytest
import numpy as np
from datetime import datetime, timedelta

from stonesoup.types.detection import Detection
from stonesoup.types.multihypothesis import MultipleHypothesis
from stonesoup.types.state import GaussianState
from stonesoup.types.prediction import GaussianStatePrediction
from stonesoup.types.track import Track
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.models.transition.linear import ConstantVelocity
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.types.update import GaussianStateUpdate
from stonesoup.updater.kalman import KalmanUpdater
from stonesoup.smoother.kalman import KalmanSmoother, ExtendedKalmanSmoother, \
    UnscentedKalmanSmoother, StochasticIntegrationSmoother


@pytest.fixture(
    params=[
        KalmanSmoother,  # Standard Kalman
        ExtendedKalmanSmoother,  # Extended Kalman
        UnscentedKalmanSmoother,  # Unscented Kalman
        StochasticIntegrationSmoother  # Stochastic Integration Smoother
    ],
    ids=["standard", "extended", "unscented", "sif"]
)
def smoother_class(request):
    return request.param


@pytest.mark.parametrize("multi_hypothesis", [False, True],
                         ids=["SingleHypothesis", "MultipleHypothesis"])
def test_kalman_smoother(smoother_class, multi_hypothesis):

    # First create a track from some detections and then smooth - check the output.

    # Setup list of Detections
    start = datetime.now()
    times = [start + timedelta(seconds=i) for i in range(0, 5)]

    measurements = [
        np.array([[2.486559674128609]]),
        np.array([[2.424165626519697]]),
        np.array([[6.603176662762473]]),
        np.array([[9.329099124074590]]),
        np.array([[14.637975326666801]]),
    ]

    detections = [Detection(m, timestamp=timest) for m, timest in zip(measurements, times)]

    # Setup models.
    trans_model = ConstantVelocity(noise_diff_coeff=1)
    meas_model = LinearGaussian(ndim_state=2, mapping=[0], noise_covar=np.array([[0.4]]))

    # Tracking components
    predictor = KalmanPredictor(transition_model=trans_model)
    updater = KalmanUpdater(measurement_model=meas_model)

    # Prior
    cstate = GaussianState(np.ones([2, 1]), np.eye(2), timestamp=start)
    track = Track()

    for detection in detections:
        # Predict
        pred = predictor.predict(cstate, timestamp=detection.timestamp)
        # form hypothesis
        hypothesis = SingleHypothesis(pred, detection)
        # Update
        cstate = updater.update(hypothesis)
        # write to track
        if multi_hypothesis:
            cstate.hypothesis = MultipleHypothesis([hypothesis])
        track.append(cstate)

    smoother = smoother_class(transition_model=trans_model)
    smoothed_track = smoother.smooth(track)
    smoothed_state_vectors = [
        state.state_vector for state in smoothed_track]

    # Verify Values
    target_smoothed_vectors = [
        np.array([[1.688813974839928], [1.267196351952188]]),
        np.array([[3.307200214998506], [2.187167840595264]]),
        np.array([[6.130402001958210], [3.308896367021604]]),
        np.array([[9.821303658438408], [4.119557021638030]]),
        np.array([[14.257730973981149], [4.594862462495096]])
    ]

    assert np.allclose(smoothed_state_vectors, target_smoothed_vectors)

    # Check that a prediction is smoothable and that no error chucked
    # Also remove the transition model and use the one provided by the smoother
    track[1] = GaussianStatePrediction(pred.state_vector, pred.covar, timestamp=pred.timestamp)
    smoothed_track2 = smoother.smooth(track)
    assert isinstance(smoothed_track2[1], GaussianStatePrediction)

    # Check appropriate error chucked if not GaussianStatePrediction/Update
    track[-1] = detections[-1]
    with pytest.raises(TypeError):
        smoother._prediction(track[-1])


def test_multi_prediction_exception(smoother_class):
    """Check error raised with multi-hypothesis with multiple predictions"""
    start = datetime.now()
    track = Track()
    track.states = [
        GaussianStateUpdate(
            state_vector=[1],
            covar=[[1]],
            timestamp=start,
            hypothesis=MultipleHypothesis([
                SingleHypothesis(
                    GaussianStatePrediction([1], [[1]], timestamp=start), None),
                SingleHypothesis(
                    GaussianStatePrediction([2], [[1]], timestamp=start), None),
                ])
        ),
        GaussianStateUpdate(
            state_vector=[1],
            covar=[[1]],
            timestamp=start+timedelta(1),
            hypothesis=MultipleHypothesis([
                SingleHypothesis(
                    GaussianStatePrediction([1], [[1]], timestamp=start+timedelta(1)), None),
                SingleHypothesis(
                    GaussianStatePrediction([2], [[1]], timestamp=start+timedelta(1)), None),
            ])
        )
    ]
    smoother = smoother_class(transition_model=ConstantVelocity(1))
    with pytest.raises(
            ValueError, match="Track has MultipleHypothesis updates with multiple predictions"):
        smoother._prediction(track[0])


def test_stochastic_integration_seeding():
    from stonesoup.models.transition.nonlinear import ConstantTurn
    from stonesoup.predictor.kalman import ExtendedKalmanPredictor
    from stonesoup.updater.kalman import ExtendedKalmanUpdater
    from stonesoup.tests.seeding import check_seeding
    start = datetime(2026, 1, 1)
    # Nonlinear model, as stochastic integration is exact (independent of seed) for linear models
    trans_model = ConstantTurn(linear_noise_coeffs=np.array([0.1, 0.1]), turn_noise_coeff=0.01)
    predictor = ExtendedKalmanPredictor(transition_model=trans_model)
    updater = ExtendedKalmanUpdater(
        measurement_model=LinearGaussian(ndim_state=5, mapping=[0, 2], noise_covar=np.eye(2)))
    state = GaussianState(np.array([[0.], [1.], [0.], [1.], [0.1]]),
                          np.diag([1., 0.5, 1., 0.5, 0.01]), timestamp=start)
    track = Track()
    for i, value in enumerate([[1.1, 0.9], [2.0, 2.1], [2.8, 3.2], [3.5, 4.4]]):
        prediction = predictor.predict(state, timestamp=start + timedelta(seconds=i + 1))
        state = updater.update(SingleHypothesis(
            prediction, Detection(np.array([value]).T, timestamp=prediction.timestamp)))
        track.append(state)

    check_seeding(
        lambda seed: StochasticIntegrationSmoother(trans_model, SIorder=3, seed=seed),
        lambda smoother, random_state: [
            state.covar for state in smoother.smooth(track, random_state=random_state)])


def test_smoother_with_missed_detections(smoother_class):
    """Check states before missed detections (predictions in the track) are smoothed."""
    start = datetime(2026, 1, 1)
    trans_model = ConstantVelocity(noise_diff_coeff=0.5)
    predictor = KalmanPredictor(trans_model)
    updater = KalmanUpdater(LinearGaussian(ndim_state=2, mapping=[0], noise_covar=[[1.]]))

    track = Track([GaussianState([[0], [1]], np.diag([10, 10]), timestamp=start)])
    # None is mimicking a missed detection
    for i, measurement in enumerate([1.2, 1.9, None, None, 5.3, 5.8, None, 8.1], 1):
        prediction = predictor.predict(track[-1], timestamp=start + timedelta(seconds=i))
        if measurement is None:
            track.append(prediction)
        else:
            detection = Detection([[measurement]], timestamp=prediction.timestamp)
            track.append(updater.update(SingleHypothesis(prediction, detection)))

    smoothed_track = smoother_class(transition_model=trans_model).smooth(track)
    # Every state (except the prior and last) has a later measurement, so smoothing must
    # reduce its uncertainty
    for state, smoothed_state in zip(track[1:-1], smoothed_track[1:-1]):
        assert np.trace(smoothed_state.covar) < np.trace(state.covar)
