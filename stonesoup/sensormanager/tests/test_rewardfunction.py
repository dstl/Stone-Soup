import copy
from datetime import datetime, timedelta

import pytest
import numpy as np

from ...base import Property
from ..reward import (RewardFunction, AdditiveRewardFunction, MultiplicativeRewardFunction,
                      ExistenceLikelihoodRewardFunction, FOVInteractionRewardFunction,
                      AOIRewardFunction2D)
from ...sensor.sensor import Sensor
from ...models.transition.linear import CombinedLinearGaussianTransitionModel, \
    ConstantVelocity
from ...predictor.particle import ParticlePredictor
from ...sensor.radar import RadarRotatingBearingRange
from ...types.array import StateVector, StateVectors
from ...types.state import ParticleState, State
from ...types.track import Track
from ...types.shape import AreaOfInterest


class DummyRewardFunction(RewardFunction):
    def __init__(self, *args, **kwargs):
        self.score = kwargs["score"]

    def __call__(self, config, tracks, metric_time, *args, **kwargs):
        return self.score


class DummyUpdater:
    pass


class DummySensor(Sensor):
    position: State = Property()

    def add_actions(self, actions):
        pass

    def act(self, metric_time, noise=False):
        pass

    def measure(self, ground_truths, noise, **kwargs):
        pass

    def measurement_model(self):
        pass


class DummyAction:
    pass


class DummyPredictor:
    def predict(self, track, timestamp=None):
        # Just return a dummy state (as a list or object)
        return State([10, 0, 10, 0])


@pytest.mark.parametrize(
        "reward_function, score_list, weights, output",
        [
            (
                DummyRewardFunction,
                [1, 2],
                None,
                3
            ),
            (
                DummyRewardFunction,
                [0, -2],
                None,
                -2
            ),
            (
                DummyRewardFunction,
                [0, -2],
                [0.5, 0.5],
                -1
            ),
            (
                DummyRewardFunction,
                [3, 2],
                [0.4, 0.6],
                2.4
            ),
            (
                DummyRewardFunction,
                [3, 2, 1],
                [0.5, 0.4, 0.1],
                2.4
            )
        ]
)
def test_additive(reward_function, score_list, weights, output):
    additive = AdditiveRewardFunction(
        reward_function_list=[reward_function(score=score) for score in score_list],
        weights=weights)
    assert np.allclose(additive(config=None, tracks=None, metric_time=None), output)


@pytest.mark.parametrize(
        "reward_function, score_list, weights, output",
        [
            (
                DummyRewardFunction,
                [1, 2],
                None,
                2
            ),
            (
                DummyRewardFunction,
                [2, 3],
                [1, 1],
                6
            ),
            (
                DummyRewardFunction,
                [-2, 5],
                [0.5, 0.5],
                -2.5
            )
        ]
)
def test_multiplicative(reward_function, score_list, weights, output):
    multiplicative = MultiplicativeRewardFunction(
        reward_function_list=[reward_function(score=score) for score in score_list],
        weights=weights)
    assert np.allclose(multiplicative(config=None, tracks=None, metric_time=None), output)


def test_unequal_multiplicative():
    multiplicative = MultiplicativeRewardFunction(
        reward_function_list=[DummyRewardFunction(score=1), DummyRewardFunction(score=2)],
        weights=[1, 2, 3])
    with pytest.raises(IndexError):
        multiplicative(config=None, tracks=None, metric_time=None)


def test_unequal_additive():
    additive = AdditiveRewardFunction(
        reward_function_list=[DummyRewardFunction(score=1), DummyRewardFunction(score=2)],
        weights=[1, 2, 3])
    with pytest.raises(IndexError):
        additive(config=None, tracks=None, metric_time=None)


@pytest.fixture
def fov_reward():
    return FOVInteractionRewardFunction(
        predictor=DummyPredictor(),
        updater=DummyUpdater(),
        sensor_fov_radius=20.0,
        target_fov_radius=10.0,
        sensor_mapping=[0, 2],
        target_mapping=[0, 2])


@pytest.mark.parametrize(
        "sensor_state, track_state, expected_reward",
        [
            (
                State([10, 0, 10, 0]),
                State([10, 0, 10, 0]),
                1.0
            ),
            (
                State([100, 0, 100, 0]),
                State([0, 0, 0, 0]),
                -1.0
            ),
            (
                State([9, 0, 9, 0]),
                State([10, 0, 10, 0]),
                1.0
            ),
            (
                State([0, 0, 0, 0]),
                State([15, 0, 0, 0]),
                2.0
            )
        ]
)
def test_fov_interaction_reward(fov_reward, sensor_state, track_state, expected_reward):
    sensor = DummySensor(sensor_state)
    config = {sensor: [DummyAction()]}
    tracks = {Track(track_state)}
    metric_time = datetime.now()
    reward = fov_reward(config, tracks, metric_time)
    assert reward == expected_reward


class DummyTrack:
    def __init__(self, state_vector):
        self.state_vector = state_vector


@pytest.mark.parametrize(
    "area_kwargs, interest_thresholds, access_thresholds, default_score, expected_score",
    [
        (
            {"xmin": 0.0, "xmax": 10.0, "ymin": 0.0, "ymax": 10.0,
             "interest": 5, "access": 4},
            {1: DummyRewardFunction(score=10)},
            {1: DummyRewardFunction(score=20)},
            1,
            30,
        ),
        (
            {"xmin": 0.0, "xmax": 10.0, "ymin": 0.0, "ymax": 10.0,
             "interest": 5, "access": 0},
            {1: DummyRewardFunction(score=7)},
            None,
            1,
            7,
        ),
        (
            {"xmin": 0.0, "xmax": 10.0, "ymin": 0.0, "ymax": 10.0,
             "interest": 0, "access": 5},
            None,
            {1: DummyRewardFunction(score=11)},
            1,
            11,
        ),
        (
            {"xmin": 0.0, "xmax": 10.0, "ymin": 0.0, "ymax": 10.0,
             "interest": 0, "access": 0},
            {1: DummyRewardFunction(score=7)},
            {1: DummyRewardFunction(score=11)},
            2,
            2,
        ),
    ],
)
def test_aoi_reward2d_threshold_matching(area_kwargs, interest_thresholds,
                                         access_thresholds, default_score,
                                         expected_score):
    area = AreaOfInterest(**area_kwargs)
    aoi_reward = AOIRewardFunction2D(
        interest_thresholds=interest_thresholds,
        access_thresholds=access_thresholds,
        default_reward=DummyRewardFunction(score=default_score),
        areas=[area],
        target_mapping=(0, 1),
    )

    assert aoi_reward(config=None, tracks={DummyTrack([5.0, 5.0])}, metric_time=None) == expected_score  # noqa: E501


@pytest.fixture
def search_scenario():
    timestamp = datetime(2026, 1, 1)
    # Search cells at bearings 0, pi/2, pi and -pi/2 from sensor
    cells = StateVectors([[10, 0, 0, 0], [0, 0, 10, 0], [-10, 0, 0, 0], [0, 0, -10, 0]]).T
    search_state = ParticleState(cells, weight=np.array([0.3, 0.2, 0.05, 0.05]),
                                 timestamp=timestamp)
    predictor = ParticlePredictor(
        CombinedLinearGaussianTransitionModel([ConstantVelocity(1e-6)]*2))
    sensor = RadarRotatingBearingRange(
        position_mapping=(0, 2), noise_covar=np.eye(2), position=StateVector([0, 0]),
        ndim_state=4, rpm=60, fov_angle=np.radians(30), dwell_centre=StateVector([0.0]),
        max_range=np.inf, resolution=np.radians(90))
    sensor.timestamp = timestamp
    return timestamp, search_state, predictor, sensor


def _dwell_config(sensor, timestamp, bearing):
    for actions in sensor.actions(timestamp):
        for action in actions:
            if np.isclose(float(action.target_value), bearing):
                return {sensor: [action]}


def test_existence_likelihood_reward(search_scenario):
    timestamp, search_state, predictor, sensor = search_scenario
    original_log_weight = search_state.log_weight.copy()
    next_time = timestamp + timedelta(seconds=1)

    reward_function = ExistenceLikelihoodRewardFunction(predictor, detection_probability=0.9)
    with pytest.raises(ValueError, match="Search state has not been provided"):
        reward_function(_dwell_config(sensor, next_time, 0), set(), next_time)

    reward = reward_function(_dwell_config(sensor, next_time, 0), set(), next_time,
                             search_state=search_state)
    assert float(reward) == pytest.approx(0.3)
    reward = reward_function(_dwell_config(sensor, next_time, np.pi/2), set(), next_time,
                             search_state=search_state)
    assert float(reward) == pytest.approx(0.2)
    # Search state not modified
    assert np.array_equal(search_state.log_weight, original_log_weight)


def test_existence_likelihood_reward_returns_search_state(search_scenario):
    timestamp, search_state, predictor, sensor = search_scenario
    reward_function = ExistenceLikelihoodRewardFunction(
        predictor, detection_probability=0.9, return_tracks=True)
    tracks = {Track()}

    time1 = timestamp + timedelta(seconds=1)
    config = _dwell_config(sensor, time1, 0)
    reward, out_tracks, kwargs = reward_function(config, tracks, time1,
                                                 search_state=search_state)
    assert float(reward) == pytest.approx(0.3)
    assert out_tracks is tracks
    updated_state = kwargs['search_state']
    assert updated_state.timestamp == time1
    expected = np.array([0.3*0.1, 0.2, 0.05, 0.05]) / (1 - 0.3*0.9)
    assert np.allclose(updated_state.weight.astype(float), expected)

    # Having searched bearing 0, bearing pi/2 should now be more rewarding
    sensor_after = copy.deepcopy(sensor)
    sensor_after.add_actions(config[sensor])
    sensor_after.act(time1)
    time2 = time1 + timedelta(seconds=1)
    reward_same, *_ = reward_function(_dwell_config(sensor_after, time2, 0), tracks, time2,
                                      **kwargs)
    reward_other, *_ = reward_function(_dwell_config(sensor_after, time2, np.pi/2), tracks,
                                       time2, **kwargs)
    assert float(reward_same) == pytest.approx(expected[0])
    assert float(reward_other) == pytest.approx(expected[1])
    assert reward_other > reward_same
