import copy
from collections import defaultdict
import pytest
import numpy as np

try:
    from ..optuna import OptunaSensorManager
except ImportError:
    # Catch optional dependencies import error
    pytest.skip(
        "Skipping due to missing optional dependencies. Usage of Optuna Sensor Manager requires "
        "that the optional package `optuna`is installed.",
        allow_module_level=True
    )

from ..reward import UncertaintyRewardFunction
from ...hypothesiser.distance import DistanceHypothesiser
from ...measures import Mahalanobis
from ...dataassociator.neighbour import GNNWith2DAssignment
from ...sensor.radar.radar import RadarRotatingBearingRange
from ...sensor.action.dwell_action import ChangeDwellAction
from ...movable.action.move_position_action import MovePositionAction
from ...platform.base import FixedPlatform
from ...sensor.sensor import Sensor
from ...types.orderedset import OrderedSet


def test_optuna_manager(params):
    predictor = params['predictor']
    updater = params['updater']
    sensor_set = params['sensor_set']
    platform_set = params['platform_set']
    timesteps = params['timesteps']
    tracks = params['tracks']
    truths = params['truths']

    reward_function = UncertaintyRewardFunction(predictor, updater)
    optunasensormanager = OptunaSensorManager(sensor_set, platform_set,
                                              reward_function=reward_function,
                                              timeout=0.1)

    hypothesiser = DistanceHypothesiser(predictor, updater, measure=Mahalanobis(),
                                        missed_distance=5)
    data_associator = GNNWith2DAssignment(hypothesiser)

    sensor_history = defaultdict(dict)
    dwell_centres = dict()

    for timestep in timesteps[1:]:
        chosen_actions = optunasensormanager.choose_actions(tracks, timestep)
        measurements = set()
        for chosen_action in chosen_actions:
            for actionable, actions in chosen_action.items():
                actionable.add_actions(actions)
                actionable.act(timestep)
        for sensor in sensor_set:
            sensor_history[timestep][sensor] = copy.copy(sensor)
            dwell_centres[timestep] = sensor.dwell_centre[0][0]
            measurements |= sensor.measure(OrderedSet(truth[timestep] for truth in truths),
                                           noise=False)
        hypotheses = data_associator.associate(tracks,
                                               measurements,
                                               timestep)
        for track in tracks:
            hypothesis = hypotheses[track]
            if hypothesis.measurement:
                post = updater.update(hypothesis)
                track.append(post)
            else:
                track.append(hypothesis.prediction)

    # Double check choose_actions method types are as expected
    assert isinstance(chosen_actions, list)

    for chosen_actions in chosen_actions:
        for actionable, actions in chosen_action.items():
            if isinstance(actionable, Sensor):
                assert isinstance(actionable, RadarRotatingBearingRange)
                assert isinstance(actions[0], ChangeDwellAction)
            else:
                assert isinstance(actionable, FixedPlatform)
                assert isinstance(actions[0], MovePositionAction)

    # Check sensor following track as expected
    assert dwell_centres[timesteps[5]] - np.radians(135) < 1e-3
    assert dwell_centres[timesteps[15]] - np.radians(45) < 1e-3
    assert dwell_centres[timesteps[25]] - np.radians(-45) < 1e-3
    assert dwell_centres[timesteps[35]] - np.radians(-135) < 1e-3


def test_optuna_manager_seeding():
    from datetime import datetime, timedelta
    from ...tests.seeding import check_seeding
    from ...types.array import StateVector
    time_start = datetime(2026, 1, 1)

    def factory(seed):
        sensor = RadarRotatingBearingRange(
            position_mapping=(0, 2), noise_covar=np.diag([np.radians(0.5) ** 2, 0.75 ** 2]),
            position=np.array([[0], [0]]), ndim_state=4, rpm=60, fov_angle=np.radians(30),
            dwell_centre=StateVector([0.0]), max_range=100, resolution=np.radians(10))
        sensor.timestamp = time_start
        # Constant reward, so chosen action depends on sampled trials
        return OptunaSensorManager({sensor}, reward_function=lambda *args, **kwargs: 0.,
                                   n_trials=5, timeout=None, seed=seed)

    def call(sensor_manager, random_state):
        from ...random import make_random_state
        random_state = random_state if random_state is None else make_random_state(random_state)
        targets = []
        for step in range(1, 4):
            timestamp = time_start + timedelta(seconds=step)
            for config in sensor_manager.choose_actions(set(), timestamp,
                                                        random_state=random_state):
                for sensor, actions in config.items():
                    sensor.add_actions(actions)
                    sensor.act(timestamp)
                    targets.append(float(actions[0].target_value))
        return targets

    check_seeding(factory, call)


def test_optuna_manager_reward_inherits_random_state():
    from datetime import datetime
    from .test_sensormanager import _RandomReward, _seeding_dwell_targets, _seeding_sensor
    from ...tests.seeding import check_seeding
    time_start = datetime(2026, 1, 1)

    # Reward function unseeded, so must use the sensor manager's random state
    check_seeding(
        lambda seed: OptunaSensorManager(
            {_seeding_sensor(time_start)}, reward_function=_RandomReward(), n_trials=5,
            timeout=None, seed=seed),
        lambda sensor_manager, random_state: _seeding_dwell_targets(
            sensor_manager, time_start, random_state))


def test_optuna_manager_requires_limit():
    with pytest.raises(ValueError, match="timeout"):
        OptunaSensorManager(set(), timeout=None, n_trials=None)
