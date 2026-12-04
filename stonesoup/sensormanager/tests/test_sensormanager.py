import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import copy

import pytest

from ...types.array import StateVector, StateVectors
from ...types.state import GaussianState, ParticleState, State
from ...types.angle import Angle
from ...types.track import Track
from ...types.orderedset import OrderedSet
from ...sensor.radar import RadarRotatingBearingRange
from ...sensor.action.dwell_action import ChangeDwellAction
from ...sensormanager import RandomSensorManager, BruteForceSensorManager, GreedySensorManager
from stonesoup.sensormanager.tree_search import (MonteCarloTreeSearchSensorManager,
                                                 MCTSRolloutSensorManager, MCTSBestChildPolicyEnum)
from ...sensormanager.reward import UncertaintyRewardFunction, ExpectedKLDivergence, \
    MultiUpdateExpectedKLDivergence
from ...sensormanager.action import Actionable
from ...sensormanager.optimise import OptimizeBruteSensorManager, \
    OptimizeBasinHoppingSensorManager
from ...predictor.kalman import KalmanPredictor
from ...predictor.particle import ParticlePredictor
from ...updater.kalman import ExtendedKalmanUpdater
from ...updater.particle import ParticleUpdater
from ...models.transition.linear import CombinedLinearGaussianTransitionModel, \
                                    ConstantVelocity
from ...hypothesiser.distance import DistanceHypothesiser
from ...measures import Mahalanobis
from ...dataassociator.neighbour import GNNWith2DAssignment
from ...platform import Platform
from ...movable.grid import NStepDirectionalGridMovable


def test_random_choose_actions():
    time_start = datetime.now()

    dwell_centres = []
    for i in range(3):
        sensors = {RadarRotatingBearingRange(
            position_mapping=(0, 2),
            noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                                  [0, 0.75 ** 2]]),
            ndim_state=4,
            rpm=60,
            fov_angle=np.radians(30),
            dwell_centre=StateVector([0.0]),
            max_range=100,
        )}

        for sensor in sensors:
            sensor.timestamp = time_start
        sensor_manager = RandomSensorManager(sensors)

        chosen_action_configs = sensor_manager.choose_actions({},
                                                              time_start + timedelta(seconds=1))

        assert isinstance(chosen_action_configs, list)

        for chosen_config in chosen_action_configs:
            for sensor, actions in chosen_config.items():
                sensor.add_actions(actions)
                sensor.act(time_start + timedelta(seconds=1))
                dwell_centres.append(sensor.dwell_centre)

                assert isinstance(sensor, RadarRotatingBearingRange)
                assert isinstance(actions[0], ChangeDwellAction)


@pytest.mark.slow
@pytest.mark.parametrize(
    "predictor_obj, updater_obj, reward_function_obj, track1_state1, track1_state2, "
    "track2_state1, track2_state2, error_flag, associator_obj, hypothesiser_obj",
    [
        (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            UncertaintyRewardFunction,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4)),  # track2_state2
                          ),
            False,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            ExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            False,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            None,  # predictor_obj
            ParticleUpdater,  # updater_obj
            ExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            False,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            MultiUpdateExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            False,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            False,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            MultiUpdateExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            True,  # error_flag
            None,  # associator_obj
            None,  # hypothesiser_obj
        ), (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            ExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            False,  # error_flag
            GNNWith2DAssignment,  # associator_obj
            DistanceHypothesiser,  # hypothesiser_obj
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            False,  # error_flag
            GNNWith2DAssignment,  # associator_obj
            DistanceHypothesiser,  # hypothesiser_obj
        )
    ],
    ids=['UncertaintySMTest', 'KLDivergenceSMTest', 'KLDivergenceNoPred',
         'MultiUpdateKLDivergenceSMTest', 'KLDivergenceGaussianTest',
         'MultiUpdateKLDivergenceRaisesTest', 'KLDivergenceAssociationTest',
         'KLDivergenceGaussianAssociationTest']
)
def test_sensor_managers(predictor_obj, updater_obj, reward_function_obj, track1_state1,
                         track1_state2, track2_state1, track2_state2, error_flag, associator_obj,
                         hypothesiser_obj):
    time_start = datetime.now()

    track1_state1.timestamp = time_start
    track2_state1.timestamp = time_start
    track1_state2.timestamp = time_start + timedelta(seconds=1)
    track2_state2.timestamp = time_start + timedelta(seconds=1)

    tracks = [Track(states=[
        track1_state1,
        track1_state2]),
        Track(states=[
            track2_state1,
            track2_state2
        ])]

    transition_model = CombinedLinearGaussianTransitionModel([ConstantVelocity(0.005),
                                                              ConstantVelocity(0.005)])
    if predictor_obj is None:
        predictor = ParticlePredictor(transition_model)
    else:
        predictor = predictor_obj(transition_model)
    updater = updater_obj(measurement_model=None)

    if error_flag:
        # Check that raises function as expected
        with pytest.raises(NotImplementedError) as e:
            reward_function = reward_function_obj(predictor, updater, method_sum=False)
        assert 'Only ParticlePredictor types are currently compatible with this reward function'\
               in str(e.value)
        with pytest.raises(NotImplementedError) as e:
            reward_function = reward_function_obj(None, updater, method_sum=False)
        assert 'Only ParticleUpdater types are currently compatible with this reward function'\
               in str(e.value)
        if reward_function_obj == MultiUpdateExpectedKLDivergence:
            with pytest.raises(ValueError) as e:
                reward_function = reward_function_obj(method_sum=False, updates_per_track=1)
            assert f'updates_per_track = {1}. This reward function only accepts >= 2' in \
                   str(e.value)
        return

    if associator_obj is not None:
        hypothesiser = hypothesiser_obj(predictor, updater, measure=Mahalanobis(),
                                        missed_distance=5)
        data_associator = associator_obj(hypothesiser)
        reward_function = reward_function_obj(predictor,
                                              updater,
                                              method_sum=False,
                                              data_associator=data_associator)
    else:
        if predictor_obj is None:
            reward_function = reward_function_obj(None, updater, method_sum=False)
        else:
            reward_function = reward_function_obj(predictor, updater, method_sum=False)

    if isinstance(reward_function, MultiUpdateExpectedKLDivergence):
        reward_function = reward_function_obj(predictor, updater, method_sum=False,
                                              updates_per_track=3)

    timesteps = []
    for t in range(3):
        timesteps.append(time_start + timedelta(seconds=t + 2))

    sensor_rpm = 5

    sensorsA = {RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                              [0, 0.75 ** 2]]),
        position=np.array([[0], [0]]),
        ndim_state=4,
        rpm=sensor_rpm,
        fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]),
        max_range=np.inf,
    )}

    sensorsB = {RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                              [0, 0.75 ** 2]]),
        position=np.array([[0], [0]]),
        ndim_state=4,
        rpm=sensor_rpm,
        fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]),
        max_range=np.inf,
    )}

    sensorsC = {RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                              [0, 0.75 ** 2]]),
        position=np.array([[0], [0]]),
        ndim_state=4,
        rpm=sensor_rpm,
        fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]),
        max_range=np.inf,
    )}

    sensorsD = {RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                              [0, 0.75 ** 2]]),
        position=np.array([[0], [0]]),
        ndim_state=4,
        rpm=sensor_rpm,
        fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]),
        max_range=np.inf,
    )}

    for sensor_set in [sensorsA, sensorsB, sensorsC, sensorsD]:
        for sensor in sensor_set:
            sensor.timestamp = time_start

    sensor_managerA = BruteForceSensorManager(
        sensors=sensorsA,
        reward_function=reward_function
    )
    sensor_managerB = OptimizeBruteSensorManager(
        sensors=sensorsB,
        reward_function=reward_function
    )
    sensor_managerC = OptimizeBasinHoppingSensorManager(
        sensors=sensorsC,
        reward_function=reward_function
    )
    sensor_managerD = OptimizeBruteSensorManager(
        sensors=sensorsD,
        reward_function=reward_function,
        generate_full_output=True,
        finish=True
    )

    sensor_managers = [sensor_managerA,
                       sensor_managerB,
                       sensor_managerC,
                       sensor_managerD]

    all_dwell_centres = []
    for sensor_manager in sensor_managers:
        dwell_centres_over_time = []
        for time in timesteps:
            chosen_action_configs = sensor_manager.choose_actions(tracks, time)

            for chosen_config in chosen_action_configs:
                for sensor, actions in chosen_config.items():
                    sensor.add_actions(actions)
                    sensor.act(time)
                    dwell_centres_over_time.append(sensor.dwell_centre)

                    assert isinstance(sensor, RadarRotatingBearingRange)
                    assert isinstance(actions[0], ChangeDwellAction)

        all_dwell_centres.append(dwell_centres_over_time)

    for sm in range(3):
        # check that the sensors are not exceeding the maximum speed
        difference_between_t1t2 = \
            np.abs(np.min([all_dwell_centres[sm][0] - all_dwell_centres[sm][1],
                           all_dwell_centres[sm][1] - all_dwell_centres[sm][0]]))
        difference_between_t2t3 = \
            np.abs(np.min([all_dwell_centres[sm][1] - all_dwell_centres[sm][2],
                           all_dwell_centres[sm][2] - all_dwell_centres[sm][1]]))
        assert np.round(difference_between_t1t2, decimals=4) <= \
               np.round(np.radians(sensor_rpm*36/6), decimals=4)
        assert np.round(difference_between_t2t3, decimals=4) <= \
               np.round(np.radians(sensor_rpm*36/6), decimals=4)

    assert isinstance(sensor_managerD.get_full_output(), tuple)


def test_greedy_manager(params):
    predictor = params['predictor']
    updater = params['updater']
    sensor_set = params['sensor_set']
    timesteps = params['timesteps']
    tracks = params['tracks']
    truths = params['truths']

    reward_function = UncertaintyRewardFunction(predictor, updater)
    greedysensormanager = GreedySensorManager(sensor_set, reward_function=reward_function)

    hypothesiser = DistanceHypothesiser(predictor, updater, measure=Mahalanobis(),
                                        missed_distance=5)
    data_associator = GNNWith2DAssignment(hypothesiser)

    sensor_history = defaultdict(dict)
    dwell_centres = dict()

    for timestep in timesteps[1:]:
        chosen_actions = greedysensormanager.choose_actions(tracks, timestep)
        measurements = set()
        for chosen_action in chosen_actions:
            for sensor, actions in chosen_action.items():
                sensor.add_actions(actions)
        for sensor in sensor_set:
            sensor.act(timestep)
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
        for sensor, actions in chosen_action.items():
            assert isinstance(sensor, RadarRotatingBearingRange)
            assert isinstance(actions[0], ChangeDwellAction)

    # Check sensor following track as expected
    assert dwell_centres[timesteps[5]] - np.radians(135) < 1e-3
    assert dwell_centres[timesteps[15]] - np.radians(45) < 1e-3
    assert dwell_centres[timesteps[25]] - np.radians(-45) < 1e-3
    assert dwell_centres[timesteps[35]] - np.radians(-135) < 1e-3


def test_sensor_manager_with_platform(params):
    start_time = params['start_time']
    predictor = params['predictor']
    updater = params['updater']

    platform = Platform(movement_controller=NStepDirectionalGridMovable(
        states=[State(StateVector([[-20], [0]]), start_time)],
        position_mapping=(0, 1),
        resolution=2,
        n_steps=2,
    ))

    sensor = RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0], [0, 1 ** 2]]),
        ndim_state=4,
        rpm=60,
        fov_angle=np.radians(60),
        dwell_centre=StateVector([0.0]),
        max_range=50,
        resolution=Angle(np.radians(60))
    )

    sensor_set = set()
    platform_set = set()

    platform.add_sensor(sensor)
    platform_set.add(platform)

    reward_function = UncertaintyRewardFunction(predictor, updater)
    greedysensormanager = GreedySensorManager(
        sensors=sensor_set,
        platforms=platform_set,
        reward_function=reward_function,
        take_sensors_from_platforms=True
    )

    assert greedysensormanager.sensors != set()
    for i in greedysensormanager.sensors:
        assert isinstance(i, RadarRotatingBearingRange)
    for i in greedysensormanager.platforms:
        assert isinstance(i, Platform)

    assert len(greedysensormanager.actionables) == 2
    for i in greedysensormanager.actionables:
        assert isinstance(i, Actionable) or isinstance(i.movement_controller, Actionable)

    sensor_set = set()
    platform_set = set()
    platform.add_sensor(sensor)
    platform_set.add(platform)

    greedysensormanager = GreedySensorManager(
        platforms=platform_set,
        reward_function=reward_function,
        take_sensors_from_platforms=False
    )
    assert greedysensormanager.sensors == set()
    assert len(greedysensormanager.actionables) == 1


@pytest.mark.slow
@pytest.mark.parametrize(
    "predictor_obj, updater_obj, hypothesiser_obj, associator_obj, reward_function_obj, "
    "track1_state1, track1_state2, track2_state1, track2_state2, best_child_policy, "
    "rollout_depth, search_depth",
    [
        (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            None,  # hypothesiser
            None,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            'max_cumulative_reward',  # best_child_policy
            3,  # rollout_depth
            None,  # search_depth
        ), (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            DistanceHypothesiser,  # hypothesiser
            GNNWith2DAssignment,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            'max_visits',  # best_child_policy
            None,  # rollout_depth
            3,  # search_depth
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            DistanceHypothesiser,  # hypothesiser
            GNNWith2DAssignment,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            'max_cumulative_reward',  # best_child_policy
            3,  # rollout_depth
            3,  # search_depth
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            DistanceHypothesiser,  # hypothesiser
            GNNWith2DAssignment,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            'max_average_reward',  # best_child_policy
            3,  # rollout_depth
            None,  # search_depth
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            DistanceHypothesiser,  # hypothesiser
            GNNWith2DAssignment,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            'max_cumulative_reward',  # best_child_policy
            3,  # rollout_depth
            None,  # search_depth
        ), (
            KalmanPredictor,  # predictor_obj
            ExtendedKalmanUpdater,  # updater_obj
            DistanceHypothesiser,  # hypothesiser
            GNNWith2DAssignment,  # associator
            ExpectedKLDivergence,  # reward_function_obj
            GaussianState([[1], [1], [1], [1]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track1_state2
            GaussianState([[-1], [1], [-1], [1]],
                          np.diag([3, 0.5, 3, 0.5]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state1
            GaussianState([[2], [1.5], [2], [1.5]],
                          np.diag([1.5, 0.25, 1.5, 0.25]
                                  + np.random.normal(0, 5e-4, 4))),  # track2_state2
            MCTSBestChildPolicyEnum.MAXCREWARD,  # best_child_policy
            3,  # rollout_depth
            None,  # search_depth
        ), (
            ParticlePredictor,  # predictor_obj
            ParticleUpdater,  # updater_obj
            None,  # hypothesiser
            None,  # associator
            UncertaintyRewardFunction,  # reward_function_obj
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([1, 1, 1, 1]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track1_state2
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([-1, 1, -1, 1]),
                cov=np.diag([3, 0.5, 3, 0.5]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state1
            ParticleState(state_vector=StateVectors(np.random.multivariate_normal(
                mean=np.array([2, 1.5, 2, 1.5]),
                cov=np.diag([1.5, 0.25, 1.5, 0.25]),
                size=100).T),
                          weight=np.array([1/100]*100)),  # track2_state2
            'max_cumulative_reward',  # best_child_policy
            3,  # rollout_depth
            None,  # search_depth
        )
    ],
    ids=['KLDivergenceMCTSNoAssociation', 'KLDivergenceMCTSAssociation',
         'KLDivergenceMCTSGaussianTest', 'KLDMCTSGaussianPolicy1', 'KLDMCTSGaussianPolicy2',
         'KLDMCTSGaussianEnum', 'UncertaintyMCTSTest']
)
def test_mcts_sensor_managers(predictor_obj, updater_obj, hypothesiser_obj, associator_obj,
                              reward_function_obj, track1_state1, track1_state2, track2_state1,
                              track2_state2, best_child_policy, rollout_depth, search_depth):
    time_start = datetime.now()

    track1_state1.timestamp = time_start
    track2_state1.timestamp = time_start
    track1_state2.timestamp = time_start + timedelta(seconds=1)
    track2_state2.timestamp = time_start + timedelta(seconds=1)

    tracks = [Track(states=[
        track1_state1,
        track1_state2]),
        Track(states=[
            track2_state1,
            track2_state2
        ])]

    transition_model = CombinedLinearGaussianTransitionModel([ConstantVelocity(0.005),
                                                              ConstantVelocity(0.005)])
    predictor = predictor_obj(transition_model)
    updater = updater_obj(measurement_model=None)

    if hypothesiser_obj:

        hypothesiser = hypothesiser_obj(predictor, updater, measure=Mahalanobis(),
                                        missed_distance=5)
        data_associator = associator_obj(hypothesiser)

        reward_function = reward_function_obj(predictor,
                                              updater,
                                              method_sum=True,
                                              return_tracks=True,
                                              data_associator=data_associator)
    else:
        reward_function = reward_function_obj(predictor,
                                              updater,
                                              return_tracks=True,
                                              method_sum=True)

    timesteps = []
    for t in range(3):
        timesteps.append(time_start + timedelta(seconds=t + 2))

    sensor_rpm = 5

    sensor = RadarRotatingBearingRange(
        position_mapping=(0, 2),
        noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                              [0, 0.75 ** 2]]),
        position=np.array([[0], [0]]),
        ndim_state=4,
        rpm=sensor_rpm,
        fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]),
        max_range=np.inf,
        resolution=np.radians(10))
    sensor.timestamp = time_start
    sensor_setA = {sensor}
    sensor_setB = copy.deepcopy(sensor_setA)

    if rollout_depth and search_depth:
        sensor_managerA = MonteCarloTreeSearchSensorManager(
            sensors=sensor_setA,
            reward_function=reward_function,
            exploration_factor=0,
            best_child_policy=best_child_policy,
            search_depth=search_depth
        )
        with pytest.warns(UserWarning, match='`search_depth` and `rollout_depth` have been '
                          'defined. `search_depth` overrides rollout depth and forces rollout '
                          'to end at `search_depth`!'):
            sensor_managerB = MCTSRolloutSensorManager(
                sensors=sensor_setB,
                reward_function=reward_function,
                exploration_factor=0,
                rollout_depth=rollout_depth,
                discount_factor=0.9,
                best_child_policy=best_child_policy,
                search_depth=search_depth
            )
    elif rollout_depth:
        sensor_managerA = MonteCarloTreeSearchSensorManager(
            sensors=sensor_setA,
            reward_function=reward_function,
            exploration_factor=0,
            best_child_policy=best_child_policy
        )
        sensor_managerB = MCTSRolloutSensorManager(
            sensors=sensor_setB,
            reward_function=reward_function,
            exploration_factor=0,
            rollout_depth=rollout_depth,
            discount_factor=0.9,
            best_child_policy=best_child_policy
        )
    elif search_depth:
        sensor_managerA = MonteCarloTreeSearchSensorManager(
            sensors=sensor_setA,
            reward_function=reward_function,
            exploration_factor=0,
            best_child_policy=best_child_policy,
            search_depth=search_depth
        )
        sensor_managerB = MCTSRolloutSensorManager(
            sensors=sensor_setB,
            reward_function=reward_function,
            exploration_factor=0,
            discount_factor=0.9,
            best_child_policy=best_child_policy,
            search_depth=search_depth
        )

    sensor_managers = [sensor_managerA, sensor_managerB]

    all_dwell_centres = []
    for sensor_manager in sensor_managers:
        dwell_centres_over_time = []
        for time in timesteps:

            chosen_action_configs = sensor_manager.choose_actions(tracks, time)

            for chosen_config in chosen_action_configs:
                for sensor, actions in chosen_config.items():
                    sensor.add_actions(actions)
                    sensor.act(time)
                    dwell_centres_over_time.append(sensor.dwell_centre)

                    assert isinstance(sensor, RadarRotatingBearingRange)
                    assert isinstance(actions[0], ChangeDwellAction)

        all_dwell_centres.append(dwell_centres_over_time)

    for sm in range(2):
        # check that the sensors are not exceeding the maximum speed
        difference_between_t1t2 = \
            np.abs(np.min([all_dwell_centres[sm][0] - all_dwell_centres[sm][1],
                           all_dwell_centres[sm][1] - all_dwell_centres[sm][0]]))
        difference_between_t2t3 = \
            np.abs(np.min([all_dwell_centres[sm][1] - all_dwell_centres[sm][2],
                           all_dwell_centres[sm][2] - all_dwell_centres[sm][1]]))
        assert np.round(difference_between_t1t2, decimals=4) <= \
               np.round(np.radians(sensor_rpm*36/6), decimals=4)
        assert np.round(difference_between_t2t3, decimals=4) <= \
               np.round(np.radians(sensor_rpm*36/6), decimals=4)


def _seeding_sensor(time_start):
    sensor = RadarRotatingBearingRange(
        position_mapping=(0, 2), noise_covar=np.diag([np.radians(0.5) ** 2, 0.75 ** 2]),
        position=np.array([[0], [0]]), ndim_state=4, rpm=60, fov_angle=np.radians(30),
        dwell_centre=StateVector([0.0]), max_range=100, resolution=np.radians(10))
    sensor.timestamp = time_start
    return sensor


def _seeding_dwell_targets(sensor_manager, time_start, random_state):
    from ...random import make_random_state
    random_state = random_state if random_state is None else make_random_state(random_state)
    targets = []
    for step in range(1, 4):
        timestamp = time_start + timedelta(seconds=step)
        configs = sensor_manager.choose_actions(set(), timestamp, random_state=random_state)
        for config in configs:
            for sensor, actions in config.items():
                sensor.add_actions(actions)
                sensor.act(timestamp)
                targets.append(float(actions[0].target_value))
    return targets


def test_random_sensor_manager_seeding():
    from ...tests.seeding import check_seeding
    time_start = datetime(2026, 1, 1)
    check_seeding(
        lambda seed: RandomSensorManager({_seeding_sensor(time_start)}, seed=seed),
        lambda sensor_manager, random_state: _seeding_dwell_targets(
            sensor_manager, time_start, random_state))


@pytest.mark.parametrize('sensor_manager_class, kwargs', [
    (MonteCarloTreeSearchSensorManager, {}),
    (MCTSRolloutSensorManager, {'rollout_depth': 2}),
])
def test_mcts_sensor_manager_seeding(sensor_manager_class, kwargs):
    from ...tests.seeding import check_seeding
    time_start = datetime(2026, 1, 1)

    def reward_function(config, tracks, timestamp):
        return 0., tracks  # Constant reward, so choice depends on random exploration

    check_seeding(
        lambda seed: sensor_manager_class(
            {_seeding_sensor(time_start)}, reward_function=reward_function, niterations=10,
            seed=seed, **kwargs),
        lambda sensor_manager, random_state: _seeding_dwell_targets(
            sensor_manager, time_start, random_state))


def test_basin_hopping_sensor_manager_seeding():
    from ...tests.seeding import check_seeding
    time_start = datetime(2026, 1, 1)

    def reward_function(config, tracks, timestamp):
        # Several local optima, so result depends on random hops
        value = sum(float(action.target_value)
                    for actions in config.values() for action in actions)
        return np.sin(5 * value) + 0.1 * value

    check_seeding(
        lambda seed: OptimizeBasinHoppingSensorManager(
            {_seeding_sensor(time_start)}, reward_function=reward_function, n_iter=5, seed=seed),
        lambda sensor_manager, random_state: _seeding_dwell_targets(
            sensor_manager, time_start, random_state))


def test_kld_data_associator_set_order():
    # Reward function passes detections to its data associator in the same order each run
    from unittest import mock
    from ...tests.seeding import check_set_order_independence
    timestamp = datetime(2026, 1, 1)
    transition_model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(0.005), ConstantVelocity(0.005)])

    def run():
        sensor = RadarRotatingBearingRange(
            position_mapping=(0, 2), noise_covar=np.diag([np.radians(0.5) ** 2, 0.75 ** 2]),
            position=np.array([[0], [0]]), ndim_state=4, rpm=60, fov_angle=np.radians(360),
            dwell_centre=StateVector([0.0]), max_range=100, resolution=np.radians(10))
        sensor.timestamp = timestamp
        tracks = OrderedSet(
            Track([GaussianState([[x], [0], [y], [0]], np.diag([1, 0.1, 1, 0.1]),
                                 timestamp=timestamp)])
            for x, y in [(10, 0), (0, 20), (-30, 0), (0, -40)])
        predictor = KalmanPredictor(transition_model)
        updater = ExtendedKalmanUpdater(measurement_model=None)
        data_associator = GNNWith2DAssignment(DistanceHypothesiser(
            predictor, updater, measure=Mahalanobis(), missed_distance=5))
        reward_function = ExpectedKLDivergence(predictor, updater,
                                               data_associator=data_associator)
        with mock.patch.object(data_associator, 'associate',
                               wraps=data_associator.associate) as associate:
            reward_function({sensor: []}, tracks, timestamp + timedelta(seconds=1))
        return [detection.state_vector.ravel().tolist()
                for detection in associate.call_args.args[1]]

    check_set_order_independence(run)
