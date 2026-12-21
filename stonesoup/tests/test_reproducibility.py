"""End-to-end checks that seeded pipelines are reproducible, regardless of set iteration order."""
import datetime

import numpy as np
import pytest

from .seeding import check_set_order_independence, salted_hash
from ..base import Base
from ..models.measurement.linear import LinearGaussian
from ..models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from ..simulator.simple import MultiTargetGroundTruthSimulator, SimpleDetectionSimulator
from ..types.state import GaussianState, State

START = datetime.datetime(2026, 1, 1)


def _transition_model():
    return CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(0.05), ConstantVelocity(0.05)], seed=1)


def _groundtruth(number_steps=20, initial_number_targets=5):
    return MultiTargetGroundTruthSimulator(
        _transition_model(), GaussianState([[0], [0], [0], [0]], np.diag([400, 1, 400, 1]),
                                           timestamp=START),
        number_steps=number_steps, birth_rate=0.3, death_probability=0.02,
        initial_number_targets=initial_number_targets, seed=2)


def _detections(measurement_model):
    return SimpleDetectionSimulator(
        _groundtruth(), measurement_model, meas_range=np.array([[-100, 100], [-100, 100]]),
        detection_probability=0.9, clutter_rate=2, seed=3)


def _vectors(states):
    return sorted(np.round(np.ravel(state.state_vector).astype(float), 6).tolist()
                  for state in states)


def test_salted_hash():
    objects = [State([[i]]) for i in range(100)]
    with salted_hash(1):
        order1 = list(set(objects))
    with salted_hash(2):
        order2 = list(set(objects))
    assert order1 != order2
    assert '__hash__' not in Base.__dict__


def test_kalman_tracker():
    from ..dataassociator.neighbour import GNNWith2DAssignment
    from ..deleter.error import CovarianceBasedDeleter
    from ..hypothesiser.distance import DistanceHypothesiser
    from ..initiator.simple import MultiMeasurementInitiator
    from ..measures import Mahalanobis
    from ..predictor.kalman import KalmanPredictor
    from ..tracker.simple import MultiTargetTracker
    from ..updater.kalman import KalmanUpdater

    def run():
        transition_model = _transition_model()
        measurement_model = LinearGaussian(4, (0, 2), np.eye(2), seed=4)
        predictor = KalmanPredictor(transition_model)
        updater = KalmanUpdater(measurement_model)
        associator = GNNWith2DAssignment(DistanceHypothesiser(
            predictor, updater, Mahalanobis(), missed_distance=3))
        deleter = CovarianceBasedDeleter(covar_trace_thresh=50)
        initiator = MultiMeasurementInitiator(
            prior_state=GaussianState([[0], [0], [0], [0]], np.diag([100, 4, 100, 4])),
            measurement_model=measurement_model, deleter=deleter, data_associator=associator,
            updater=updater, min_points=2)
        tracker = MultiTargetTracker(
            initiator, deleter, _detections(measurement_model), associator, updater)
        return [_vectors(tracks) for _, tracks in tracker]

    check_set_order_independence(run)


def _particle_tracker(detector, measurement_model):
    from ..dataassociator.neighbour import GNNWith2DAssignment
    from ..deleter.time import UpdateTimeStepsDeleter
    from ..hypothesiser.distance import DistanceHypothesiser
    from ..initiator.simple import (
        SinglePointMeasurementInitiator, GaussianParticleInitiator)
    from ..measures import Euclidean
    from ..predictor.particle import ParticlePredictor
    from ..resampler.particle import SystematicResampler
    from ..tracker.simple import MultiTargetTracker
    from ..updater.particle import ParticleUpdater

    predictor = ParticlePredictor(_transition_model())
    updater = ParticleUpdater(measurement_model, resampler=SystematicResampler(seed=5))
    associator = GNNWith2DAssignment(DistanceHypothesiser(
        predictor, updater, Euclidean(), missed_distance=10))
    initiator = GaussianParticleInitiator(
        SinglePointMeasurementInitiator(
            GaussianState([[0], [0], [0], [0]], np.diag([100, 4, 100, 4])), measurement_model),
        number_particles=100, seed=6)
    return MultiTargetTracker(
        initiator, UpdateTimeStepsDeleter(3), detector, associator, updater)


def test_particle_tracker():
    def run():
        measurement_model = LinearGaussian(4, (0, 2), np.eye(2), seed=4)
        tracker = _particle_tracker(_detections(measurement_model), measurement_model)
        return [_vectors(tracks) for _, tracks in tracker]

    check_set_order_independence(run)


def _seed_measurement_models(detector, seed=30):
    """Seed detections' measurement models (as sensor generated models aren't), so that noise
    added in particle measurement prediction is seeded."""
    random_state = np.random.RandomState(seed)
    for time, detections in detector:
        for detection in detections:
            detection.measurement_model.seed = random_state
        yield time, detections


@pytest.mark.parametrize('with_tracker', [False, True], ids=['detections', 'tracker'])
@pytest.mark.parametrize('n_platforms', [1, 2])
def test_platform_sensors(n_platforms, with_tracker):
    from ..models.clutter import ClutterModel
    from ..platform import FixedPlatform
    from ..sensor.radar.radar import RadarBearingRange
    from ..simulator.platform import PlatformDetectionSimulator
    from ..types.array import StateVector

    def run():
        platforms = []
        for i in range(n_platforms):
            radar = RadarBearingRange(
                ndim_state=4, position_mapping=(0, 2), noise_covar=np.diag([0.001, 1]),
                clutter_model=ClutterModel(ndim_state=4, mapping=(0, 2), clutter_rate=2,
                                           dist_params=((-100, 100), (-100, 100)), seed=10 + i),
                seed=20 + i)
            platforms.append(FixedPlatform(
                states=[State(StateVector([10. * i, 0, 0, 0]), timestamp=START)],
                position_mapping=(0, 2), sensors=[radar]))
        simulator = PlatformDetectionSimulator(_groundtruth(), platforms=platforms)
        if not with_tracker:
            return [_vectors(detections) for _, detections in simulator]
        tracker = _particle_tracker(
            _seed_measurement_models(simulator), platforms[0].sensors[0].measurement_model)
        return [_vectors(tracks) for _, tracks in tracker]

    check_set_order_independence(run)


def test_detection_reader(tmp_path):
    import csv
    from ..reader.generic import CSVDetectionReader

    measurement_model = LinearGaussian(4, (0, 2), np.eye(2), seed=4)
    path = tmp_path / 'detections.csv'
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['x', 'y', 'time'])
        for time, detections in _detections(measurement_model):
            for vector in _vectors(detections):
                writer.writerow([*vector, time.isoformat()])

    def with_model(detector):
        for time, detections in detector:
            for detection in detections:
                detection.measurement_model = measurement_model
            yield time, detections

    def run():
        measurement_model.seed = 4  # Reset noise random state
        reader = CSVDetectionReader(path, state_vector_fields=['x', 'y'], time_field='time')
        tracker = _particle_tracker(with_model(reader), measurement_model)
        return [_vectors(tracks) for _, tracks in tracker]

    check_set_order_independence(run)


def test_sensor_manager():
    from ..sensor.radar import RadarRotatingBearingRange
    from ..sensormanager import RandomSensorManager
    from ..types.array import StateVector
    from ..types.orderedset import OrderedSet

    def run():
        sensors = []
        for i in range(3):
            sensor = RadarRotatingBearingRange(
                position_mapping=(0, 2), noise_covar=np.eye(2),
                position=np.array([[10. * i], [0]]),
                ndim_state=4, rpm=60, fov_angle=np.radians(30), dwell_centre=StateVector([0.0]),
                max_range=100, resolution=np.radians(10))
            sensor.timestamp = START
            sensors.append(sensor)
        sensor_manager = RandomSensorManager(OrderedSet(sensors), seed=1)
        dwell_centres = []
        for step in range(1, 4):
            timestamp = START + datetime.timedelta(seconds=step)
            for config in sensor_manager.choose_actions(set(), timestamp):
                for sensor, actions in config.items():
                    sensor.add_actions(actions)
                    sensor.act(timestamp)
            dwell_centres.append([float(sensor.dwell_centre[0, 0]) for sensor in sensors])
        return dwell_centres

    check_set_order_independence(run)


def test_sensor_manager_multiple_action_generators():
    from ..sensor.radar.radar import RadarRotatingElevationBearingRange
    from ..sensormanager import RandomSensorManager
    from ..types.array import StateVector

    def run():
        # Dwell and tilt action generators
        sensor = RadarRotatingElevationBearingRange(
            position_mapping=(0, 2, 4), noise_covar=np.eye(3), ndim_state=6,
            position=np.array([[0], [0], [0]]), rpm=60, fov_angle=np.radians(30),
            vertical_extent=np.radians(30), dwell_centre=StateVector([0.0]),
            tilt_centre=StateVector([0.0]), max_range=100, resolution=np.radians(10))
        sensor.timestamp = START
        sensor_manager = RandomSensorManager([sensor], seed=1)
        values = []
        for step in range(1, 6):
            timestamp = START + datetime.timedelta(seconds=step)
            for config in sensor_manager.choose_actions(set(), timestamp):
                for sensor_, actions in config.items():
                    values.append(sorted(float(action.target_value) for action in actions))
        return values

    check_set_order_independence(run)


def test_reward_function_measurement_noise():
    from ..predictor.particle import ParticlePredictor
    from ..sensor.radar import RadarRotatingBearingRange
    from ..sensormanager.reward import ExpectedKLDivergence
    from ..types.array import StateVector, StateVectors
    from ..types.orderedset import OrderedSet
    from ..types.state import ParticleState
    from ..types.track import Track
    from ..updater.particle import ParticleUpdater

    def run():
        sensor = RadarRotatingBearingRange(
            position_mapping=(0, 2), noise_covar=np.diag([0.01, 1]), ndim_state=4,
            position=np.array([[0], [0]]), rpm=60, fov_angle=np.radians(360),
            dwell_centre=StateVector([0.0]), max_range=200, resolution=np.radians(10), seed=2)
        sensor.timestamp = START
        reward_function = ExpectedKLDivergence(
            ParticlePredictor(_transition_model()), ParticleUpdater(None),
            measurement_noise=True)
        rng = np.random.default_rng(3)
        tracks = OrderedSet(
            Track([ParticleState(
                StateVectors(rng.normal([[10. * i], [1], [5. * i], [1]], 1, (4, 50))),
                weight=np.full(50, 1 / 50), timestamp=START)])
            for i in range(1, 4))
        timestamp = START + datetime.timedelta(seconds=1)
        actions = next(iter(sensor.actions(timestamp)))
        return [reward_function({sensor: [action]}, tracks, timestamp)
                for action in list(actions)[:3]]

    check_set_order_independence(run)
