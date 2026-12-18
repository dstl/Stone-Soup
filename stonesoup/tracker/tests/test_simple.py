import datetime

import numpy as np
import pytest

from ..simple import SingleTargetTracker, MultiTargetTracker, \
    MultiTargetMixtureTracker, SingleTargetMixtureTracker, BayesianSearchMultiTargetTracker
from ...sensor.radar import RadarRotatingBearingRange
from ...platform import FixedPlatform
from ...types.state import ParticleState, State
from ...types.array import StateVector, StateVectors
from ...predictor.particle import ParticlePredictor
from ...models.transition.linear import RandomWalk, CombinedLinearGaussianTransitionModel


def test_single_target_tracker(
        initiator, deleter, detector, data_associator, updater):
    tracker = SingleTargetTracker(
        initiator, deleter, detector, data_associator, updater)

    previous_time = datetime.datetime(2018, 1, 1, 13, 59)
    total_tracks = set()
    for time, tracks in tracker:
        assert time == previous_time + datetime.timedelta(minutes=1)
        assert len(tracks) <= 1  # Shouldn't have more than one track
        for track in tracks:
            assert len(track.states) <= 10  # Deleter should delete these
        total_tracks |= tracks

        previous_time = time

    assert len(total_tracks) >= 2  # Should of had at least 2 over all steps


def test_single_target_mixture_tracker(
        initiator, deleter, detector, data_mixture_associator, updater):
    tracker = SingleTargetMixtureTracker(
        initiator, deleter, detector, data_mixture_associator, updater)

    previous_time = datetime.datetime(2018, 1, 1, 13, 59)
    total_tracks = set()
    for time, tracks in tracker:
        assert time == previous_time + datetime.timedelta(minutes=1)
        assert len(tracks) <= 1  # Shouldn't have more than one track
        for track in tracks:
            assert len(track.states) <= 10  # Deleter should delete them
        total_tracks |= tracks

        previous_time = time
    assert len(total_tracks) >= 2


def test_multi_target_tracker(
        initiator, deleter, detector, data_associator, updater):
    tracker = MultiTargetTracker(
        initiator, deleter, detector, data_associator, updater)

    previous_time = datetime.datetime(2018, 1, 1, 13, 59)
    max_tracks = 0
    total_tracks = set()
    for time, tracks in tracker:
        assert time == previous_time + datetime.timedelta(minutes=1)
        assert len(tracks) <= 3  # Shouldn't have more than three tracks
        for track in tracks:
            assert len(track.states) <= 10  # Deleter should delete these
        if len(tracks) == 3:
            sorted_vectors = sorted(track.state_vector for track in tracks)
            assert sorted_vectors[0] + 10 == sorted_vectors[1]
            assert sorted_vectors[1] + 10 == sorted_vectors[2]

        max_tracks = max(max_tracks, len(tracks))
        total_tracks |= tracks

        previous_time = time

    assert max_tracks >= 3  # Should of had at least 3 tracks in single step
    assert len(total_tracks) >= 6  # Should of had at least 6 over all steps


def test_multi_target_mixture_tracker(
        initiator, deleter, detector, data_mixture_associator, updater):
    tracker = MultiTargetMixtureTracker(
        initiator, deleter, detector, data_mixture_associator, updater)

    previous_time = datetime.datetime(2018, 1, 1, 13, 59)
    max_tracks = 0
    total_tracks = set()
    for time, tracks in tracker:
        assert time == previous_time + datetime.timedelta(minutes=1)
        # assert len(tracks) <= 3  # Shouldn't have more than three tracks
        for track in tracks:
            assert len(track.states) <= 10  # Deleter should delete these
        # if len(tracks) == 3:
        #    sorted_vectors = sorted(track.state_vector for track in tracks)
        #    assert sorted_vectors[0] + 10 == sorted_vectors[1]
        #    assert sorted_vectors[1] + 10 == sorted_vectors[2]

        max_tracks = max(max_tracks, len(tracks))
        total_tracks |= tracks

        previous_time = time

    assert max_tracks >= 3  # Should of had at least 3 tracks in single step
    assert len(total_tracks) >= 6  # Should of had at least 6 over all steps


def test_multi_target_bayesian_search_tracker(
        initiator, deleter, detector, data_associator, updater):
    previous_time = datetime.datetime(2018, 1, 1, 13, 59)
    search_state = ParticleState(StateVectors([StateVector([-1, -1]), StateVector([-1, 0]),
                                               StateVector([-1, 1]), StateVector([0, 1]),
                                               StateVector([1, 1]), StateVector([1, 0]),
                                               StateVector([1, -1]), StateVector([0, -1])]),
                                 weight=np.ones(8)/8,
                                 timestamp=previous_time)
    search_predictor = ParticlePredictor(CombinedLinearGaussianTransitionModel(
        [RandomWalk(1e-16), RandomWalk(1e-16)]))
    tracker = BayesianSearchMultiTargetTracker(
        initiator, deleter, detector, data_associator, updater, search_state=search_state,
        detection_probability=0.9, search_predictor=search_predictor)
    assert tracker.sensors == set()
    assert tracker.platforms == set()

    sensor_1 = RadarRotatingBearingRange(position_mapping=(0, 1),
                                         noise_covar=np.diag([1, 1]),
                                         dwell_centre=StateVector([0.]),
                                         rpm=60,
                                         fov_angle=np.radians(45),
                                         position=StateVector([0, 0, 0]))
    sensor_2 = RadarRotatingBearingRange(position_mapping=(0, 1),
                                         noise_covar=np.diag([1, 1]),
                                         dwell_centre=StateVector([np.radians(180)]),
                                         rpm=60,
                                         fov_angle=np.radians(45))
    platform = FixedPlatform(states=State([0, 0]), position_mapping=(0, 1))
    platform.add_sensor(sensor_2)

    detector.sensors = {sensor_1}
    detector.platforms = {platform}

    assert tracker.sensors == {sensor_1, sensor_2}
    assert tracker.platforms == {platform}

    max_tracks = 0
    total_tracks = set()
    previous_search_state = tracker.search_state
    for time, tracks in tracker:
        visible_states = np.zeros(8).astype(bool)
        for sensor in tracker.sensors:
            visible_states = visible_states + sensor.is_detectable(search_state)
            sensor.dwell_centre = sensor.dwell_centre + np.radians(45)
        assert np.all(((tracker.search_state.weight - previous_search_state.weight) < 0) ==
                      visible_states)
        expected_weight = previous_search_state.weight
        expected_weight[visible_states] *= 0.1
        expected_weight /= np.sum(expected_weight)
        assert np.all(tracker.search_state.weight.astype(float) ==
                      pytest.approx(expected_weight.astype(float)))
        previous_search_state = tracker.search_state
        assert time == previous_time + datetime.timedelta(minutes=1)
        assert len(tracks) <= 3  # Shouldn't have more than three tracks
        for track in tracks:
            assert len(track.states) <= 10  # Deleter should delete these
        if len(tracks) == 3:
            sorted_vectors = sorted(track.state_vector for track in tracks)
            assert sorted_vectors[0] + 10 == sorted_vectors[1]
            assert sorted_vectors[1] + 10 == sorted_vectors[2]

        max_tracks = max(max_tracks, len(tracks))
        total_tracks |= tracks

        previous_time = time

    assert max_tracks >= 3  # Should of had at least 3 tracks in single step
    assert len(total_tracks) >= 6  # Should of had at least 6 over all steps
