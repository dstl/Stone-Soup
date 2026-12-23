import datetime

import pytest
import numpy as np

from ...types.state import State
from ..simple import SimpleDetectionSimulator, SwitchDetectionSimulator, \
    SingleTargetGroundTruthSimulator, SwitchOneTargetGroundTruthSimulator
from ...tests.seeding import check_seeding


@pytest.fixture(params=[datetime.timedelta(seconds=1),
                        datetime.timedelta(seconds=10),
                        datetime.timedelta(minutes=1)])
def timestep(request):
    return request.param


def test_simple_detection_simulator(
        transition_model1, measurement_model, timestep):
    initial_state = State(
        np.array([[0], [0], [0], [0]]), timestamp=datetime.datetime.now())
    groundtruth = SingleTargetGroundTruthSimulator(
        transition_model1, initial_state, timestep)
    meas_range = np.array([[-1, 1], [-1, 1]]) * 5000
    simulate_detections = SimpleDetectionSimulator(
        groundtruth, measurement_model, meas_range, clutter_rate=3)

    total_detections = set()
    clutter_detections = set()
    for step, (time, detections) in enumerate(simulate_detections):
        total_detections |= detections
        clutter_detections |= simulate_detections.clutter_detections

        # Check time increments correctly
        assert time == initial_state.timestamp + step * timestep

    # Check both real and clutter detections are generated
    assert len(total_detections) > len(clutter_detections)

    # Check clutter is generated within specified bounds
    for clutter in clutter_detections:
        assert (meas_range[:, 0] <= clutter.state_vector.ravel()).all()
        assert (meas_range[:, 1] >= clutter.state_vector.ravel()).all()

    assert simulate_detections.clutter_spatial_density == 3e-8

    # Check random seed gives consistent results
    simulate_detections1 = SimpleDetectionSimulator(
        groundtruth, measurement_model, meas_range, clutter_rate=3, seed=1)
    simulate_detections2 = SimpleDetectionSimulator(
        groundtruth, measurement_model, meas_range, clutter_rate=3, seed=1)

    for (_, detections1), (_, detections2) in zip(simulate_detections1, simulate_detections2):
        state_vectors1 = tuple(tuple(det.state_vector) for det in detections1)
        state_vectors2 = tuple(tuple(det.state_vector) for det in detections2)
        for sv in state_vectors1:
            assert sv in state_vectors2


def test_switch_detection_simulator(
        transition_model1, transition_model2, measurement_model, timestep):
    initial_state = State(
        np.array([[0], [0], [0], [0]]), timestamp=datetime.datetime.now())
    model_probs = [[0.5, 0.5], [0.5, 0.5]]
    groundtruth = SwitchOneTargetGroundTruthSimulator(
        transition_models=[transition_model1, transition_model2],
        model_probs=model_probs,
        initial_state=initial_state,
        timestep=timestep)
    meas_range = np.array([[-1, 1], [-1, 1]]) * 5000

    # Create detector with 0 and 1 detection probability.
    detector = SwitchDetectionSimulator(
        groundtruth, measurement_model, meas_range, clutter_rate=3,
        detection_probabilities=[0, 1])

    # Create reference detector with 1 detection probability.
    test_detector = SimpleDetectionSimulator(
        groundtruth, measurement_model, meas_range, clutter_rate=3,
        detection_probability=1
    )

    # Run both detectors
    total_detections = set()
    clutter_detections = set()
    for step, (time, detections) in enumerate(detector):
        total_detections |= detections
        clutter_detections |= detector.clutter_detections

        # Check time increments correctly
        assert time == initial_state.timestamp + step * timestep

    test_detections = set()
    test_clutter_detections = set()
    for step, (time, detections) in enumerate(test_detector):
        test_detections |= detections
        test_clutter_detections |= test_detector.clutter_detections

    # Check both real and clutter detections are generated
    assert len(total_detections)
    assert len(clutter_detections)

    # Check clutter is generated within specified bounds
    for clutter in clutter_detections | test_clutter_detections:
        assert (meas_range[:, 0] <= clutter.state_vector.ravel()).all()
        assert (meas_range[:, 1] >= clutter.state_vector.ravel()).all()

    # Ensure switching probability detector has less detections than 100%
    # detection probability detector i.e. it switched to zero probability
    # of detection at some point.
    assert len(total_detections - clutter_detections) \
        < len(test_detections - test_clutter_detections)


def test_simple_detection_simulator_seeding(transition_model1, measurement_model):
    initial_state = State(
        np.array([[0], [0], [0], [0]]), timestamp=datetime.datetime(2026, 1, 1))
    meas_range = np.array([[-1, 1], [-1, 1]]) * 50

    def call(simulator, random_state):
        return [sorted(np.ravel(detection.state_vector).tolist() for detection in detections)
                for _, detections in simulator.detections_gen(random_state)]

    check_seeding(
        lambda seed: SimpleDetectionSimulator(
            SingleTargetGroundTruthSimulator(transition_model1, initial_state, number_steps=20),
            measurement_model, meas_range, detection_probability=0.5, clutter_rate=2, seed=seed),
        call)


def test_simple_detection_simulator_model_seeding(transition_model1):
    from ...models.measurement.linear import LinearGaussian
    initial_state = State(
        np.array([[0], [0], [0], [0]]), timestamp=datetime.datetime(2026, 1, 1))
    meas_range = np.array([[-1, 1], [-1, 1]]) * 50

    def call(simulator, random_state):
        return [sorted(np.ravel(detection.state_vector).tolist() for detection in detections)
                for _, detections in simulator.detections_gen(random_state)]

    # Measurement model unseeded, so its noise must be driven by the simulator's random state
    check_seeding(
        lambda seed: SimpleDetectionSimulator(
            SingleTargetGroundTruthSimulator(transition_model1, initial_state, number_steps=10),
            LinearGaussian(4, [0, 2], np.eye(2)), meas_range, detection_probability=1,
            clutter_rate=0, seed=seed),
        call)
