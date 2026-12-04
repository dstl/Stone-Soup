import datetime
from copy import deepcopy

import numpy as np
import pytest

from stonesoup.platform.base import MovingPlatform
from ...models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from ...types.state import State
from ..platform import PlatformDetectionSimulator
from ..simple import SingleTargetGroundTruthSimulator


def build_platform(sensors, x_velocity):
    state = State(state_vector=[[0], [x_velocity], [0], [0]],
                  timestamp=datetime.datetime(2020, 4, 1))
    model_1d = ConstantVelocity(0.0)  # zero noise so pure movement
    trans_model = CombinedLinearGaussianTransitionModel([model_1d] * 2)
    position_mapping = np.array([[0, 2]])
    platform = MovingPlatform(states=state, sensors=sensors,
                              transition_model=trans_model,
                              position_mapping=position_mapping)
    return platform


@pytest.mark.parametrize("platform_detectable", [True, False])
def test_platform_detection_simulator(sensor_model1,
                                      sensor_model2,
                                      platform_detectable):

    platform1 = build_platform([sensor_model1], 1)
    platform2 = build_platform([sensor_model2], 2)

    ground_truth = ((datetime.datetime(2020, 4, 1) +
                     datetime.timedelta(seconds=i),
                     set()) for i in range(10))
    detector = PlatformDetectionSimulator(ground_truth,
                                          [platform1, platform2],
                                          platform_detectable)

    for n, (time, detections) in enumerate(detector):
        if not platform_detectable:
            assert not detections
            continue

        # Detection count at each step.
        assert len(detections) == 1
        # platform1 position.
        assert platform1.state.state_vector[0, 0] == int(n/2)
        # platform2 position.
        assert platform2.state.state_vector[0, 0] == int(n/2)*2

        for detection in detections:
            assert detection.state_vector.shape == (2*(n % 2) + 2, 1)
        for detection in detections:
            if n % 2 == 0:
                # platform1 detects platform2.
                assert detection.state_vector[0, 0] == \
                       platform2.state.state_vector[0, 0]
            else:
                # platform2 detects platform1.
                assert detection.state_vector[0, 0] == \
                       platform1.state.state_vector[0, 0]
        if n > 10:
            break


def test_platform_ground_truth_detection_simulator(sensor_model1,
                                                   sensor_model2,
                                                   transition_model1):

    platform = build_platform([sensor_model1,
                               sensor_model2],
                              1)

    initial_state = State(np.array([[0], [0], [0], [0]]),
                          timestamp=datetime.datetime(2020, 4, 1))
    ground_truth = SingleTargetGroundTruthSimulator(transition_model1,
                                                    initial_state,
                                                    number_steps=10)

    detector = PlatformDetectionSimulator(ground_truth, [platform])

    for n, (time, detections) in enumerate(detector):
        assert len(detections) == 1  # Detection count at each step.
        for detection in detections:
            assert detection.state_vector.shape == (2*(n % 2) + 2, 1)
        for detection in detections:
            for i in range(0, len(detection.state_vector)):
                # Detection at location of ground truth.
                assert int(detection.state_vector[i]) == int(n/2)


def test_detection_simulator(sensor_model1,
                             sensor_model2,
                             transition_model1):

    # take copies of sensor_model1, otherwise sensor is TRANSFERRED from platform1 to platform2
    platform1 = build_platform([deepcopy(sensor_model1), sensor_model2], 1)
    platform2 = build_platform([deepcopy(sensor_model1)], 2)

    initial_state = State(np.array([[0], [0], [0], [0]]),
                          timestamp=datetime.datetime(2020, 4, 1))
    ground_truth = SingleTargetGroundTruthSimulator(transition_model1,
                                                    initial_state,
                                                    number_steps=10)

    detector = PlatformDetectionSimulator(ground_truth, [platform1, platform2])

    for n, (time, detections) in enumerate(detector):
        assert len(detections) == 2  # Detection count at each step.
        for detection in detections:
            # Detection at location of ground truth or at platform.
            assert int(detection.state_vector[0]) in (int(n/3), 2*int(n/3))


@pytest.mark.parametrize("attributes_inform", [{"sensor_name"}, {}])
def test_informative(sensor_model1,
                     transition_model1,
                     attributes_inform):
    # Tests that metadata is indeed attached to detections as specified:
    sensor = deepcopy(sensor_model1)
    sensor.sensor_name = "Tim"
    platform = build_platform([sensor], 1.0)

    initial_state = State(np.array([[0], [0], [0], [0]]),
                          timestamp=datetime.datetime(2020, 4, 1))
    ground_truth = SingleTargetGroundTruthSimulator(transition_model1,
                                                    initial_state,
                                                    number_steps=10)

    detector = PlatformDetectionSimulator(
        groundtruth=ground_truth,
        platforms=[platform],
        attributes_inform=attributes_inform)
    for _, (_, detections) in enumerate(detector):
        for detection in detections:
            # Detection carries the right metadata:
            if attributes_inform == {"sensor_name"}:
                assert detection.metadata == {'sensor_name': 'Tim'}
            elif attributes_inform == {}:
                assert detection.metadata == {}


def test_platform_detection_simulator_set_order():
    # Platforms measured by another platform's radar get the same noise each run (#1237)
    from ...platform.base import FixedPlatform
    from ...sensor.radar.radar import RadarBearingRange
    from ...tests.seeding import check_set_order_independence
    timestamp = datetime.datetime(2026, 1, 1)

    def run():
        radar = RadarBearingRange(ndim_state=4, position_mapping=(0, 2),
                                  noise_covar=np.diag([0.01, 1.]), seed=1)
        platforms = [
            FixedPlatform(states=State([[x], [0], [y], [0]], timestamp=timestamp),
                          position_mapping=(0, 2), sensors=sensors)
            for x, y, sensors in [(0, 0, [radar]), (100, 0, []), (0, 100, [])]]
        groundtruth = SingleTargetGroundTruthSimulator(
            CombinedLinearGaussianTransitionModel([ConstantVelocity(0.1)] * 2, seed=2),
            State([[50], [1], [50], [1]], timestamp=timestamp), number_steps=3)
        simulator = PlatformDetectionSimulator(groundtruth, platforms)
        return [sorted(detection.state_vector.ravel().tolist() for detection in detections)
                for _, detections in simulator]

    check_set_order_independence(run)
