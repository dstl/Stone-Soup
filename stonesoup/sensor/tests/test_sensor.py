import copy
import datetime

import pytest

from ...models.measurement.linear import LinearGaussian
from ...models.measurement.nonlinear import CartesianToBearingRange, \
    CartesianToElevationBearingRange, Cartesian2DToBearing, CartesianToElevationBearing, \
    CartesianToBearingRangeRate2D, CartesianToElevationRateBearingRateRangeRate
from ...movable import FixedMovable
from ..radar.radar import RadarElevationBearingRangeRate, RadarBearingRange, \
    RadarElevationBearingRange
from ...platform import FixedPlatform
from ...types.groundtruth import GroundTruthPath, GroundTruthState
from ..base import PlatformMountable
from ..sensor import Sensor, SensorSuite, SimpleSensor, Generic2DSensor, Generic3DSensor, \
    ProbabilityOfDetectionSensor
from ..detection_probability import ConstantDetectionProbability, \
    ExponentialDecayDetectionProbability
from ...types.array import StateVector, CovarianceMatrix
from ...types.state import State
from ...tests.seeding import check_seeding

import numpy as np


class DummySensor(Sensor):
    @property
    def measurement_model(self):
        raise NotImplementedError

    def measure(self, **kwargs):
        pass


class DummyBaseSensor(PlatformMountable):
    def measure(self, **kwargs):
        pass


def test_simple_sensor_seed():
    class DummySimpleSensor(SimpleSensor):
        @property
        def measurement_model(self):
            return LinearGaussian(1, [0], np.diag([1]))

        def is_detectable(self, state: GroundTruthState, measurement_model=None) -> bool:
            return True

    s1 = DummySimpleSensor()
    s2 = DummySimpleSensor()
    s4 = DummySimpleSensor(seed=1)
    s3 = DummySimpleSensor(seed=1)
    ground_truths = {GroundTruthState([[0]])}
    measurements1 = s1.measure(ground_truths)
    measurements2 = s2.measure(ground_truths)
    measurements3 = s3.measure(ground_truths)
    measurements4 = s4.measure(ground_truths)
    for m1, m2 in zip(measurements1, measurements2):
        assert m1.state_vector[0] != m2.state_vector[0]
    for m3, m4 in zip(measurements3, measurements4):
        assert np.allclose(m3.state_vector, m4.state_vector)


def test_sensor_position_orientation_setting():
    sensor = DummySensor(position=StateVector([0, 0, 1]))
    assert np.allclose(sensor.position, StateVector([0, 0, 1]))
    assert np.allclose(sensor.orientation, StateVector([0, 0, 0]))
    sensor.position = StateVector([0, 1, 0])
    assert np.allclose(sensor.position, StateVector([0, 1, 0]))
    sensor.orientation = StateVector([0, 1, 0])
    assert np.allclose(sensor.orientation, StateVector([0, 1, 0]))

    position = StateVector([0, 0, 1])
    sensor = DummySensor()
    platform_state = State(state_vector=position + 1, timestamp=datetime.datetime.now())
    platform = FixedPlatform(states=platform_state, position_mapping=[0, 1, 2])
    platform.add_sensor(sensor)
    with pytest.raises(AttributeError):
        sensor.position = StateVector([0, 1, 0])
    with pytest.raises(AttributeError):
        sensor.orientation = StateVector([0, 1, 0])


def test_default_platform():
    sensor = DummySensor(position=StateVector([0, 0, 1]))
    assert np.allclose(sensor.position, StateVector([0, 0, 1]))
    assert np.allclose(sensor.orientation, StateVector([0, 0, 0]))

    sensor = DummySensor(orientation=StateVector([0, 0, 1]))
    assert np.allclose(sensor.orientation, StateVector([0, 0, 1]))
    assert np.allclose(sensor.position, StateVector([0, 0, 0]))


def test_internal_platform_flag():
    sensor = DummySensor(position=StateVector([0, 0, 1]))
    assert sensor._has_internal_controller

    sensor = DummySensor()
    assert not sensor._has_internal_controller

    sensor = DummyBaseSensor()
    assert not sensor._has_internal_controller


def test_changing_platform_from_default():
    position = StateVector([0, 0, 1])
    sensor = DummySensor(position=StateVector([0, 0, 1]))

    platform_state = State(state_vector=position + 1, timestamp=datetime.datetime.now())
    platform = FixedPlatform(states=platform_state, position_mapping=[0, 1, 2])
    with pytest.raises(AttributeError):
        platform.add_sensor(sensor)


@pytest.mark.parametrize('sensor', [DummyBaseSensor, DummySensor])
def test_sensor_measure(sensor):
    # needed for test coverage... Does no harm
    assert sensor().measure() is None


@pytest.fixture
def radar_platform_target():
    pos_mapping = np.array([0, 2, 4])
    vel_mapping = np.array([1, 3, 5])
    noise_covar = CovarianceMatrix(np.eye(4))

    radar = RadarElevationBearingRangeRate(ndim_state=6,
                                           position_mapping=pos_mapping,
                                           velocity_mapping=vel_mapping,
                                           noise_covar=noise_covar)

    # create a platform with the simple radar mounted
    timestamp_init = datetime.datetime.now()
    platform_1_prior_state_vector = StateVector([[5], [0], [0], [0.25], [0], [0]])
    platform_1_state = State(platform_1_prior_state_vector, timestamp_init)

    radar.mounting_offset = StateVector([[0], [0], [0]])
    radar.rotation_offset = StateVector([[0], [0], [0]])

    platform = FixedPlatform(states=platform_1_state,
                             position_mapping=pos_mapping,
                             sensors=[radar])
    target = State(StateVector([[0], [0], [0], [0], [0], [0]]), timestamp_init)

    return radar, platform, target


def test_platform_deepcopy(radar_platform_target):
    # Set up Radar Model
    radar_1, platform_1, target_state = radar_platform_target

    # Make a measurement with a platform
    _ = platform_1.sensors[0].measure({target_state})

    assert platform_1.sensors[0] is radar_1

    # 1st Error - Try and create another platform and make a measurement
    platform_2 = copy.deepcopy(platform_1)

    assert platform_2 is not platform_1
    assert platform_2.sensors[0] is not platform_1.sensors[0]

    assert platform_2.sensors[0].movement_controller is platform_2.movement_controller
    # check no error in measurement
    _ = platform_2.sensors[0].measure({target_state})


def test_sensor_assignment(radar_platform_target):
    radar_1, platform, target_state = radar_platform_target

    # platform_2 = copy.deepcopy(platform)
    radar_2 = copy.deepcopy(radar_1)
    radar_3 = copy.deepcopy(radar_1)

    platform.add_sensor(radar_2)
    platform.add_sensor(radar_3)

    assert len(platform.sensors) == 3
    assert platform.sensors == (radar_1, radar_2, radar_3)

    with pytest.raises(AttributeError):
        platform.sensors = []

    with pytest.raises(TypeError):
        platform.sensors[0] = radar_3

    platform.pop_sensor(1)
    assert len(platform.sensors) == 2
    assert platform.sensors == (radar_1, radar_3)

    platform.add_sensor(radar_2)
    assert len(platform.sensors) == 3
    assert platform.sensors == (radar_1, radar_3, radar_2)

    platform.remove_sensor(radar_3)
    assert len(platform.sensors) == 2
    assert platform.sensors == (radar_1, radar_2)


def test_informative():
    dummy_truth1 = GroundTruthPath([GroundTruthState([1, 1, 1, 1]),
                                    GroundTruthState([2, 1, 2, 1]),
                                    GroundTruthState([3, 1, 3, 1])])
    dummy_truth2 = GroundTruthPath([GroundTruthState([1, 0, -1, -1]),
                                    GroundTruthState([1, 0, -2, -1]),
                                    GroundTruthState([1, 0, -3, -1])])

    position = State(StateVector([0, 0, 0, 0]))
    orientation = StateVector([np.radians(90), 0, 0])
    test_radar = RadarBearingRange(ndim_state=4,
                                   position_mapping=(0, 2),
                                   noise_covar=np.diag([np.radians(1) ** 2, 5 ** 2]),
                                   movement_controller=FixedMovable(states=[position],
                                                                    orientation=orientation,
                                                                    position_mapping=(0, 2))
                                   )
    test_sensor = SensorSuite(attributes_inform=['position', 'orientation'],
                              sensors=[test_radar])

    detections = test_sensor.measure({dummy_truth1, dummy_truth2})

    assert len(detections) == 2

    for detection in detections:
        assert isinstance(detection.measurement_model, CartesianToBearingRange)
        metadata_position = detection.metadata.get('position')
        assert np.allclose(metadata_position, position.state_vector[(0, 2), :])
        metadata_orientation = detection.metadata.get('orientation')
        assert np.allclose(metadata_orientation, orientation)

    position2 = State(StateVector([50, 0, 50, 0]))
    orientation2 = StateVector([np.radians(-90), np.radians(10), 0])
    test_radar2 = RadarElevationBearingRange(ndim_state=4,
                                             position_mapping=(0, 2, 3),
                                             noise_covar=np.diag(
                                                 [np.radians(10) ** 2,
                                                  np.radians(2) ** 2,
                                                  0.1 ** 2]
                                             ),
                                             movement_controller=FixedMovable(
                                                 states=[position2],
                                                 orientation=orientation2,
                                                 position_mapping=(0, 2, 3)
                                             )
                                             )

    test_sensor = SensorSuite(attributes_inform=['position', 'orientation'],
                              sensors=[test_radar, test_radar2])

    detections = test_sensor.measure({dummy_truth1, dummy_truth2})

    assert len(detections) == 4

    for detection in detections:
        assert isinstance(detection.measurement_model, CartesianToBearingRange) \
               or isinstance(detection.measurement_model, CartesianToElevationBearingRange)
        metadata_position = detection.metadata.get('position')
        metadata_orientation = detection.metadata.get('orientation')
        if isinstance(detection.measurement_model, CartesianToBearingRange):
            assert np.allclose(metadata_position, position.state_vector[(0, 2), :])
            assert np.allclose(metadata_orientation, orientation)
        else:
            assert np.allclose(metadata_position, position2.state_vector[(0, 2, 3), :])
            assert np.allclose(metadata_orientation, orientation2)


def test_simple_sensor_seeding():
    truth = GroundTruthState([[10.], [1.], [5.], [1.]], timestamp=datetime.datetime(2026, 1, 1))
    check_seeding(
        lambda seed: RadarBearingRange(
            ndim_state=4, position_mapping=(0, 2), noise_covar=np.diag([0.01, 1]),
            position=StateVector([0, 0]), seed=seed),
        lambda sensor, random_state: next(iter(
            sensor.measure({truth}, random_state=random_state))).state_vector)


@pytest.mark.parametrize("measurement_model_class", [CartesianToBearingRange, LinearGaussian,
                                                     Cartesian2DToBearing])
def test_generic_sensor_2d(measurement_model_class):
    sensor = Generic2DSensor(measurement_model_class=measurement_model_class,
                             ndim_state=4,
                             position_mapping=(0, 2),
                             noise_covar=np.diag([1, 1]),
                             min_range=10,
                             max_range=100,
                             fov_angle=np.pi/6)
    measurement_model = sensor.measurement_model
    assert isinstance(measurement_model, measurement_model_class)
    assert measurement_model.ndim_state == 4
    assert measurement_model.mapping == (0, 2)
    assert np.all(measurement_model.noise_covar == np.diag([1, 1]))

    target_short = State([1, 0, 0, 0])
    target_long = State([101, 0, 0, 0])
    target_left = State([0, 0, 50, 0])
    target_right = State([0, 0, -50, 0])
    target_centre = State([50, 0, 0, 0])

    assert not sensor.is_detectable(target_short)
    assert not sensor.is_detectable(target_long)
    assert not sensor.is_detectable(target_left)
    assert not sensor.is_detectable(target_right)
    assert sensor.is_detectable(target_centre)


@pytest.mark.parametrize("measurement_model_class", [CartesianToElevationBearingRange,
                                                     LinearGaussian,
                                                     CartesianToElevationBearing])
def test_generic_sensor_3d(measurement_model_class):
    sensor = Generic3DSensor(measurement_model_class=measurement_model_class,
                             ndim_state=6,
                             position_mapping=(0, 2, 4),
                             noise_covar=np.diag([1, 1, 1]),
                             min_range=10,
                             max_range=100,
                             fov_angle=np.pi/6,
                             vertical_extent=np.pi/6)
    measurement_model = sensor.measurement_model
    assert isinstance(measurement_model, measurement_model_class)
    assert measurement_model.ndim_state == 6
    assert measurement_model.mapping == (0, 2, 4)
    assert np.all(measurement_model.noise_covar == np.diag([1, 1, 1]))

    target_short = State([1, 0, 0, 0, 0, 0])
    target_long = State([101, 0, 0, 0, 0, 0])
    target_left = State([0, 0, 50, 0, 0, 0])
    target_right = State([0, 0, -50, 0, 0, 0])
    target_up = State([0, 0, 0, 0, 50, 0])
    target_down = State([0, 0, 0, 0, -50, 0])
    target_centre = State([50, 0, 0, 0, 0, 0])

    assert not sensor.is_detectable(target_short)
    assert not sensor.is_detectable(target_long)
    assert not sensor.is_detectable(target_left)
    assert not sensor.is_detectable(target_right)
    assert not sensor.is_detectable(target_up)
    assert not sensor.is_detectable(target_down)
    assert sensor.is_detectable(target_centre)


@pytest.mark.parametrize("measurement_model_class", [CartesianToBearingRangeRate2D,
                                                     LinearGaussian])
def test_generic_sensor_2d_velocity(measurement_model_class):
    sensor = Generic2DSensor(measurement_model_class=measurement_model_class,
                             ndim_state=4,
                             position_mapping=(0, 2),
                             velocity_mapping=(1, 3),
                             noise_covar=np.diag([1, 1, 1, 1]))
    measurement_model = sensor.measurement_model
    if isinstance(measurement_model, LinearGaussian):
        assert measurement_model.mapping == (0, 2, 1, 3)
    else:
        assert measurement_model.mapping == (0, 2)
        assert measurement_model.velocity_mapping == (1, 3)


@pytest.mark.parametrize("measurement_model_class", [CartesianToElevationRateBearingRateRangeRate,
                                                     LinearGaussian])
def test_generic_sensor_3d_velocity(measurement_model_class):
    sensor = Generic3DSensor(measurement_model_class=measurement_model_class,
                             ndim_state=6,
                             position_mapping=(0, 2, 4),
                             velocity_mapping=(1, 3, 5),
                             noise_covar=np.diag([1, 1, 1, 1, 1, 1]))
    measurement_model = sensor.measurement_model
    if isinstance(measurement_model, LinearGaussian):
        assert measurement_model.mapping == (0, 2, 4, 1, 3, 5)
    else:
        assert measurement_model.mapping == (0, 2, 4)
        assert measurement_model.velocity_mapping == (1, 3, 5)


@pytest.mark.parametrize("detection_probability_model", (
        [ConstantDetectionProbability(p_d=0.5)],
        [ExponentialDecayDetectionProbability(decay_rate=10)],
        [ConstantDetectionProbability(p_d=0.5),
         ExponentialDecayDetectionProbability(decay_rate=10)],
        []))
def test_probability_detection_sensor(detection_probability_model):
    state = State([10, 0])
    sensor_kwargs = dict(measurement_model_class=CartesianToBearingRange,
                         ndim_state=2,
                         position_mapping=(0, 1),
                         noise_covar=np.diag([1, 1]))
    if detection_probability_model:
        sensor_kwargs["detection_probability_models"] = detection_probability_model
    sensor = ProbabilityOfDetectionSensor(**sensor_kwargs)
    p_d = 1
    for model in detection_probability_model:
        p_d *= model(state, sensor.create_measurement_model(check_visibility=True))

    for i in range(10):
        random_state = np.random.RandomState(seed=i)
        random_state_2 = np.random.RandomState(seed=i)
        dets = sensor.measure({state}, noise=False, random_state=random_state)
        if random_state_2.random() > p_d:
            assert not dets
        else:
            assert dets
