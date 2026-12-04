import datetime
from itertools import product

import numpy as np
from scipy.stats import poisson
import pytest
from pytest import approx

from ..beam_pattern import StationaryBeam
from ..beam_shape import Beam2DGaussian
from ..radar import RadarBearingRange, RadarElevationBearingRange, RadarRotatingBearingRange, \
    AESARadar, RadarRasterScanBearingRange, RadarBearingRangeRate, RadarBearingRangeRate2D, \
    RadarElevationBearingRangeRate, RadarBearing, RadarRotatingBearing, \
    RadarRotatingElevationBearingRange
from ....functions import rotz, rotx, roty, cart2sphere
from ....models.measurement.linear import LinearGaussian
from ....types.angle import Bearing, Elevation
from ....types.array import StateVector, CovarianceMatrix
from ....types.groundtruth import GroundTruthState, GroundTruthPath
from ....types.state import State, ParticleState, StateVectors
from ....types.detection import TrueDetection
from ....models.clutter.clutter import ClutterModel
from ....platform.base import Obstacle
from ....platform.shape import Shape


def h2d(state, pos_map, translation_offset, rotation_offset):
    xyz = StateVector([[state.state_vector[pos_map[0], 0] - translation_offset[0, 0]],
                       [state.state_vector[pos_map[1], 0] - translation_offset[1, 0]],
                       [0]])

    # Get rotation matrix
    theta_z = -rotation_offset[2, 0]
    theta_y = rotation_offset[1, 0]
    theta_x = -rotation_offset[0, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)

    xyz_rot = rotation_matrix @ xyz
    x = xyz_rot[0, 0]
    y = xyz_rot[1, 0]
    # z = 0  # xyz_rot[2, 0]

    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)

    return np.array([[Bearing(phi)], [rho]])


def h3d(state, pos_map, translation_offset, rotation_offset):
    xyz = state.state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_z = - rotation_offset[2, 0]
    theta_y = rotation_offset[1, 0]
    theta_x = - rotation_offset[0, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, theta = cart2sphere(*xyz_rot)

    return np.array([[Elevation(theta)], [Bearing(phi)], [rho]])


@pytest.mark.parametrize(
    "h, sensorclass, ndim_state, pos_mapping, noise_covar, position, target, max_range,"
    " bearing_only_flag",
    [
        (
                h2d,  # h
                RadarBearingRange,  # sensorclass
                2,
                np.array([0, 1]),  # pos_mapping
                np.array([[0.015, 0],
                          [0, 0.1]]),  # noise_covar
                StateVector([[1], [1]]),  # position
                np.array([[200], [10]]),  # target
                1000,  # max_range
                False,  # bearing_only_flag
        ),
        (
                h3d,  # h
                RadarElevationBearingRange,  # sensorclass
                3,
                np.array([0, 1, 2]),  # pos_mapping
                np.array([[0.015, 0, 0],
                          [0, 0.015, 0],
                          [0, 0, 0.1]]),  # noise_covar
                StateVector([[1], [1], [0]]),  # position
                np.array([[200], [10], [10]]),  # target
                1000,  # max_range
                False   # bearing_only_flag
        ),
        (
                h2d,    # h
                RadarBearing,   # sensorclass
                2,  # ndim_state
                np.array([0, 1]),   # pos_mapping
                np.array([[0.015]]),    # noise_covar
                StateVector([[1], [1]]),    # position
                np.array([[200], [10]]),    # target
                1000,   # range
                True    # bearing_only_flag
        )

    ],
    ids=["RadarBearingRange", "RadarElevationBearingRange", "RadarBearing"]
)
def test_simple_radar(h, sensorclass, ndim_state, pos_mapping, noise_covar, position, target,
                      max_range, bearing_only_flag):
    # Instantiate the simple radar
    radar = sensorclass(ndim_state=ndim_state,
                        position_mapping=pos_mapping,
                        noise_covar=noise_covar,
                        position=position,
                        max_range=max_range)

    assert (np.equal(radar.position, position).all())

    target_state = GroundTruthState(target, timestamp=datetime.datetime.now())
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    assert radar.is_detectable(target_truth)

    # Generate a noiseless measurement for the given target
    measurement = radar.measure(truth, noise=False)
    measurement = next(iter(measurement))  # Get measurement from set

    # Assert correction of generated measurement
    assert (measurement.timestamp == target_state.timestamp)
    eval_m = h(target_state,
               pos_map=pos_mapping,
               translation_offset=position,
               rotation_offset=radar.orientation)
    if bearing_only_flag:
        assert np.allclose(
            measurement.state_vector.astype(np.float64),
            eval_m.astype(np.float64)[0])
    else:
        assert np.allclose(
            measurement.state_vector.astype(np.float64),
            eval_m.astype(np.float64))

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    target2_state = GroundTruthState(target, timestamp=datetime.datetime.now())
    target2_truth = GroundTruthPath([target2_state])

    truth.add(target2_truth)

    # Generate a noiseless measurement for each of the given target states
    measurements = radar.measure(truth)
    assert all(radar.is_detectable(t) for t in truth)

    # Two measurements for 2 truth states
    assert len(measurements) == 2

    # Measurements store ground truth paths
    for measurement in measurements:
        assert measurement.groundtruth_path in truth
        assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    # Assert that no detection is made when target is out of range
    target3 = np.array([[2_000], [20], [20]])
    target3_state = GroundTruthState(target3, timestamp=datetime.datetime.now())
    target3_truth = GroundTruthPath([target3_state])

    # Don't want any noise since we're range testing
    measurement3 = radar.measure(target3_truth, noise=False)

    # Check no detection have been made when target is out of range
    assert (len(measurement3) == 0)
    assert not radar.is_detectable(target3_truth)


def h2d_rr(state, pos_map, vel_map, translation_offset, rotation_offset, velocity):
    xyz = StateVector([[state.state_vector[pos_map[0], 0] - translation_offset[0, 0]],
                       [state.state_vector[pos_map[1], 0] - translation_offset[1, 0]],
                       [0]])

    # Get rotation matrix
    theta_z = - rotation_offset[2, 0]
    theta_y = - rotation_offset[1, 0]
    theta_x = - rotation_offset[0, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, _ = cart2sphere(*xyz_rot)

    # Calculate range rate extension
    # Determine the net velocity component in the engagement
    xyz_vel = np.array([[state.state_vector[vel_map[0], 0] - velocity[0, 0]],
                        [state.state_vector[vel_map[1], 0] - velocity[1, 0]],
                        [0]])

    # Use polar to calculate range rate
    rr = np.dot(xyz[:, 0], xyz_vel[:, 0]) / np.linalg.norm(xyz)

    return np.array([[Bearing(phi)], [rho], [rr]])


def h3d_rr(state, pos_map, vel_map, translation_offset, rotation_offset, velocity):
    xyz = state.state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_z = - rotation_offset[2, 0]
    theta_y = - rotation_offset[1, 0]
    theta_x = - rotation_offset[0, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, theta = cart2sphere(*xyz_rot)

    # Calculate range rate extension
    # Determine the net velocity component in the engagement
    xyz_vel = state.state_vector[vel_map, :] - velocity

    # Use polar to calculate range rate
    rr = np.dot(xyz[:, 0], xyz_vel[:, 0]) / np.linalg.norm(xyz)

    return np.array([[theta], [phi], [rho], [rr]])


@pytest.mark.parametrize(
    "h, sensorclass, pos_mapping, vel_mapping, noise_covar, position",
    [
        (
                h2d_rr,  # h
                RadarBearingRangeRate,  # sensorclass
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                np.array([[0.05, 0, 0],
                          [0, 0.015, 0],
                          [0, 0, 10]]),  # noise_covar
                StateVector([[100], [0], [0]])  # position
        ),
        (
                h2d_rr,  # h
                RadarBearingRangeRate2D,  # sensorclass
                np.array([0, 2]),  # pos_mapping
                np.array([1, 3]),  # vel_mapping
                np.array([[0.05, 0, 0],
                          [0, 0.015, 0],
                          [0, 0, 10]]),  # noise_covar
                StateVector([[100], [0]])  # position
        ),
        (
                h3d_rr,
                RadarElevationBearingRangeRate,
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                np.array([[0.05, 0, 0, 0],
                          [0, 0.05, 0, 0],
                          [0, 0, 0.015, 0],
                          [0, 0, 0, 10]]),  # noise_covar
                StateVector([[100], [0], [0]])  # position
        )
    ],
    ids=["RadarBearingRangeRate", "RadarBearingRangeRate2D", "RadarElevationBearingRangeRate"]
)
def test_range_rate_radar(h, sensorclass, pos_mapping, vel_mapping, noise_covar, position):
    # Instantiate the rotating radar
    radar = sensorclass(ndim_state=6,
                        position_mapping=pos_mapping,
                        velocity_mapping=vel_mapping,
                        noise_covar=noise_covar,
                        position=position)

    assert (np.equal(radar.position, position).all())

    target_state = GroundTruthState(np.array([[200], [10], [0], [0], [0], [0]]),
                                    timestamp=datetime.datetime.now())
    target_truth = GroundTruthPath([target_state])
    truth = {target_truth}

    assert radar.is_detectable(target_truth)

    # Generate a noiseless measurement for the given target
    measurement = radar.measure(truth, noise=False)
    measurement = next(iter(measurement))  # Get measurement from set

    # Assert correction of generated measurement
    assert (measurement.timestamp == target_state.timestamp)
    assert (np.equal(measurement.state_vector, h(target_state,
                                                 pos_map=pos_mapping,
                                                 vel_map=vel_mapping,
                                                 translation_offset=position,
                                                 rotation_offset=radar.orientation,
                                                 velocity=radar.velocity)).all())

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    target2_state = GroundTruthState(np.array([[200], [10], [0], [0], [0], [0]]),
                                     timestamp=datetime.datetime.now())
    target2_truth = GroundTruthPath([target2_state])

    truth.add(target2_truth)

    # Generate a noiseless measurement for each of the given target states
    measurements = radar.measure(truth)

    # Two measurements for 2 truth states
    assert len(measurements) == 2
    assert all(radar.is_detectable(t) for t in truth)

    # Measurements store ground truth paths
    for measurement in measurements:
        assert measurement.groundtruth_path in truth


@pytest.mark.parametrize(
    "sensorclass, radar_position, radar_orientation, state, measurement_mapping, noise_covar,"
    " dwell_centre, rpm, max_range, fov_angle, timestamp_flag, bearing_only_flag",
    [
        (
            RadarRotatingBearing,
            StateVector(np.array(([[1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            2,  # state
            np.array([0, 1]),  # measurement_mapping
            CovarianceMatrix(np.array([[0.015]])),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            True,  # timestamp_flag
            True    # bearing_only_flag
        ),
        (
            RadarRotatingBearing,
            StateVector(np.array(([[1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            2,  # state
            np.array([0, 1]),  # measurement_mapping
            CovarianceMatrix(np.array([[0.015]])),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            False,  # timestamp_flag
            True    # bearing_only_flag
        ),
        (
            RadarRotatingBearingRange,
            StateVector(np.array(([[1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            2,  # state
            np.array([0, 1]),  # measurement_mapping
            CovarianceMatrix(np.array([[0.015, 0], [0, 0.1]])),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            True,  # timestamp_flag
            False    # bearing_only_flag
        ),
        (
            RadarRotatingBearingRange,
            StateVector(np.array(([[1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            2,  # state
            np.array([0, 1]),  # measurement_mapping
            CovarianceMatrix(np.array([[0.015, 0], [0, 0.1]])),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            False,  # timestamp_flag
            False    # bearing_only_flag
        )
    ],
    ids=["BearingTimestampInitiated", "BearingTimestampUninitiated",
         "BearingRangeTimestampInitiated", "BearingRangeTimestampUninitiated"]
)
def test_rotating_radar(sensorclass, radar_position, radar_orientation, state,
                        measurement_mapping, noise_covar, dwell_centre, rpm, max_range, fov_angle,
                        timestamp_flag, bearing_only_flag):
    timestamp = datetime.datetime.now()

    target_state = GroundTruthState(radar_position + np.array([[5], [5]]), timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    # Create a radar object
    radar = sensorclass(position=radar_position,
                        orientation=radar_orientation,
                        ndim_state=state,
                        position_mapping=measurement_mapping,
                        noise_covar=noise_covar,
                        dwell_centre=dwell_centre,
                        rpm=rpm,
                        max_range=max_range,
                        fov_angle=fov_angle)

    # timestamp_flag set to true if testing with radar.timestamp initiated
    if timestamp_flag:
        radar.timestamp = timestamp

    # Assert that the object has been correctly initialised
    assert (np.equal(radar.position, radar_position).all())

    # Generate a noiseless measurement for the given target
    measurement = radar.measure(truth, noise=False)

    # Assert no measurements since target is not in FOV
    assert len(measurement) == 0
    assert not radar.is_detectable(target_truth)

    # Rotate radar such that the target is in FOV
    timestamp = timestamp + datetime.timedelta(seconds=0.5)
    radar.act(timestamp)

    target_state = GroundTruthState(radar_position + np.array([[5], [5]]), timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement = radar.measure(truth, noise=False)
    measurement = next(iter(measurement))

    eval_m = h2d(target_state,
                 measurement_mapping,
                 radar.position,
                 radar.orientation + [[0],
                                      [0],
                                      [radar.dwell_centre[0, 0]]])

    # Assert correction of generated measurement
    assert (measurement.timestamp == target_state.timestamp)
    if bearing_only_flag:
        assert (np.equal(measurement.state_vector, eval_m[0]).all())
    else:
        assert (np.equal(measurement.state_vector, eval_m).all())
    assert radar.is_detectable(target_truth)

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    target2_state = GroundTruthState(radar_position + np.array([[4], [4]]), timestamp=timestamp)
    target2_truth = GroundTruthPath([target2_state])

    truth.add(target2_truth)

    # Generate a noiseless measurement for each of the given target states
    measurements = radar.measure(truth, noise=False)

    # Two measurements for 2 truth states
    assert len(measurements) == 2
    assert all(radar.is_detectable(t) for t in truth)

    # Measurements store ground truth paths
    for measurement in measurements:
        assert measurement.groundtruth_path in truth
        assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    assert radar.measure(set()) == set()


@pytest.mark.parametrize(
    "sensorclass, radar_position, radar_orientation, state, measurement_mapping, noise_covar,"
    " dwell_centre, tilt_centre, rpm, max_range, fov_angle, vertical_extent, timestamp_flag",
    [
        (
            RadarRotatingElevationBearingRange,
            StateVector(np.array(([[1], [1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            3,  # state
            np.array([0, 1, 2]),  # measurement_mapping
            CovarianceMatrix(np.array(np.diag([0.01, 0.01, 0.1]))),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            StateVector([[0]]),  # tilt_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            np.pi,  # vertical_extent
            True,  # timestamp_flag
        ),
        (
            RadarRotatingElevationBearingRange,
            StateVector(np.array(([[1], [1], [1]]))),  # radar_position
            StateVector([[0], [0], [np.pi]]),  # radar_orientation
            3,  # state
            np.array([0, 1, 2]),  # measurement_mapping
            CovarianceMatrix(np.array(np.diag([0.01, 0.01, 0.1]))),  # noise_covar
            StateVector([[-np.pi]]),  # dwell_centre
            StateVector([[0]]),  # tilt_centre
            20,  # rpm
            100,  # max_range
            np.pi / 3,  # fov_angle
            np.pi,  # vertical_extent
            False,  # timestamp_flag
        )
    ],
    ids=["ElevationBearingRangeTimestampInitiated", "ElevationBearingRangeTimestampUninitiated"]
)
def test_rotating_radar_3d(sensorclass, radar_position, radar_orientation, state,
                           measurement_mapping, noise_covar, dwell_centre, tilt_centre, rpm,
                           max_range, fov_angle, vertical_extent, timestamp_flag):
    timestamp = datetime.datetime.now()

    target_state = GroundTruthState(radar_position + np.array([[5], [5], [0]]),
                                    timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    # Create a radar object
    radar = sensorclass(position=radar_position,
                        orientation=radar_orientation,
                        ndim_state=state,
                        position_mapping=measurement_mapping,
                        noise_covar=noise_covar,
                        dwell_centre=dwell_centre,
                        tilt_centre=tilt_centre,
                        rpm=rpm,
                        max_range=max_range,
                        fov_angle=fov_angle,
                        vertical_extent=vertical_extent)

    # timestamp_flag set to true if testing with radar.timestamp initiated
    if timestamp_flag:
        radar.timestamp = timestamp

    # Assert that the object has been correctly initialised
    assert (np.equal(radar.position, radar_position).all())

    # Generate a noiseless measurement for the given target
    measurement = radar.measure(truth, noise=False)

    # Assert no measurements since target is not in FOV
    assert len(measurement) == 0
    assert not radar.is_detectable(target_truth)

    # Rotate radar such that the target is in FOV
    timestamp = timestamp + datetime.timedelta(seconds=0.5)
    radar.act(timestamp)

    target_state = GroundTruthState(radar_position + np.array([[5], [5], [0]]),
                                    timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement = radar.measure(truth, noise=False)
    measurement = next(iter(measurement))

    eval_m = h3d(target_state,
                 measurement_mapping,
                 radar.position,
                 radar.orientation + [[0],
                                      [0],
                                      [radar.dwell_centre[0, 0]]])

    # Assert correction of generated measurement
    assert (measurement.timestamp == target_state.timestamp)
    assert (np.equal(measurement.state_vector, eval_m).all())
    assert radar.is_detectable(target_truth)

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    target2_state = GroundTruthState(radar_position + np.array([[4], [4], [0]]),
                                     timestamp=timestamp)
    target2_truth = GroundTruthPath([target2_state])

    truth.add(target2_truth)

    # Generate a noiseless measurement for each of the given target states
    measurements = radar.measure(truth, noise=False)

    # Two measurements for 2 truth states
    assert len(measurements) == 2
    assert all(radar.is_detectable(t) for t in truth)

    # Measurements store ground truth paths
    for measurement in measurements:
        assert measurement.groundtruth_path in truth
        assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    assert radar.measure(set()) == set()


def test_raster_scan_radar():
    # Input arguments
    # TODO: pytest parametrisation
    timestamp = datetime.datetime.now()
    noise_covar = CovarianceMatrix(np.array([[0.015, 0],
                                             [0, 0.1]]))

    # The radar is positioned at (1,1)
    radar_position = StateVector(
        np.array(([[1], [1]])))
    # The radar is facing left/east
    radar_orientation = StateVector([[0], [0], [np.pi]])
    # The radar antenna is facing opposite the radar orientation
    dwell_centre = StateVector([[np.pi / 4]])
    rpm = 20  # 20 Rotations Per Minute Counter-clockwise
    max_range = 100  # Max range of 100m
    fov_angle = np.pi / 12  # FOV angle of pi/12 (15 degrees)
    for_angle = np.pi + fov_angle  # FOR angle of pi*(13/12) (195 degrees)
    # This will be mean the dwell centre will reach at the limits -pi/2 and
    # pi/2. As the edge of the beam will reach the full FOV

    target_state = GroundTruthState(radar_position + np.array([[-5], [5]]), timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement_mapping = np.array([0, 1])

    # Create a radar object
    radar = RadarRasterScanBearingRange(position=radar_position,
                                        orientation=radar_orientation,
                                        ndim_state=2,
                                        position_mapping=measurement_mapping,
                                        noise_covar=noise_covar,
                                        dwell_centre=dwell_centre,
                                        rpm=rpm,
                                        max_range=max_range,
                                        fov_angle=fov_angle,
                                        for_angle=for_angle)
    radar.timestamp = timestamp

    # Assert that the object has been correctly initialised
    assert np.array_equal(radar.position, radar_position)

    # Generate a noiseless measurement for the given target
    measurement = radar.measure(truth, noise=False)

    # Assert no measurements since target is not in FOV
    assert len(measurement) == 0
    assert not radar.is_detectable(target_truth)

    # Rotate radar
    timestamp = timestamp + datetime.timedelta(seconds=0.5)
    radar.act(timestamp)

    target_state = GroundTruthState(radar_position + np.array([[-5], [5]]), timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement = radar.measure(truth, noise=False)

    # Assert no measurements since target is not in FOV
    assert len(measurement) == 0
    assert not radar.is_detectable(target_truth)

    # Rotate radar such that the target is in FOV
    timestamp = timestamp + datetime.timedelta(seconds=1.0)
    radar.act(timestamp)

    target_state = GroundTruthState(radar_position + np.array([[-5], [5]]), timestamp=timestamp)
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement = radar.measure(truth, noise=False)
    measurement = next(iter(measurement))

    eval_m = h2d(target_state,
                 [0, 1],
                 radar.position,
                 radar.orientation + [[0],
                                      [0],
                                      [radar.dwell_centre[0, 0]]])

    # Assert correction of generated measurement
    assert measurement.timestamp == target_state.timestamp
    assert np.array_equal(measurement.state_vector, eval_m)
    assert radar.is_detectable(target_truth)

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)


def test_aesaradar():
    target = State([75e3, 0, 10e3, 0, 20e3, 0], timestamp=datetime.datetime.now())

    radar = AESARadar(antenna_gain=30,
                      position_mapping=[0, 2, 4],
                      position=StateVector([0.0] * 3),
                      orientation=StateVector([0.0] * 3),
                      frequency=100e6,
                      number_pulses=5,
                      duty_cycle=0.1,
                      band_width=30e6,
                      beam_width=np.deg2rad(10),
                      probability_false_alarm=1e-6,
                      rcs=10,
                      receiver_noise=3,
                      swerling_on=False,
                      beam_shape=Beam2DGaussian(peak_power=50e3),
                      beam_transition_model=StationaryBeam(
                          centre=[np.deg2rad(15), np.deg2rad(20)]),
                      measurement_model=None)

    [prob_detection, snr, swer_rcs, tran_power, spoil_gain,
     spoil_width] = radar.gen_probability(target)
    assert approx(swer_rcs, 1) == 10.0
    assert approx(prob_detection, 3) == 0.688
    assert approx(spoil_width, 2) == 0.19
    assert approx(spoil_gain, 2) == 29.58
    assert approx(tran_power, 2) == 7715.00
    assert approx(snr, 2) == 16.01


def test_swer(repeats=10000):
    # initialise list or rcs (radar cross sections)
    list_rcs = np.zeros(repeats)
    # generic target
    target = State([75e3, 0, 10e3, 0, 20e3, 0], timestamp=datetime.datetime.now())
    # define sensor
    radar = AESARadar(antenna_gain=30,
                      frequency=100e6,
                      number_pulses=5,
                      duty_cycle=0.1,
                      band_width=30e6,
                      beam_width=np.deg2rad(10),
                      probability_false_alarm=1e-6,
                      rcs=10,
                      receiver_noise=3,
                      swerling_on=True,
                      beam_shape=Beam2DGaussian(peak_power=50e3),
                      beam_transition_model=StationaryBeam(
                          centre=[np.deg2rad(15), np.deg2rad(20)]),
                      measurement_model=None,
                      position=StateVector([0.0] * 3),
                      orientation=StateVector([0.0] * 3))
    # populate list of random rcs
    for i in range(0, repeats):
        list_rcs[i] = radar.gen_probability(target)[2]
    # check histogram follows the Swerling 1 case probability distribution
    bin_height, bin_edge = np.histogram(list_rcs, 20, density=True)
    x = (bin_edge[:-1] + bin_edge[1:]) / 2
    height = 1 / (float(radar.rcs)) * np.exp(-x / float(radar.rcs))

    assert np.allclose(height, bin_height, rtol=0.03,
                       atol=0.05 * np.max(bin_height))


def test_detection():
    radar = AESARadar(antenna_gain=30,
                      position=StateVector([0.0] * 3),
                      orientation=StateVector([0.0] * 3),
                      frequency=100e6,
                      number_pulses=5,
                      duty_cycle=0.1,
                      band_width=30e6,
                      beam_width=np.deg2rad(10),
                      probability_false_alarm=1e-6,
                      rcs=10,
                      receiver_noise=3,
                      swerling_on=False,
                      beam_shape=Beam2DGaussian(peak_power=50e3),
                      beam_transition_model=StationaryBeam(
                          centre=[np.deg2rad(15), np.deg2rad(20)]),
                      measurement_model=LinearGaussian(
                          noise_covar=np.diag([1, 1, 1]),
                          mapping=[0, 1, 2],
                          ndim_state=3))

    target_state = GroundTruthState([50e3, 10e3, 20e3], timestamp=datetime.datetime.now())
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    measurement = radar.measure(truth)
    measurement = next(iter(measurement))  # Get measurement from set

    assert np.allclose(measurement.state_vector,
                       StateVector([50e3, 10e3, 20e3]), atol=5)

    # Assert is TrueDetection type
    assert isinstance(measurement, TrueDetection)
    assert measurement.groundtruth_path is target_truth
    assert isinstance(measurement.groundtruth_path, GroundTruthPath)

    target2_state = GroundTruthState([50e3, 10e3, 20e3], timestamp=datetime.datetime.now())
    target2_truth = GroundTruthPath([target2_state])

    truth.add(target2_truth)

    # Generate a noiseless measurement for each of the given target states
    measurements = radar.measure(truth)

    # Two measurements for 2 truth states
    assert len(measurements) == 2

    # Measurements store ground truth paths
    for measurement in measurements:
        assert measurement.groundtruth_path in truth
        assert isinstance(measurement.groundtruth_path, GroundTruthPath)


def test_failed_detect():
    target_state = GroundTruthState([75e3, 0, 10e3, 0, 20e3, 0], timestamp=datetime.datetime.now())
    target_truth = GroundTruthPath([target_state])

    truth = {target_truth}

    radar = AESARadar(antenna_gain=30,
                      position_mapping=[0, 2, 4],
                      position=StateVector([0.0] * 3),
                      orientation=StateVector([0.0] * 3),
                      frequency=100e6,
                      number_pulses=5,
                      duty_cycle=0.1,
                      band_width=30e6,
                      beam_width=np.deg2rad(10),
                      probability_false_alarm=1e-6,
                      rcs=10,
                      receiver_noise=3,
                      swerling_on=False,
                      beam_shape=Beam2DGaussian(peak_power=50e3),
                      beam_transition_model=StationaryBeam(
                          centre=[np.deg2rad(30), np.deg2rad(40)]),
                      measurement_model=LinearGaussian(noise_covar=np.diag([1, 1, 1]),
                                                       mapping=[0, 2, 4],
                                                       ndim_state=6))

    # Assert no measurements since target is not in range
    assert len(radar.measure(truth)) == 0


def test_target_rcs():
    # targets with the rcs
    rcs_10 = (GroundTruthState([150e3, 0.0, 0.0], timestamp=None))
    rcs_10.rcs = 10
    rcs_20 = (GroundTruthState([250e3, 0.0, 0.0], timestamp=None))
    rcs_20.rcs = 20

    radar = AESARadar(antenna_gain=36,
                      position_mapping=[0, 1, 2],
                      position=StateVector([0.0] * 3),
                      orientation=StateVector([0.0] * 3),
                      frequency=10e9,
                      number_pulses=10,
                      duty_cycle=0.18,
                      band_width=24591.9,
                      beam_width=np.deg2rad(5),
                      rcs=None,  # no default rcs
                      receiver_noise=5,
                      probability_false_alarm=5e-3,
                      beam_shape=Beam2DGaussian(peak_power=1e4),
                      measurement_model=None,
                      beam_transition_model=StationaryBeam(centre=[0, 0]))

    (det_prob, snr, swer_rcs, _, _, _) = radar.gen_probability(rcs_10)
    assert swer_rcs == 10
    assert approx(snr, 3) == 8.197
    (det_prob, snr, swer_rcs, _, _, _) = radar.gen_probability(rcs_20)
    assert swer_rcs == 20
    assert round(snr, 3) == 2.125

    with pytest.raises(
            ValueError, match="Truth missing 'rcs' attribute and no default 'rcs' provided"):
        rcs_none = (GroundTruthState([150e3, 0.0, 0.0], timestamp=None))
        rcs_none.rcs = None
        radar.gen_probability(rcs_none)

    with pytest.raises(
            ValueError, match="Truth missing 'rcs' attribute and no default 'rcs' provided"):
        rcs_missing = (GroundTruthState([150e3, 0.0, 0.0], timestamp=None))
        radar.gen_probability(rcs_missing)


@pytest.mark.parametrize("radar, clutter_params", [
        (RadarBearingRange(ndim_state=4,
                           position_mapping=[0, 2],
                           noise_covar=np.eye(2)),
            ((-50, 50), (-50, 50))),
        (RadarBearing(ndim_state=4,
                      position_mapping=[0, 2],
                      noise_covar=np.array([[1]])),
            ((-50, 50), (-50, 50))),
        (RadarElevationBearingRange(ndim_state=6,
                                    position_mapping=[0, 2, 4],
                                    noise_covar=np.eye(3)),
            ((-50, 50), (-50, 50), (-50, 50))),
        (RadarRotatingBearingRange(ndim_state=4,
                                   position_mapping=[0, 2],
                                   noise_covar=np.array([[np.radians(0.5) ** 2, 0],
                                                         [0, 1 ** 2]]),
                                   position=np.array([[0], [1]]),
                                   rpm=60,
                                   fov_angle=np.radians(30),
                                   dwell_centre=StateVector([0.0]),
                                   max_range=np.inf),
         ((-50, 50), (-50, 50))),
        (RadarRotatingBearing(ndim_state=4,
                              position_mapping=[0, 2],
                              noise_covar=np.array([[np.radians(0.5) ** 2]]),
                              position=np.array([[0], [1]]),
                              rpm=60,
                              fov_angle=np.radians(30),
                              dwell_centre=StateVector([0.0]),
                              max_range=np.inf),
         ((-50, 50), (-50, 50))),
        (RadarRotatingElevationBearingRange(ndim_state=6,
                                            position_mapping=[0, 2, 4],
                                            noise_covar=np.diag([np.radians(0.5)**2,
                                                                 np.radians(0.5)**2,
                                                                 1**2]),
                                            position=np.array([[0], [1], [0]]),
                                            rpm=60,
                                            fov_angle=np.radians(30),
                                            vertical_extent=np.radians(90),
                                            dwell_centre=StateVector([0]),
                                            tilt_centre=StateVector([0]),
                                            max_range=np.inf),
         ((-50, 50), (-50, 50), (-50, 50))),
    ],
    ids=["RadarBearingRange", "RadarBearing", "RadarElevationBearingRange",
         "RadarRotatingBearingRange", "RadarRotatingBearing", "RadarRotatingElevationBearingRange"]
)
def test_clutter_model(radar, clutter_params):
    # Test that the radar correctly adds clutter when it has a clutter
    # model.

    # The amount of clutter generated by the model is determined by a
    # Poisson distribution. To ensure it produces at least one false alarm,
    # we use a RandomState
    clutter_rate = 5
    seed = 1
    random_state_test = np.random.RandomState(seed=seed)
    p_test = poisson.rvs(clutter_rate, random_state=random_state_test)
    while p_test <= 0:
        seed += 1
        random_state_test = np.random.RandomState(seed=seed)
        p_test = random_state_test.poisson(clutter_rate)
    # Now we know this seed will give us a poisson value >= 1
    random_state = np.random.RandomState(seed=seed)

    model_test = ClutterModel(clutter_rate=clutter_rate,
                              ndim_state=radar.ndim_state,
                              mapping=radar.position_mapping,
                              distribution=random_state.uniform,
                              dist_params=clutter_params,
                              seed=random_state)
    radar.clutter_model = model_test
    if radar.ndim_state == 6:
        truth = State(StateVector([1, 1, 1, 1, 1, 1]), timestamp=datetime.datetime.now())
    else:
        truth = State(StateVector([1, 1, 1, 1]), timestamp=datetime.datetime.now())
    measurements = radar.measure({truth})
    assert len([target for target in measurements if (isinstance(target, TrueDetection))]) == 1
    assert len(measurements) >= 1


@pytest.fixture
def sensor():
    return RadarRotatingElevationBearingRange(position_mapping=[0, 1, 2],
                                              noise_covar=np.diag([0, 0, 0]),
                                              ndim_state=3,
                                              position=np.array([[0], [0], [0]]),
                                              rpm=0,
                                              fov_angle=2*np.pi,
                                              vertical_extent=np.pi,
                                              dwell_centre=StateVector([0]),
                                              tilt_centre=StateVector([0]),
                                              max_range=np.inf)


@pytest.fixture
def targets():
    return [GroundTruthState(StateVector([1, 0, 0])),
            GroundTruthState(StateVector([np.sqrt(1/2), np.sqrt(1/2), 0])),
            GroundTruthState(StateVector([0, 1, 0])),
            GroundTruthState(StateVector([-np.sqrt(1/2), np.sqrt(1/2), 0])),
            GroundTruthState(StateVector([-1, 0, 0])),
            GroundTruthState(StateVector([-np.sqrt(1/2), -np.sqrt(1/2), 0])),
            GroundTruthState(StateVector([0, -1, 0])),
            GroundTruthState(StateVector([np.sqrt(1/2), -np.sqrt(1/2), 0])),
            GroundTruthState(StateVector([1, 0, 1])),
            GroundTruthState(StateVector([np.sqrt(1/2), np.sqrt(1/2), 1])),
            GroundTruthState(StateVector([0, 1, 1])),
            GroundTruthState(StateVector([-np.sqrt(1/2), np.sqrt(1/2), 1])),
            GroundTruthState(StateVector([-1, 0, 1])),
            GroundTruthState(StateVector([-np.sqrt(1/2), -np.sqrt(1/2), 1])),
            GroundTruthState(StateVector([0, -1, 1])),
            GroundTruthState(StateVector([np.sqrt(1/2), -np.sqrt(1/2), 1])),
            GroundTruthState(StateVector([0, 0, 1])),
            GroundTruthState(StateVector([1, 0, -1])),
            GroundTruthState(StateVector([np.sqrt(1/2), np.sqrt(1/2), -1])),
            GroundTruthState(StateVector([0, 1, -1])),
            GroundTruthState(StateVector([-np.sqrt(1/2), np.sqrt(1/2), -1])),
            GroundTruthState(StateVector([-1, 0, -1])),
            GroundTruthState(StateVector([-np.sqrt(1/2), -np.sqrt(1/2), -1])),
            GroundTruthState(StateVector([0, -1, -1])),
            GroundTruthState(StateVector([np.sqrt(1/2), -np.sqrt(1/2), -1])),
            GroundTruthState(StateVector([0, 0, -1]))]


@pytest.mark.parametrize(["pan", "tilt", "ans"],
                         ([0, 0, 0],
                          [45, 0, 1],
                          [90, 0, 2],
                          [135, 0, 3],
                          [180, 0, 4],
                          [225, 0, 5],
                          [270, 0, 6],
                          [315, 0, 7],
                          [0, 45, 8],
                          [45, 45, 9],
                          [90, 45, 10],
                          [135, 45, 11],
                          [180, 45, 12],
                          [225, 45, 13],
                          [270, 45, 14],
                          [315, 45, 15],
                          [0, 90, 16],
                          [0, -45, 17],
                          [45, -45, 18],
                          [90, -45, 19],
                          [135, -45, 20],
                          [180, -45, 21],
                          [225, -45, 22],
                          [270, -45, 23],
                          [315, -45, 24],
                          [0, -90, 25]))
def test_ebr_detectable(pan, tilt, ans, sensor, targets):
    sensor.dwell_centre = StateVector([np.radians(pan)])
    sensor.tilt_centre = StateVector([np.radians(tilt)])
    sensor.fov_angle = 0.001
    sensor.vertical_extent = 0.001

    for i, target in enumerate(targets):
        if i == ans:
            assert sensor.is_detectable(target)
        else:
            assert not sensor.is_detectable(target)


def test_ebr_detections(sensor, targets):
    for pan, tilt in product(45*np.arange(8), 45*np.arange(5)-90):
        sensor.dwell_centre = StateVector([np.radians(pan)])
        sensor.tilt_centre = StateVector([np.radians(tilt)])
        for target in targets:
            detections = sensor.measure({target}, noise=False)
            detection = next(iter(detections))
            assert np.allclose(target.state_vector,
                               detection.measurement_model.inverse_function(detection))


@pytest.mark.parametrize("sensor, params",
                         [
                            (RadarBearingRange,
                                {'ndim_state': 2,
                                 'position_mapping': [0, 1],
                                 'noise_covar': np.array([[np.radians(0.5) ** 2, 0],
                                                         [0, 1]]),
                                 'position': np.array([[0], [1]]),
                                 'max_range': np.inf}),
                            (RadarBearing,
                                {'ndim_state': 2,
                                 'position_mapping': [0, 1],
                                 'noise_covar': np.array([[np.radians(0.5) ** 2]]),
                                 'position': np.array([[0], [1]]),
                                 'max_range': np.inf,
                                 'moving_obstacle_flag': True}),
                            (RadarRotatingBearingRange,
                                {'ndim_state': 2,
                                 'position_mapping': [0, 1],
                                 'noise_covar': np.array([[np.radians(0.5) ** 2, 0],
                                                         [0, 1]]),
                                 'position': np.array([[0], [1]]),
                                 'max_range': 100,
                                 'dwell_centre': StateVector([np.radians(90)]),
                                 'fov_angle': np.radians(30),
                                 'rpm': 0}),
                            (RadarRotatingBearing,
                                {'ndim_state': 2,
                                 'position_mapping': [0, 1],
                                 'noise_covar': np.array([[np.radians(0.5) ** 2]]),
                                 'position': np.array([[0], [1]]),
                                 'max_range': 100,
                                 'dwell_centre': StateVector([np.radians(90)]),
                                 'fov_angle': np.radians(30),
                                 'rpm': 0}),
                         ],
                         ids=["is_vis_radar_bearing_range", "is_vis_radar_bearing",
                              "is_vis_rotating_radar_bearing_range",
                              "is_vis_rotating_radar_bearing"])
def test_is_visible_sensors(sensor, params):

    obs_state = State(StateVector([[0], [75]]))
    shape = Shape(shape_data=np.array([[-5, -5, 5, 5], [-5, 5, 5, -5]]))
    obs_configs = [{Obstacle(states=obs_state,
                             shape=shape,
                             position_mapping=(0, 1))}]

    shape_2 = Shape(shape_data=np.array([[-0.5, -0.5, 0.5, 0.5], [-0.5, 0.5, 0.5, -0.5]]))
    obstacle_grid_positions = np.meshgrid(np.linspace(-12, 12, 11),
                                          np.linspace(50.75, 99, 11))
    obstacle_grid_positions = np.vstack([np.hstack(obstacle_grid_positions[0]),
                                         np.hstack(obstacle_grid_positions[1])])

    obs_configs.append({Obstacle(states=State(StateVector(obstacle_grid_positions[:, 0])),
                                 shape=shape_2,
                                 position_mapping=(0, 1))})
    for obs_pos in obstacle_grid_positions[:, 1:].T:
        obs_configs[1].update({Obstacle.from_obstacle(next(iter(obs_configs[1])),
                                                      states=State(StateVector(obs_pos)))})

    states = [GroundTruthState(StateVector([[25], [50]])),
              GroundTruthState(StateVector([[0], [50]])),
              GroundTruthState(StateVector([[-25], [50]])),
              GroundTruthState(StateVector([[-25], [99]])),
              GroundTruthState(StateVector([[0], [99]])),
              GroundTruthState(StateVector([[25], [99]]))]

    # states not visible with limited FOV sensor
    not_vis_set_1 = [StateVector([[25], [50]]),
                     StateVector([[-25], [50]]),
                     StateVector([[-25], [99]]),
                     StateVector([[25], [99]])]
    bool_state_vis_1 = np.array([False, True, False, False, False, False])  # For particle state

    # states not visible
    not_vis_set_2 = [StateVector([[0], [99]])]
    bool_state_vis_2 = np.array([True, True, True, True, False, True])  # For particle state

    # states in obstacles
    in_obs_set_2 = [StateVector([[0], [99]])]
    bool_states_in_obs1 = np.full(6, False)
    bool_states_in_obs2 = np.array([False, False, False, False, True, False])

    test_part_state = ParticleState(StateVectors(
            [state.state_vector[:, 0] for state in states]).T)
    vis_sensor_no_obs = sensor(**params)
    for obs_config in obs_configs:

        params['obstacles'] = obs_config
        vis_informed_sensor = sensor(**params)

        # Test measuring obstacles
        obs_measure = vis_informed_sensor.measure({*obs_config})
        assert len(obs_measure) == 0

        # Test particle state functionality
        if (isinstance(vis_informed_sensor, RadarRotatingBearing) or
                isinstance(vis_informed_sensor, RadarRotatingBearingRange)):
            assert np.all(vis_informed_sensor.is_visible(test_part_state)
                          & vis_informed_sensor.is_detectable(test_part_state) == bool_state_vis_1)
        else:
            assert np.all(vis_informed_sensor.is_visible(test_part_state) == bool_state_vis_2)

        if len(obs_config) > 1:
            assert np.all(vis_informed_sensor.in_obstacle(test_part_state) == bool_states_in_obs2)
        else:
            assert np.all(vis_informed_sensor.in_obstacle(test_part_state) == bool_states_in_obs1)
        # Test all states visible when no obstacles in sensor
        assert not np.any(vis_sensor_no_obs.in_obstacle(test_part_state))

        # Test individual state functionality
        for state in states:
            measurement = vis_informed_sensor.measure({state}, noise=False)
            meas_plus_obs = vis_informed_sensor.measure({state, *obs_config}, noise=False)

            if ((isinstance(vis_informed_sensor, RadarRotatingBearing) or
                isinstance(vis_informed_sensor, RadarRotatingBearingRange))
                and np.any(np.all(state.state_vector == not_vis_set_1, axis=1)))\
                    or np.any(np.all(state.state_vector == not_vis_set_2, axis=1)):
                assert len(measurement) == 0
                # Check that obstacles aren't measured
                assert len(meas_plus_obs) == 0
                # Test StateVector input
                assert not (vis_informed_sensor.is_visible(state.state_vector)
                            and vis_informed_sensor.is_detectable(state))
            else:
                assert np.all(list(measurement)[0].state_vector ==
                              vis_informed_sensor.measurement_model.function(state))
                # Check that obstacles aren't measured
                assert np.all(list(measurement)[0].state_vector ==
                              list(meas_plus_obs)[0].state_vector)
                # Test StateVector input
                assert (vis_informed_sensor.is_visible(state.state_vector)
                        and vis_informed_sensor.is_detectable(state))

            if (len(obs_config) > 1) and \
                    np.any(np.all(state.state_vector == in_obs_set_2, axis=1)):
                assert vis_informed_sensor.in_obstacle(state)
                assert vis_informed_sensor.in_obstacle(state.state_vector)
            else:
                assert not vis_informed_sensor.in_obstacle(state)
                assert not vis_informed_sensor.in_obstacle(state.state_vector)

            # Check no obstacles returns correct response
            assert not np.any(vis_sensor_no_obs.in_obstacle(state))


@pytest.mark.parametrize('max_range', [np.inf, 50])
def test_is_visible_multiple_moving_obstacles(max_range):
    # When several obstacles move in the same time step, each one's vertices
    # must be updated before checking visibility (previously a shared cache
    # meant only the first obstacle to be checked was updated, so the others
    # kept their old outlines)
    shape = Shape(shape_data=np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]]))
    timestamp = datetime.datetime(2026, 1, 1)
    obstacle_a = Obstacle(states=State(StateVector([[20], [20]]), timestamp=timestamp),
                          position_mapping=(0, 1), shape=shape)
    obstacle_b = Obstacle(states=State(StateVector([[-20], [-20]]), timestamp=timestamp),
                          position_mapping=(0, 1), shape=shape)
    sensor = RadarBearingRange(ndim_state=2,
                               position_mapping=(0, 1),
                               noise_covar=np.diag([np.radians(1)**2, 1]),
                               position=StateVector([[0], [0]]),
                               obstacles=[obstacle_a, obstacle_b],
                               moving_obstacle_flag=True,
                               max_range=max_range)
    target = StateVector([[5], [0]])
    assert sensor.is_visible(target)

    # Both obstacles move; obstacle B now sits between the sensor and target
    timestamp += datetime.timedelta(seconds=1)
    obstacle_a.states.append(State(StateVector([[30], [30]]), timestamp=timestamp))
    obstacle_b.states.append(State(StateVector([[2.5], [0]]), timestamp=timestamp))
    assert not sensor.is_visible(target)
    assert sensor.is_visible(StateVector([[-5], [0]]))


@pytest.mark.parametrize('n_distant_obstacles', [0, 150])  # ray cast and STR tree
@pytest.mark.parametrize('max_range', [np.inf, 50])
def test_obstacles_updated_after_init(max_range, n_distant_obstacles):
    # Obstacles replaced or modified after the sensor is created must be
    # considered in visibility and in obstacle checks
    shape = Shape(shape_data=np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]]))
    distant_obstacles = {Obstacle(states=State(StateVector([[-100 - 3*n], [100]])),
                                  position_mapping=(0, 1), shape=shape)
                         for n in range(n_distant_obstacles)}
    blocking_obstacle = Obstacle(states=State(StateVector([[2.5], [0]])),
                                 position_mapping=(0, 1), shape=shape)
    sensor = RadarBearingRange(ndim_state=2,
                               position_mapping=(0, 1),
                               noise_covar=np.diag([np.radians(1)**2, 1]),
                               position=StateVector([[0], [0]]),
                               obstacles=set(distant_obstacles),
                               max_range=max_range)
    target = StateVector([[5], [0]])
    in_obstacle_state = StateVector([[2.5], [0]])
    assert sensor.is_visible(target)
    assert not sensor.in_obstacle(in_obstacle_state)

    # Replacing the obstacles
    sensor.obstacles = distant_obstacles | {blocking_obstacle}
    assert not sensor.is_visible(target)
    assert sensor.in_obstacle(in_obstacle_state)

    sensor.obstacles = set(distant_obstacles)
    assert sensor.is_visible(target)
    assert not sensor.in_obstacle(in_obstacle_state)

    # Adding and removing obstacles by reassignment
    sensor.obstacles = sensor.obstacles | {blocking_obstacle}
    assert not sensor.is_visible(target)
    assert sensor.in_obstacle(in_obstacle_state)

    sensor.obstacles = sensor.obstacles - {blocking_obstacle}
    assert sensor.is_visible(target)
    assert not sensor.in_obstacle(in_obstacle_state)

    # Modifying the set in place is picked up once it is reassigned
    sensor.obstacles.add(blocking_obstacle)
    sensor.obstacles = sensor.obstacles
    assert not sensor.is_visible(target)
    assert sensor.in_obstacle(in_obstacle_state)

    # Removing all obstacles
    sensor.obstacles = None
    assert sensor.is_visible(target)
    assert not sensor.in_obstacle(in_obstacle_state)


@pytest.mark.parametrize('n_obstacles', [10, 150])  # ray cast and STR tree
def test_obstacle_cache_not_rebuilt_when_obstacles_unchanged(n_obstacles):
    # The cached obstacle data should be reused, rather than rebuilt, when
    # the obstacles have not changed since the cache was last built
    shape = Shape(shape_data=np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]]))
    obstacles = {Obstacle(states=State(StateVector([[-100 - 3*n], [100]])),
                          position_mapping=(0, 1), shape=shape)
                 for n in range(n_obstacles)}
    sensor = RadarBearingRange(ndim_state=2,
                               position_mapping=(0, 1),
                               noise_covar=np.diag([np.radians(1)**2, 1]),
                               position=StateVector([[0], [0]]),
                               obstacles=obstacles)
    target = StateVector([[5], [0]])
    assert sensor.is_visible(target)

    all_verts = sensor._all_verts
    all_rel_edges = sensor._all_rel_edges
    obstacle_tree = sensor._cached_obstacle_tree
    if n_obstacles > 100:
        assert obstacle_tree is not None

    def assert_cache_reused():
        assert sensor._all_verts is all_verts
        assert sensor._all_rel_edges is all_rel_edges
        assert sensor._cached_obstacle_tree is obstacle_tree

    # Repeated calls with unchanged obstacles reuse the cache
    sensor._update_obstacle_cache()
    assert_cache_reused()
    assert sensor.is_visible(target)
    assert not sensor.in_obstacle(target)
    assert_cache_reused()

    # Assigning new obstacles does rebuild the cache
    sensor.obstacles = obstacles
    assert sensor.is_visible(target)
    assert sensor._all_verts is not all_verts and sensor._all_verts == all_verts
    assert sensor._all_rel_edges is not all_rel_edges and sensor._all_rel_edges == all_rel_edges


def test_aesaradar_seeding():
    from ....tests.seeding import check_seeding
    # Target at range where detection probability is ~0.5, so detection is random
    target = GroundTruthState([75e3, 10e3, 20e3], timestamp=datetime.datetime(2026, 1, 1))

    def factory(seed):
        return AESARadar(
            antenna_gain=30, position=StateVector([0.0] * 3), orientation=StateVector([0.0] * 3),
            frequency=100e6, number_pulses=5, duty_cycle=0.1, band_width=30e6,
            beam_width=np.deg2rad(10), probability_false_alarm=1e-6, rcs=10, receiver_noise=3,
            swerling_on=True, beam_shape=Beam2DGaussian(peak_power=50e3),
            beam_transition_model=StationaryBeam(centre=[np.deg2rad(15), np.deg2rad(20)]),
            measurement_model=LinearGaussian(
                noise_covar=np.diag([1, 1, 1]), mapping=[0, 1, 2], ndim_state=3),
            seed=seed)

    def call(radar, random_state):
        # Measurement model unseeded, so its noise must be driven by the radar's random state
        return [[detection.state_vector
                 for detection in radar.measure({target}, random_state=random_state)]
                for _ in range(20)]

    check_seeding(factory, call)


def test_aesaradar_seeded_measurement_model():
    from ....tests.seeding import assert_global_random_state_unchanged
    # Close target, so detection (drawn using radar's random state) is near certain
    target = GroundTruthState([7.5e3, 1e3, 2e3], timestamp=datetime.datetime(2026, 1, 1))

    def factory(model_seed, radar_seed):
        return AESARadar(
            antenna_gain=30, position=StateVector([0.0] * 3), orientation=StateVector([0.0] * 3),
            frequency=100e6, number_pulses=5, duty_cycle=0.1, band_width=30e6,
            beam_width=np.deg2rad(10), probability_false_alarm=1e-6, rcs=10, receiver_noise=3,
            swerling_on=False, beam_shape=Beam2DGaussian(peak_power=50e3),
            beam_transition_model=StationaryBeam(centre=[np.deg2rad(15), np.deg2rad(20)]),
            measurement_model=LinearGaussian(
                noise_covar=np.diag([1, 1, 1]), mapping=[0, 1, 2], ndim_state=3, seed=model_seed),
            seed=radar_seed)

    def noise(radar, n=10):
        detections = [detection for _ in range(n) for detection in radar.measure({target})]
        assert len(detections) == n
        return [detection.state_vector - detection.measurement_model.function(target)
                for detection in detections]

    with assert_global_random_state_unchanged():
        draws = noise(factory(1, 2))
        # Seeded model's noise not repeated (despite model being copied for each measurement)
        assert len({tuple(np.ravel(draw)) for draw in draws}) == len(draws)
        # Seeded model's random state used for noise, rather than radar's
        assert np.array_equal(draws, noise(factory(1, 3)))
        # Unseeded model uses radar's
        assert np.array_equal(noise(factory(None, 2)), noise(factory(None, 2)))
        assert not np.array_equal(noise(factory(None, 2)), noise(factory(None, 3)))
