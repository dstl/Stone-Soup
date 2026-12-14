import numpy as np
import pytest
from pytest import approx
from scipy.stats import multivariate_normal
from scipy.linalg import inv

from ..nonlinear import (
    CartesianToElevationBearingRange, CartesianToBearingRange, Cartesian3DToBearingRange,
    CartesianToElevationBearing, Cartesian2DToBearing, CartesianToBearingRangeRate,
    CartesianToElevationBearingRangeRate, RangeRangeRateBinning,
    CartesianToAzimuthElevationRange, CartesianToBearingRangeRate2D,
    CartesianToElevationRateBearingRateRangeRate)

from ...base import ReversibleModel
from ...measurement.linear import LinearGaussian
from ....functions import jacobian as compute_jac
from ....functions import pol2cart
from ....functions import rotz, rotx, roty, cart2sphere, cart2az_el_rg
from ....types.angle import Bearing, Elevation, Azimuth
from ....types.array import StateVector, StateVectors
from ....types.detection import Detection
from ....types.state import State, CovarianceMatrix, ParticleState


def h1d(state_vector, pos_map, translation_offset, rotation_offset):
    xyz = StateVector([[state_vector[0, 0] - translation_offset[0, 0]],
                      [state_vector[1, 0] - translation_offset[1, 0]],
                      [0]])

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]

    rotation_matrix = rotx(theta_x) @ roty(theta_y) @ rotz(theta_z)
    xyz_rot = rotation_matrix @ xyz

    _, phi, _ = cart2sphere(*xyz_rot)

    return StateVector([Bearing(phi)])


def h2d(state_vector, pos_map, translation_offset, rotation_offset):

    xyz = StateVector([[state_vector[0, 0] - translation_offset[0, 0]],
                      [state_vector[1, 0] - translation_offset[1, 0]],
                      [0]])

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]

    rotation_matrix = rotx(theta_x) @ roty(theta_y) @ rotz(theta_z)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, _ = cart2sphere(*xyz_rot)

    return StateVector([Bearing(phi), rho])


def h3d(state_vector, pos_map,  translation_offset, rotation_offset):
    xyz = state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]
    theta_y = - theta_y

    rotation_matrix = rotx(theta_x) @ roty(theta_y) @ rotz(theta_z)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, theta = cart2sphere(*xyz_rot)

    return StateVector([Elevation(theta), Bearing(phi), rho])


def h3d_bearing_range(state_vector, pos_map, translation_offset, rotation_offset):
    xyz = state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]
    theta_y = - theta_y

    rotation_matrix = rotx(theta_x) @ roty(theta_y) @ rotz(theta_z)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, _ = cart2sphere(*xyz_rot)

    return StateVector([Bearing(phi), rho])


def hbearing(state_vector, pos_map, translation_offset, rotation_offset):
    xyz = state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]

    rotation_matrix = rotx(theta_x) @ roty(theta_y) @ rotz(theta_z)
    xyz_rot = rotation_matrix @ xyz

    _, phi, theta = cart2sphere(*xyz_rot)

    return StateVector([Elevation(theta), Bearing(phi)])


def az_el_rng(state_vector, pos_map, translation_offset, rotation_offset):
    xyz = state_vector[pos_map, :]

    # Get rotation matrix
    theta_x, theta_y, theta_z = rotation_offset[:, 0]

    rotation_matrix = inv(rotx(theta_x) @ roty(theta_y) @ rotz(theta_z))
    xyz_rot = rotation_matrix @ xyz - translation_offset[pos_map, :]

    phi, theta, rho = cart2az_el_rg(*xyz_rot)

    return StateVector([Azimuth(phi), Elevation(theta), rho])


def assert_inverse_function_vectorised(model, state_vec):
    """Check ``inverse_function`` handles multiple measurements at once.

    Inverting a :class:`~.StateVectors` of measurements must give the same answer, column by
    column, as inverting each measurement individually, and must return a
    :class:`~.StateVectors` rather than a :class:`~.StateVector`.
    """
    # Perturb the states, so the measurements aren't all trivially identical. Generating them
    # through the model keeps them valid, which scaling a measurement directly would not.
    state_vecs = StateVectors([state_vec, state_vec*0.9, state_vec*1.1])
    measurements = model.function(State(state_vecs), noise=False)

    multiple = model.inverse_function(State(measurements))
    assert isinstance(multiple, StateVectors)
    assert not isinstance(multiple, StateVector)
    assert multiple.shape == (model.ndim_state, 3)

    for column, measurement in zip(multiple, measurements):
        single = model.inverse_function(State(measurement))
        # Single measurements must still give a StateVector, not a one column StateVectors
        assert isinstance(single, StateVector)
        assert single.shape == (model.ndim_state, 1)
        assert np.allclose(np.asarray(column, dtype=np.float64),
                           np.asarray(single, dtype=np.float64))


@pytest.mark.parametrize(
    "model_class",
    [LinearGaussian,
     CartesianToElevationBearingRange,
     CartesianToBearingRange,
     Cartesian3DToBearingRange,
     CartesianToElevationBearing,
     Cartesian2DToBearing,
     CartesianToBearingRangeRate,
     CartesianToBearingRangeRate2D,
     CartesianToElevationBearingRangeRate,
     CartesianToElevationRateBearingRateRangeRate]
)
def test_none_covar(model_class):
    with pytest.raises(ValueError, match="Covariance should have ndim of 2: got 0"):
        model_class(ndim_state=0, mapping=[0, 1, 2], noise_covar=None)


@pytest.mark.parametrize(
    "h, ModelClass, state_vec, R , mapping,\
     translation_offset, rotation_offset",
    [
        (   # 1D meas, 2D state
            h1d,
            Cartesian2DToBearing,
            StateVector([[0], [1]]),
            CovarianceMatrix([[0.015]]),
            np.array([0, 1]),
            StateVector([[1], [-1]]),
            StateVector([[0], [0], [1]])

        ),
        (   # 1D meas, 2D state
            h1d,
            Cartesian2DToBearing,
            StateVector([[0], [1]]),
            CovarianceMatrix([[0.015]]),
            np.array([0, 1]),
            None,
            None

        ),
        (   # 2D meas, 2D state
            h2d,
            CartesianToBearingRange,
            StateVector([[0], [1]]),
            CovarianceMatrix([[0.015, 0],
                              [0, 0.1]]),
            np.array([0, 1]),
            StateVector([[1], [-1]]),
            StateVector([[0], [0], [1]])

        ),
        (   # 2D meas, 2D state
            h2d,
            CartesianToBearingRange,
            StateVector([[0], [1]]),
            CovarianceMatrix([[0.015, 0],
                              [0, 0.1]]),
            np.array([0, 1]),
            None,
            None

        ),
        (   # 2D meas, 3D state
            h2d,
            CartesianToBearingRange,
            StateVector([[0], [1], [0]]),
            CovarianceMatrix([[0.015, 0],
                              [0, 0.1]]),
            np.array([0, 1, 2]),
            StateVector([[1], [-1], [0]]),
            StateVector([[0], [0], [1]])

        ),
        (   # 3D meas, 3D state
            h3d,
            CartesianToElevationBearingRange,
            StateVector([[1], [2], [2]]),
            CovarianceMatrix([[0.05, 0, 0],
                              [0, 0.015, 0],
                              [0, 0, 0.1]]),
            np.array([0, 1, 2]),
            StateVector([[0], [0], [0]]),
            StateVector([[.2], [3], [-1]])
        ),
        (   # 3D meas, 3D state
            h3d,
            CartesianToElevationBearingRange,
            StateVector([[1], [2], [2]]),
            CovarianceMatrix([[0.05, 0, 0],
                              [0, 0.015, 0],
                              [0, 0, 0.1]]),
            np.array([0, 1, 2]),
            None,
            None
        ),
        (   # 2D meas, 3D state
            h3d_bearing_range,
            Cartesian3DToBearingRange,
            StateVector([[1], [2], [2]]),
            CovarianceMatrix([[0.015, 0],
                              [0, 0.1]]),
            np.array([0, 1, 2]),
            StateVector([[-1], [0.5], [1]]),
            StateVector([[.2], [3], [-1]])
        ),
        (   # 2D meas, 3D state
            h3d_bearing_range,
            Cartesian3DToBearingRange,
            StateVector([[1], [2], [2]]),
            CovarianceMatrix([[0.015, 0],
                              [0, 0.1]]),
            np.array([0, 1, 2]),
            None,
            None
        ),
        (   # 2D meas, 3D state
            hbearing,
            CartesianToElevationBearing,
            StateVector([[1], [2], [3]]),
            np.array([[0.05, 0],
                      [0, 0.015]]),
            np.array([0, 1, 2]),
            StateVector([[0], [0], [0]]),
            StateVector([[-3], [0], [np.pi/3]])
        ),
        (   # 2D meas, 3D state
            hbearing,
            CartesianToElevationBearing,
            StateVector([[1], [2], [3]]),
            np.array([[0.05, 0],
                      [0, 0.015]]),
            np.array([0, 1, 2]),
            None,
            None
        ),
        (  # 3D meas, 3D state
            az_el_rng,
            CartesianToAzimuthElevationRange,
            StateVector([[10], [2], [3]]),
            np.array([[0.05, 0, 0],
                      [0, 0.015, 0],
                      [0, 0, .8]]),
            np.array([0, 1, 2]),
            StateVector([[1.0], [-0.2], [-10]]),
            StateVector([[0], [0], [0]])
        )
    ],
    ids=["Bearing1", "Bearing2",
         "BearingRange1", "BearingRange2", "BearingRange3",
         "RangeBearingElevation1", "RangeBearingElevation1",
         "BearingSlantRange1", "BearingSlantRange2",
         "BearingsOnly1", "BearingsOnly2", "AzimuthElevationRange"]
)
def test_models(h, ModelClass, state_vec, R,
                mapping, translation_offset, rotation_offset):
    """ Test for the CartesianToBearingRange, CartesianToElevationBearingRange,
     and CartesianToElevationBearing Measurement Models """

    ndim_state = state_vec.size
    state = State(state_vec)

    # Check default translation_offset, rotation_offset and velocity is applied
    model_test = ModelClass(ndim_state=ndim_state,
                            mapping=mapping,
                            noise_covar=R)

    assert len(model_test.translation_offset) == ndim_state
    assert len(model_test.rotation_offset) == 3

    # Create and a measurement model object
    model = ModelClass(ndim_state=ndim_state,
                       mapping=mapping,
                       noise_covar=R,
                       translation_offset=translation_offset,
                       rotation_offset=rotation_offset)

    R_flat = R.flat  # Create flat 1-D array of R
    with pytest.raises(ValueError, match="Covariance should have ndim of 2: got 1"):
        ModelClass(ndim_state=ndim_state,
                   mapping=mapping,
                   noise_covar=R_flat,
                   translation_offset=translation_offset,
                   rotation_offset=rotation_offset)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    eval_m = h(state_vec, mapping, model.translation_offset, model.rotation_offset)
    assert np.array_equal(meas_pred_wo_noise, eval_m)

    # Ensure ```lg.transfer_function()``` returns H
    def fun(x):
        return model.function(x)
    H = compute_jac(fun, state)
    assert np.allclose(H, model.jacobian(state), atol=5e-4, rtol=1e-5)

    # Check Jacobian has proper dimensions
    assert H.shape == (model.ndim_meas, ndim_state)

    # Ensure inverse function returns original
    if isinstance(model, ReversibleModel):
        J = model.inverse_function(State(meas_pred_wo_noise))
        assert np.allclose(J, state_vec)
        assert_inverse_function_vectorised(model, state_vec)

    # Ensure ```lg.covar()``` returns R
    assert np.array_equal(R, model.covar())

    # Ensure model creates noise
    rvs = model.rvs()
    assert rvs.shape == (model.ndim_meas, 1)
    assert isinstance(rvs, StateVector)
    rvs = model.rvs(10)
    assert rvs.shape == (model.ndim_meas, 10)
    assert isinstance(rvs, StateVectors)
    assert not isinstance(rvs, StateVector)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    assert np.array_equal(meas_pred_wo_noise,  h(
        state_vec, mapping, model.translation_offset, model.rotation_offset))

    # Evaluate the likelihood of the predicted measurement, given the state
    # (without noise)
    prob = model.pdf(State(meas_pred_wo_noise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_wo_noise
         - np.array(h(state_vec, mapping, model.translation_offset, model.rotation_offset))
         ).ravel(),
        cov=R)

    # Propagate a state vector through the model
    # (with internal noise)
    meas_pred_w_inoise = model.function(state, noise=True)
    assert not np.array_equal(
        meas_pred_w_inoise,  h(state_vec,
                               mapping,
                               model.translation_offset,
                               model.rotation_offset))

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    prob = model.pdf(State(meas_pred_w_inoise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_w_inoise
         - np.array(h(state_vec, mapping, model.translation_offset, model.rotation_offset))
         ).ravel(),
        cov=R)

    # Propagate a state vector through the model
    # (with external noise)
    noise = model.rvs()
    meas_pred_w_enoise = model.function(state,
                                        noise=noise)
    assert np.allclose(meas_pred_w_enoise,  h(
        state_vec, mapping, model.translation_offset, model.rotation_offset)+noise)

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    prob = model.pdf(State(meas_pred_w_enoise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_w_enoise
         - h(state_vec, model.mapping, model.translation_offset, model.rotation_offset)
         ).ravel(),
        cov=R)


position_measurement_sets = [((0, 1, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0),
                              (0, 0, 1, -1)),
                             ((0, 0, -50, 0.25, 0, 0), (0, 0, 130, -0.25, 0, 0),
                              (0, 0, 180, -0.5)),
                             ((0, 0, 0, 1, 0, 0), (10, 0, 10, 0, 0, 0),
                              (0, -np.pi/4, np.sqrt(200), -1/np.sqrt(2))),
                             ((0, 1, 0, 0, 0, 0), (10, 0, 10, 0, 0, 0),
                              (0, np.pi / 4, np.sqrt(200), -1/np.sqrt(2))),
                             ((0, 1, 0, 1, 0, 0), (10, 0, 10, 0, 0, 0),
                              (0, 0, np.sqrt(200), -np.sqrt(2))),
                             ((0, 1, 0, 0, 0, 0), (10, 0, 0, 0, 10, 0),
                              (np.pi/4, 0, np.sqrt(200), -1/np.sqrt(2))),
                             ((1, 1, 0, 0, 1, 0), (10, 0, 0, 0, 10, 0),
                              (np.pi/4, 0, np.sqrt(81*2), -1/np.sqrt(2))),
                             ((-1, 1, 0, 0, -1, 0), (10, 0, 0, 0, 10, 0),
                              (np.pi/4, 0, np.sqrt(121*2), -1/np.sqrt(2))),
                             ((0, 1, 0, 0, 0, 0.5), (10, 0, 0, 0, 5, 0),
                              (0, 0, np.sqrt(125), -np.sqrt(1.25))),
                             ((0, 1, 0, 0, 0, 0), (10, 0, 0, 0, 5, 0),
                              (np.arctan(0.5), 0, np.sqrt(125), - np.cos(np.arctan(5/10)))),
                             ((0, 1, 0, 0, 0, 1.2), (10, 0, 0, 0, 12, 0),
                              (0, 0, np.sqrt(244), -np.sqrt(2.44))),
                             ((0, 1, 0, 0, 0, 0), (10, 0, 0, 0, 12, 0),
                              (np.arctan(1.2), 0, np.sqrt(244), -np.cos(np.arctan(12/10)))),
                             ((0, 1, 0, 0, 0, 1), (10, 0, 0, 0, 10, 0),
                              (0, 0, np.sqrt(200), -np.sqrt(2))),
                             ((0, 1, 0, 0, 0, 1), (10, 0, 0, 0, 0, 0),
                              (-np.pi/4, 0, 10, -1)),
                             ((0, 1, 0, 0, 0, 0), (10, 0, 0, 0, -10, 0),
                              (-np.pi / 4, 0, np.sqrt(200), -1 / np.sqrt(2))),
                             ((0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 10, 0),
                              (0, 0, 10, -1)),    # original tests up to here
                             ((0, 2, 0, 0, 0, 1), (1, 2, 0, 0, 1, 1),
                              (np.pi/4-np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, -1), (1, 2, 0, 0, 1, -1),
                              (np.pi/4+np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, 1), (1, -2, 0, 0, 1, 1),
                              (np.pi/4+np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, -1), (1, -2, 0, 0, 1, -1),
                              (np.pi/4-np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, 1), (1, 2, 0, 0, -1, 1),
                              (-np.pi/4-np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, -1), (1, 2, 0, 0, -1, -1),
                              (-np.pi/4+np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, 1), (1, -2, 0, 0, -1, 1),
                              (-np.pi/4+np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, -1), (1, -2, 0, 0, -1, -1),
                              (-np.pi/4-np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, 1), (-1, 2, 0, 0, 1, 1),
                              (np.pi/4+np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, -1), (-1, 2, 0, 0, 1, -1),
                              (np.pi/4-np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, 1), (-1, -2, 0, 0, 1, 1),
                              (np.pi/4-np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, -1), (-1, -2, 0, 0, 1, -1),
                              (np.pi/4+np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, 1), (-1, 2, 0, 0, -1, 1),
                              (-np.pi/4+np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, 2, 0, 0, 0, -1), (-1, 2, 0, 0, -1, -1),
                              (-np.pi/4-np.arctan(0.5), np.pi, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, 1), (-1, -2, 0, 0, -1, 1),
                              (-np.pi/4-np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, -2, 0, 0, 0, -1), (-1, -2, 0, 0, -1, -1),
                              (-np.pi/4+np.arctan(0.5), 0, np.sqrt(2), 0)),
                             ((0, 2, 0, 1, 0, 0), (1, 2, 1, 1, 0, 0),
                              (0, np.pi / 4 - np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, -1, 0, 0), (1, 2, 1, -1, 0, 0),
                              (0, np.pi / 4 + np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, 1, 0, 0), (1, -2, 1, 1, 0, 0),
                              (0, -np.pi*3/4 + np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, -1, 0, 0), (1, -2, 1, -1, 0, 0),
                              (0, -np.pi*3/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, 1, 0, 0), (1, 2, -1, 1, 0, 0),
                              (0, -np.pi/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, -1, 0, 0), (1, 2, -1, -1, 0, 0),
                              (0, -np.pi/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, 1, 0, 0), (1, -2, -1, 1, 0, 0),
                              (0, np.pi*3/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, -1, 0, 0), (1, -2, -1, -1, 0, 0),
                              (0, np.pi*3/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, 1, 0, 0), (-1, 2, 1, 1, 0, 0),
                              (0, np.pi*3/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, -1, 0, 0), (-1, 2, 1, -1, 0, 0),
                              (0, np.pi*3/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, 1, 0, 0), (-1, -2, 1, 1, 0, 0),
                              (0, -np.pi/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, -1, 0, 0), (-1, -2, 1, -1, 0, 0),
                              (0, -np.pi/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, 1, 0, 0), (-1, 2, -1, 1, 0, 0),
                              (0, -np.pi*3/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, 2, 0, -1, 0, 0), (-1, 2, -1, -1, 0, 0),
                              (0, -np.pi*3/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, 1, 0, 0), (-1, -2, -1, 1, 0, 0),
                              (0, np.pi/4+np.arctan(0.5), np.sqrt(2), 0)),
                             ((0, -2, 0, -1, 0, 0), (-1, -2, -1, -1, 0, 0),
                              (0, np.pi/4-np.arctan(0.5), np.sqrt(2), 0)),
                             ((1, -1, 0, 1, 0, 1), (0, -1, 0, 1, 0, 1),
                              (-np.arccos((np.sqrt((np.cos(np.arctan(1/np.sqrt(2)))**2)+1)) /
                                          np.sqrt(2)),
                               np.pi/2-np.arctan(np.cos(np.arctan(1/np.sqrt(2)))), 1, 0)),
                             ((0, 1, 0, 1, 0, 1), (1, 1, 0, 1, 0, 1),
                              (-np.arccos((np.sqrt((np.cos(np.arctan(1/np.sqrt(2)))**2)+1)) /
                                          np.sqrt(2)),
                               -(np.pi/2-np.arctan(np.cos(np.arctan(1/np.sqrt(2))))), 1, 0)),
                             ((0, 1, 0, 0, 0, 0), (1, 1, 1, 0, 1, 0),
                              (np.arctan(1/np.sqrt(2)), np.pi/4, np.sqrt(3), 0))
                             ]


@pytest.mark.parametrize('sensor_state, target_state, expected_measurement',
                         position_measurement_sets)
@pytest.mark.parametrize('model_class, measure_mapping, use_velocity',
                         [(CartesianToElevationBearing, [0, 1], False),
                          (CartesianToElevationBearingRange, [0, 1, 2], False),
                          (CartesianToElevationBearingRangeRate, [0, 1, 2, 3], True)])
def test_model_predictions(sensor_state, target_state, expected_measurement, model_class,
                           measure_mapping, use_velocity):
    sensor_state = StateVector(sensor_state)
    target_state = State(StateVector(target_state), timestamp=None)
    expected_measurement = StateVector([Elevation(expected_measurement[0]),
                                        Bearing(expected_measurement[1]),
                                        expected_measurement[2],  # range
                                        expected_measurement[3]])  # range rate
    pos_mapping = [0, 2, 4]
    vel_mapping = [1, 3, 5]
    sensor_velocity = sensor_state[vel_mapping]
    _, bearing, elevation = cart2sphere(*sensor_velocity)
    orientation = StateVector([0, elevation, bearing])
    model = model_class(ndim_state=6,
                        translation_offset=sensor_state[pos_mapping],
                        rotation_offset=orientation,
                        mapping=pos_mapping,
                        noise_covar=np.eye(len(expected_measurement)))
    if use_velocity:
        model.velocity = sensor_velocity
    actual_measurement = model.function(target_state, noise=False)
    assert np.allclose(actual_measurement, expected_measurement[measure_mapping])


def test_angle_pdf():
    model = CartesianToBearingRange(ndim_state=2,
                                    mapping=(0, 1),
                                    noise_covar=np.diag([np.radians(10), 2]))

    # Around 0 degrees
    measurement = State(StateVector([[Bearing(np.radians(1.))], [10.]]))
    x, y = pol2cart(10, np.radians(-1))
    state = State(StateVector([[x], [y]]))
    reference_probability = model.pdf(measurement, state)

    # Check same result around 90 degrees
    measurement.state_vector[0, 0] += np.radians(90)
    x, y = pol2cart(10, np.radians(89))
    state = State(StateVector([[x], [y]]))
    assert approx(reference_probability) == model.pdf(measurement, state)

    # Check same result around 180 degrees
    measurement.state_vector[0, 0] += np.radians(90)
    x, y = pol2cart(10, np.radians(179))
    state = State(StateVector([[x], [y]]))
    assert approx(reference_probability) == model.pdf(measurement, state)


def h2d_rr(state_vector, pos_map, vel_map, translation_offset, rotation_offset, velocity):

    xyz = StateVector([[state_vector[pos_map[0], 0] - translation_offset[0, 0]],
                      [state_vector[pos_map[1], 0] - translation_offset[1, 0]],
                      [0]])

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, _ = cart2sphere(*xyz_rot)

    # Calculate range rate extension
    # Determine the net velocity component in the engagement
    xyz_vel = np.array([[state_vector[vel_map[0], 0] - velocity[0, 0]],
                        [state_vector[vel_map[1], 0] - velocity[1, 0]],
                        [0]])

    # Use polar to calculate range rate
    rr = np.dot(xyz[:, 0], xyz_vel[:, 0]) / np.linalg.norm(xyz)

    return StateVector([Bearing(phi), rho, rr])


def h3d_rr(state_vector, pos_map, vel_map, translation_offset, rotation_offset, velocity):

    xyz = state_vector[pos_map, :] - translation_offset

    # Get rotation matrix
    theta_x, theta_y, theta_z = - rotation_offset[:, 0]

    rotation_matrix = rotz(theta_z) @ roty(theta_y) @ rotx(theta_x)
    xyz_rot = rotation_matrix @ xyz

    rho, phi, theta = cart2sphere(*xyz_rot)

    # Calculate range rate extension
    # Determine the net velocity component in the engagement
    xyz_vel = np.array([[state_vector[vel_map[0], 0] - velocity[0, 0]],
                        [state_vector[vel_map[1], 0] - velocity[1, 0]],
                        [state_vector[vel_map[2], 0] - velocity[2, 0]]])

    # Use polar to calculate range rate
    rr = np.dot(xyz[:, 0], xyz_vel[:, 0]) / np.linalg.norm(xyz)

    return StateVector([Elevation(theta), Bearing(phi), rho, rr])


@pytest.mark.parametrize(
    "h, modelclass, state_vec, ndim_state, pos_mapping, vel_mapping,\
    noise_covar, position, orientation",
    [
        (   # rrRB_1. 3D meas, 6D state
            h2d_rr,  # h
            CartesianToBearingRangeRate,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0],
                              [0, 0.015, 0],
                              [0, 0, 10]]),  # noise_covar
            StateVector([[1], [-1], [0]]),  # position (translation offset)
            StateVector([[0], [0], [1]])  # orientation (rotation offset)
        ),
        (   # rrRB_2. 3D meas, 6D state
            h2d_rr,  # h
            CartesianToBearingRangeRate,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0],
                              [0, 0.015, 0],
                              [0, 0, 10]]),  # noise_covar
            None,  # position (translation offset)
            None  # orientation (rotation offset)
        ),
        (
            h2d_rr,  # h
            CartesianToBearingRangeRate2D,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2]),  # pos_mapping
            np.array([1, 3]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0],
                              [0, 0.015, 0],
                              [0, 0, 10]]),  # noise_covar
            StateVector([[1], [-1]]),  # position (translation offset)
            StateVector([[0], [0], [0]])  # orientation (rotation offset)
        ),
        (   # rrRBE_1, 4D meas, 6D state
            h3d_rr,  # h
            CartesianToElevationBearingRangeRate,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0, 0],
                              [0, 0.05, 0, 0],
                              [0, 0, 0.015, 0],
                              [0, 0, 0, 10]]),  # noise_covar
            StateVector([[100], [0], [0]]),  # position (translation offset)
            StateVector([[0], [0], [0]])  # orientation (rotation offset)
        ),
        (   # rrRBE_2. 4D meas, 6D state
            h3d_rr,  # h
            CartesianToElevationBearingRangeRate,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0, 0],
                              [0, 0.05, 0, 0],
                              [0, 0, 0.015, 0],
                              [0, 0, 0, 10]]),  # noise_covar
            None,  # position (translation offset)
            None  # orientation (rotation offset)
        ),
        (   # rrRBE_3. 4D meas, 6D state. Changed orientation compared to rrRBE_2.
            h3d_rr,  # h
            CartesianToElevationBearingRangeRate,  # ModelClass
            StateVector([[200.], [10.], [0.], [0.], [0.], [0.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0, 0],
                              [0, 0.05, 0, 0],
                              [0, 0, 0.015, 0],
                              [0, 0, 0, 10]]),  # noise_covar
            None,  # position (translation offset)
            StateVector([[0], [0], [np.pi / 2]])  # orientation (rotation offset)
        ),
        (   # rrRBE_4. 4D meas, 6D state. Range rate not alligned with any axis
            h3d_rr,  # h
            CartesianToElevationBearingRangeRate,  # ModelClass
            StateVector([[300.], [30.], [200.], [20.], [10.], [1.]]),  # state_vec
            6,  # ndim_state
            np.array([0, 2, 4]),  # pos_mapping
            np.array([1, 3, 5]),  # vel_mapping
            CovarianceMatrix([[0.05, 0, 0, 0],
                              [0, 0.05, 0, 0],
                              [0, 0, 0.015, 0],
                              [0, 0, 0, 10]]),  # noise_covar
            StateVector([[0], [0], [0]]),  # position (translation offset)
            StateVector([[0], [0], [np.pi / 2]])  # orientation (rotation offset), Facing North
        )
    ],
    ids=["rrRB_1", "rrRB_2", "rrRB2D_1", "rrRBE_1", "rrRBE_2", "rrRBE_3", "rrRBE_4"]
)
def test_rangeratemodels(h, modelclass, state_vec, ndim_state, pos_mapping, vel_mapping,
                         noise_covar, position, orientation):
    """ Test for the CartesianToBearingRangeRate and
    CartesianToElevationBearingRangeRate Measurement Models """

    state = State(state_vec)

    # Check default translation_offset, rotation_offset and velocity is applied
    model_test = modelclass(ndim_state=ndim_state,
                            mapping=pos_mapping,
                            velocity_mapping=vel_mapping,
                            noise_covar=noise_covar)

    assert len(model_test.translation_offset) == len(pos_mapping)
    assert len(model_test.rotation_offset) == 3
    assert len(model_test.velocity) == len(vel_mapping)

    # Create and a measurement model object
    model = modelclass(ndim_state=ndim_state,
                       mapping=pos_mapping,
                       velocity_mapping=vel_mapping,
                       noise_covar=noise_covar,
                       translation_offset=position,
                       rotation_offset=orientation)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    eval_m = h(state_vec,
               model.mapping,
               model.velocity_mapping,
               model.translation_offset,
               model.rotation_offset,
               model.velocity)
    assert np.array_equal(meas_pred_wo_noise, eval_m)

    # Ensure ```lg.transfer_function()``` returns H
    def fun(x):
        return model.function(x)

    H = compute_jac(fun, state)
    assert np.allclose(H, model.jacobian(state), atol=5e-4, rtol=1e-5)

    # Check Jacobian has proper dimensions
    assert H.shape == (model.ndim_meas, ndim_state)

    # Ensure inverse function returns original
    if isinstance(model, ReversibleModel):
        J = model.inverse_function(State(meas_pred_wo_noise))
        assert np.allclose(J, state_vec)
        assert_inverse_function_vectorised(model, state_vec)

    # Ensure ```lg.covar()``` returns R
    assert np.array_equal(noise_covar, model.covar())

    # Ensure model creates noise
    rvs = model.rvs()
    assert rvs.shape == (model.ndim_meas, 1)
    assert isinstance(rvs, StateVector)
    rvs = model.rvs(10)
    assert rvs.shape == (model.ndim_meas, 10)
    assert isinstance(rvs, StateVectors)
    # StateVector is subclass of Matrix, so need to check explicitly.
    assert not isinstance(rvs, StateVector)

    # Project a state through the model (without noise)
    meas_pred_wo_noise = model.function(state)
    assert np.array_equal(meas_pred_wo_noise, h(state_vec,
                                                model.mapping,
                                                model.velocity_mapping,
                                                model.translation_offset,
                                                model.rotation_offset,
                                                model.velocity))

    # Evaluate the likelihood of the predicted measurement, given the state
    # (without noise)
    prob = model.pdf(State(meas_pred_wo_noise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_wo_noise
         - h(state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
             model.rotation_offset, model.velocity)
         ).ravel(),
        cov=noise_covar)

    # Propagate a state vector through the model
    # (with internal noise)
    meas_pred_w_inoise = model.function(state, noise=True)
    assert not np.array_equal(
        meas_pred_w_inoise, h(state_vec,
                              model.mapping,
                              model.velocity_mapping,
                              model.translation_offset,
                              model.rotation_offset,
                              model.velocity))

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    prob = model.pdf(State(meas_pred_w_inoise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_w_inoise
         - h(state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
             model.rotation_offset, model.velocity)
         ).ravel(),
        cov=noise_covar)

    # Propagate a state vector through the model (with external noise)
    noise = model.rvs()
    meas_pred_w_enoise = model.function(state,
                                        noise=noise)
    assert np.allclose(meas_pred_w_enoise, h(state_vec,
                                             model.mapping,
                                             model.velocity_mapping,
                                             model.translation_offset,
                                             model.rotation_offset,
                                             model.velocity) + noise)

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    prob = model.pdf(State(meas_pred_w_enoise), state)
    assert approx(prob) == multivariate_normal.pdf(
        (meas_pred_w_enoise
         - h(state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
             model.rotation_offset, model.velocity)
         ).ravel(),
        cov=noise_covar)


@pytest.mark.parametrize(
    "h, modelclass, state_vec, ndim_state, pos_mapping, vel_mapping,\
    noise_covar, position, orientation",
    [
        (   # 3D meas, 6D state
                h2d_rr,  # h
                CartesianToBearingRangeRate,  # ModelClass
                StateVectors([[200., 200.], [10., 10.], [0., 0.],
                              [0., 0.], [0., 0.], [0., 0.]]),  # state_vec
                6,  # ndim_state
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                CovarianceMatrix([[0.05, 0, 0],
                                  [0, 0.015, 0],
                                  [0, 0, 10]]),  # noise_covar
                StateVector([[1], [-1], [0]]),  # position (translation offset)
                StateVector([[0], [0], [1]])  # orientation (rotation offset)
        ),
        (   # 3D meas, 6D state
                h2d_rr,  # h
                CartesianToBearingRangeRate,  # ModelClass
                StateVectors([[200., 200.], [10., 10.], [0., 0.],
                              [0., 0.], [0., 0.], [0., 0.]]),  # state_vec
                6,  # ndim_state
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                CovarianceMatrix([[0.05, 0, 0],
                                  [0, 0.015, 0],
                                  [0, 0, 10]]),  # noise_covar
                None,  # position (translation offset)
                None  # orientation (rotation offset)
        ),
        (
                h2d_rr,  # h
                CartesianToBearingRangeRate2D,  # ModelClass
                StateVectors([[200., 200.], [10., 10.], [0., 0.],
                              [0., 0.], [0., 0.], [0., 0.]]),  # state_vec
                6,  # ndim_state
                np.array([0, 2]),  # pos_mapping
                np.array([1, 3]),  # vel_mapping
                CovarianceMatrix([[0.05, 0, 0],
                                  [0, 0.015, 0],
                                  [0, 0, 10]]),  # noise_covar
                StateVector([[1], [-1]]),  # position (translation offset)
                StateVector([[0], [0], [0]])  # orientation (rotation offset)
        ),
        (   # 4D meas, 6D state
                h3d_rr,  # h
                CartesianToElevationBearingRangeRate,  # ModelClass
                StateVectors([[200., 200.], [10., 10.], [0., 0.],
                              [0., 0.], [0., 0.], [0., 0.]]),  # state_vec
                6,  # ndim_state
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                CovarianceMatrix([[0.05, 0, 0, 0],
                                  [0, 0.05, 0, 0],
                                  [0, 0, 0.015, 0],
                                  [0, 0, 0, 10]]),  # noise_covar
                StateVector([[100], [0], [0]]),  # position (translation offset)
                StateVector([[0], [0], [0]])  # orientation (rotation offset)
        ),
        (   # 4D meas, 6D state
                h3d_rr,  # h
                CartesianToElevationBearingRangeRate,  # ModelClass
                StateVectors([[200., 200.], [10., 10.], [0., 0.],
                              [0., 0.], [0., 0.], [0., 0.]]),  # state_vec
                6,  # ndim_state
                np.array([0, 2, 4]),  # pos_mapping
                np.array([1, 3, 5]),  # vel_mapping
                CovarianceMatrix([[0.05, 0, 0, 0],
                                  [0, 0.05, 0, 0],
                                  [0, 0, 0.015, 0],
                                  [0, 0, 0, 10]]),  # noise_covar
                None,  # position (translation offset)
                None  # orientation (rotation offset)
        )
    ],
    ids=["rrRB_1", "rrRB_2", "rrRB2D_1", "rrRBE_1", "rrRBE_2"]
)
def test_rangeratemodels_with_particles(h, modelclass, state_vec, ndim_state, pos_mapping,
                                        vel_mapping, noise_covar, position, orientation):
    """ Test for the CartesianToBearingRangeRate and
    CartesianToElevationBearingRangeRate Measurement Models """

    nparticles = state_vec.shape[1]
    single_state_vec = StateVector([[state_vec[0, 0]],
                                    [state_vec[1, 0]],
                                    [state_vec[2, 0]],
                                    [state_vec[3, 0]],
                                    [state_vec[4, 0]],
                                    [state_vec[5, 0]]
                                    ])

    state = ParticleState(state_vec, weight=[1/nparticles] * nparticles)

    # Check default translation_offset, rotation_offset and velocity is applied
    model_test = modelclass(ndim_state=ndim_state,
                            mapping=pos_mapping,
                            velocity_mapping=vel_mapping,
                            noise_covar=noise_covar)

    assert len(model_test.translation_offset) == len(pos_mapping)
    assert len(model_test.rotation_offset) == 3
    assert len(model_test.velocity) == len(vel_mapping)

    # Create and a measurement model object
    model = modelclass(ndim_state=ndim_state,
                       mapping=pos_mapping,
                       velocity_mapping=vel_mapping,
                       noise_covar=noise_covar,
                       translation_offset=position,
                       rotation_offset=orientation)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    ndim_meas = np.shape(meas_pred_wo_noise)[0]
    eval_m = h(single_state_vec,
               model.mapping,
               model.velocity_mapping,
               model.translation_offset,
               model.rotation_offset,
               model.velocity)
    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert np.array_equal(meas_pred_wo_noise[dimension][particle],
                                  np.atleast_1d(eval_m)[dimension])

    # TODO would be nice if the inverse function worked
    # Ensure inverse function returns original
    #  if isinstance(model, ReversibleModel):
    #    J = model.inverse_function(State(meas_pred_wo_noise))
    #    assert np.allclose(J, state_vec)

    # Ensure ```lg.covar()``` returns R
    assert np.array_equal(noise_covar, model.covar())

    # Ensure model creates noise
    rvs = model.rvs()
    assert rvs.shape == (model.ndim_meas, 1)
    assert isinstance(rvs, StateVector)
    rvs = model.rvs(10)
    assert rvs.shape == (model.ndim_meas, 10)
    assert isinstance(rvs, StateVectors)
    # StateVector is subclass of Matrix, so need to check explicitly.
    assert not isinstance(rvs, StateVector)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    test_meas = h(single_state_vec,
                  model.mapping,
                  model.velocity_mapping,
                  model.translation_offset,
                  model.rotation_offset,
                  model.velocity)

    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert np.array_equal(meas_pred_wo_noise[dimension][particle],
                                  np.atleast_1d(test_meas)[dimension])

    # Evaluate the likelihood of the predicted measurement, given the state
    # (without noise)
    # PDF function only takes one measurement, so drop the others here.
    measurement = StateVector(meas_pred_wo_noise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement
             - h(single_state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
                 model.rotation_offset, model.velocity)
             ).T,
            cov=noise_covar)

    # Propagate a state vector through the model
    # (with internal noise)
    meas_pred_w_inoise = model.function(state, noise=True)
    test_meas = h(single_state_vec,
                  model.mapping,
                  model.velocity_mapping,
                  model.translation_offset,
                  model.rotation_offset,
                  model.velocity)

    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert not np.array_equal(meas_pred_w_inoise[dimension][particle],
                                      np.atleast_1d(test_meas)[dimension])

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    measurement = StateVector(meas_pred_w_inoise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement
             - h(single_state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
                 model.rotation_offset, model.velocity)
             ).T,
            cov=noise_covar)

    # Propagate a state vector through the model (with external noise)
    noise = model.rvs()
    meas_pred_w_enoise = model.function(state,
                                        noise=noise)
    test_meas = h(single_state_vec,
                  model.mapping,
                  model.velocity_mapping,
                  model.translation_offset,
                  model.rotation_offset,
                  model.velocity) + noise
    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert approx(meas_pred_w_enoise[dimension][particle]) == \
                np.atleast_1d(test_meas)[dimension]

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    measurement = StateVector(meas_pred_w_enoise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement
             - h(single_state_vec, model.mapping, model.velocity_mapping, model.translation_offset,
                 model.rotation_offset, model.velocity)
             ).T,
            cov=noise_covar)


def test_rangeratemodel_analytic_jacobian():
    """Test the analytic Jacobian of CartesianToElevationBearingRangeRate.

    """
    noise_covar = np.zeros((4, 4))
    mapping = np.array([0, 2, 4])
    velocity_mapping = np.array([1, 3, 5])
    measure_model1 = CartesianToElevationBearingRangeRate(
        ndim_state=6, mapping=mapping, velocity_mapping=velocity_mapping,
        noise_covar=noise_covar)

    measure_model2 = CartesianToElevationBearingRangeRate(
        ndim_state=6, mapping=mapping, velocity_mapping=velocity_mapping,
        noise_covar=noise_covar,
        translation_offset=[[-30], [50], [14]],
        rotation_offset=np.array([[-0.4], [-0.5], [-0.2]]))

    measure_model3 = CartesianToElevationBearingRangeRate(
        ndim_state=6, mapping=mapping, velocity_mapping=velocity_mapping,
        noise_covar=noise_covar,
        translation_offset=[[-330], [-350], [-104]],
        rotation_offset=np.array([[0.1], [0.25], [0.75]]))

    for state in [State(StateVectors([[1], [2], [3], [4], [5], [6]])),
                  State(StateVectors([[-20], [2], [3.46], [4], [-28], [22]])),
                  State(StateVectors([[100], [46], [-3.5], [-184], [45], [11]])),
                  State(StateVectors([[31.02], [2.156], [-13], [4], [-5], [6]])),
                  State(StateVectors([[142], [-23], [43], [-1.4], [33.5], [2.6]]))]:

        for measure_model in [measure_model1, measure_model2, measure_model3]:
            # Calculate numerically
            jac0 = compute_jac(measure_model.function, state)

            # Calculate using the analytic expression
            jac = measure_model.jacobian(state)

            # Not going to be exact since jac0 is an approximation
            assert np.allclose(jac, jac0, atol=5e-4, rtol=1e-5)


def test_inverse_function():
    measure_model = CartesianToElevationBearingRangeRate(
        ndim_state=6,
        mapping=np.array([0, 2, 4]),
        velocity_mapping=np.array([1, 3, 5]),
        noise_covar=np.array([[0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

    measured_state = State(StateVector([np.pi / 18, np.pi / 18, 10e3, 100.0]))

    inv_measure_state = measure_model.inverse_function(measured_state)

    assert approx(inv_measure_state[0], 0.02) == 9698.46
    assert approx(inv_measure_state[1], 0.02) == 96.98
    assert approx(inv_measure_state[2], 0.02) == 1710.1
    assert approx(inv_measure_state[3], 0.02) == 17.10
    assert approx(inv_measure_state[4], 0.02) == 1736.48
    assert approx(inv_measure_state[5], 0.02) == 17.36

    # Same measurement repeated should give the same answer in every column
    measured_states = State(StateVectors([measured_state.state_vector]*3))

    inv_measure_states = measure_model.inverse_function(measured_states)

    assert isinstance(inv_measure_states, StateVectors)
    assert inv_measure_states.shape == (6, 3)
    for column in inv_measure_states:
        assert np.allclose(np.asarray(column, dtype=np.float64),
                           np.asarray(inv_measure_state, dtype=np.float64))


def test_binning():
    real_state = State(state_vector=StateVector([10e3, 100., 10e3, 100., 10e3, 100.]))

    measurement_model = RangeRangeRateBinning(range_res=10,
                                              range_rate_res=5,
                                              ndim_state=6,
                                              mapping=[0, 2, 4],
                                              velocity_mapping=[1, 3, 5],
                                              noise_covar=np.diag([np.pi/18,
                                                                   np.pi/18,
                                                                   100,
                                                                   10]))

    measured = measurement_model.function(real_state, noise=True)
    assert ((measured[2, 0]-measurement_model.range_res/2) /
            measurement_model.range_res).is_integer()
    assert ((measured[3, 0]-measurement_model.range_rate_res/2) /
            measurement_model.range_rate_res).is_integer()


def test_binning_pdf():
    real_state = State(state_vector=StateVector([10e3, 100., 10e3, 100., 10e3, 100.]))

    measurement_model = RangeRangeRateBinning(range_res=10,
                                              range_rate_res=5,
                                              ndim_state=6,
                                              mapping=[0, 2, 4],
                                              velocity_mapping=[1, 3, 5],
                                              noise_covar=np.diag([np.pi/18,
                                                                   np.pi/18,
                                                                   100,
                                                                   10]))

    measured = measurement_model.function(real_state, noise=True)
    pdf = measurement_model.pdf(State(measured), real_state)
    logpdf = measurement_model.logpdf(State(measured), real_state)
    assert pdf != 0
    assert np.log(pdf) == pytest.approx(logpdf)
    not_measured = measured.copy()
    not_measured[2, 0] = not_measured[2, 0] + 0.5*measurement_model.range_res
    pdf = measurement_model.pdf(State(not_measured), real_state)
    assert pdf == 0
    not_measured = measured.copy()
    not_measured[3, 0] = not_measured[3, 0] + 0.5*measurement_model.range_rate_res
    pdf = measurement_model.pdf(State(not_measured), real_state)
    assert pdf == 0


def test_binning_integral():

    mean = 33.33333
    a = 40
    b = 30
    cov = 10
    expected_integral = 0.8365720412132509
    assert approx(RangeRangeRateBinning._gaussian_integral(a, b, mean, cov), 0.02) == \
           expected_integral

    bin_sizes = 10
    state_vector1 = 35
    expected_pdf = 0.08365720412132509
    assert (approx(RangeRangeRateBinning._binned_pdf(state_vector1, mean, bin_sizes, cov)) ==
            expected_pdf)


@pytest.mark.parametrize('sensor_state, target_state, expected_measurement',
                         position_measurement_sets)
def test_noiseless_binning_predictions(sensor_state, target_state, expected_measurement):
    sensor_state = StateVector(sensor_state)
    target_state = State(StateVector(target_state), timestamp=None)
    expected_measurement = StateVector([Elevation(expected_measurement[0]),
                                        Bearing(expected_measurement[1]),
                                        expected_measurement[2],  # range
                                        expected_measurement[3]])  # range rate
    pos_mapping = [0, 2, 4]
    vel_mapping = [1, 3, 5]
    sensor_velocity = sensor_state[vel_mapping]
    _, bearing, elevation = cart2sphere(*sensor_velocity)
    orientation = StateVector([0, elevation, bearing])
    model = RangeRangeRateBinning(
        range_res=3,
        range_rate_res=1,
        ndim_state=6,
        mapping=pos_mapping,
        velocity_mapping=vel_mapping,
        noise_covar=np.diag([0., 0., 0., 0.]),
        translation_offset=sensor_state[pos_mapping],
        rotation_offset=orientation,
        velocity=sensor_velocity)
    actual_measurement = model.function(target_state, noise=False)
    measure_mapping = [0, 1, 2, 3]
    assert np.allclose(actual_measurement, expected_measurement[measure_mapping])


def test_compare_rrrb_to_ctebrr():
    model = RangeRangeRateBinning(
        range_res=0.00001,
        range_rate_res=0.00001,
        ndim_state=6,
        mapping=[0, 2, 4],
        velocity_mapping=[1, 3, 5],
        noise_covar=np.diag([1., 1., 1., 1.]))

    state = State([50.000005, 50.000005,
                   0., 0.,
                   0., 0.])
    out = model.function(state)
    act_pdf = model.pdf(State(out), state)

    compare_model = CartesianToElevationBearingRangeRate(
        ndim_state=6,
        mapping=[0, 2, 4],
        noise_covar=np.diag([1, 1, 1, 1]))

    out = compare_model.function(state, noise=False)
    exp_pdf = compare_model.pdf(State(out), state)
    assert np.isclose(float(act_pdf), float(exp_pdf))


def test_calc_pdf():
    real_state = State(state_vector=StateVector([10033.33333, 133.33333,
                                                 0., 0.,
                                                 0., 0.]))

    measurement_model = RangeRangeRateBinning(range_res=10,
                                              range_rate_res=10,
                                              ndim_state=6,
                                              mapping=[0, 2, 4],
                                              velocity_mapping=[1, 3, 5],
                                              noise_covar=np.diag([1., 1., 10., 10.]))

    act_pdf = measurement_model.pdf(State([0., 0., 10035.0, 135.0]), real_state)

    exp_pdf = 1/(2*np.pi)*0.08365720412132509**2

    assert np.isclose(float(act_pdf), float(exp_pdf))


@pytest.mark.parametrize(
    "h, ModelClass, state_vec, R , mapping,\
     translation_offset, rotation_offset",
    [
        (   # 1D meas, 2D state
                h1d,
                Cartesian2DToBearing,
                StateVectors([[0, 0], [1, 1]]),
                CovarianceMatrix([[0.015]]),
                np.array([0, 1]),
                StateVector([[1], [-1]]),
                StateVector([[0], [0], [1]])

        ),
        (   # 1D meas, 2D state
                h1d,
                Cartesian2DToBearing,
                StateVectors([[0, 0], [1, 1]]),
                CovarianceMatrix([[0.015]]),
                np.array([0, 1]),
                None,
                None

        ),
        (   # 2D meas, 2D state
                h2d,
                CartesianToBearingRange,
                StateVectors([[0, 0], [1, 1]]),
                CovarianceMatrix([[0.015, 0],
                                  [0, 0.1]]),
                np.array([0, 1]),
                StateVector([[1], [-1]]),
                StateVector([[0], [0], [1]])

        ),
        (   # 2D meas, 2D state
                h2d,
                CartesianToBearingRange,
                StateVectors([[0, 0], [1, 1]]),
                CovarianceMatrix([[0.015, 0],
                                  [0, 0.1]]),
                np.array([0, 1]),
                None,
                None

        ),
        (   # 3D meas, 3D state
                h3d,
                CartesianToElevationBearingRange,
                StateVectors([[1, 1], [2, 2], [2, 2]]),
                CovarianceMatrix([[0.05, 0, 0],
                                  [0, 0.015, 0],
                                  [0, 0, 0.1]]),
                np.array([0, 1, 2]),
                StateVector([[0], [0], [0]]),
                StateVector([[.2], [3], [-1]])
        ),
        (   # 3D meas, 3D state
                h3d,
                CartesianToElevationBearingRange,
                StateVectors([[1, 1], [2, 2], [2, 2]]),
                CovarianceMatrix([[0.05, 0, 0],
                                  [0, 0.015, 0],
                                  [0, 0, 0.1]]),
                np.array([0, 1, 2]),
                None,
                None
        ),
        (   # 2D meas, 3D state
                h3d_bearing_range,
                Cartesian3DToBearingRange,
                StateVectors([[1, 1], [2, 2], [2, 2]]),
                CovarianceMatrix([[0.015, 0],
                                  [0, 0.1]]),
                np.array([0, 1, 2]),
                StateVector([[-1], [0.5], [1]]),
                StateVector([[.2], [3], [-1]])
        ),
        (   # 2D meas, 3D state
                hbearing,
                CartesianToElevationBearing,
                StateVectors([[1, 1], [2, 2], [3, 3]]),
                np.array([[0.05, 0],
                          [0, 0.015]]),
                np.array([0, 1, 2]),
                StateVector([[0], [0], [0]]),
                StateVector([[-3], [0], [np.pi/3]])
        ),
        (   # 2D meas, 3D state
                hbearing,
                CartesianToElevationBearing,
                StateVectors([[1, 1], [2, 2], [3, 3]]),
                np.array([[0.05, 0],
                          [0, 0.015]]),
                np.array([0, 1, 2]),
                None,
                None
        )
    ],
    ids=["Bearing1", "Bearing2",
         "BearingElevation1", "BearingElevation2",
         "RangeBearingElevation1", "RangeBearingElevation1",
         "BearingSlantRange1",
         "BearingsOnly1", "BearingsOnly2"]
)
def test_models_with_particles(h, ModelClass, state_vec, R,
                               mapping, translation_offset, rotation_offset):
    """ Test for the CartesianToBearingRange, CartesianToElevationBearingRange,
     and CartesianToElevationBearing Measurement Models using the Particles state.

     The method for testing is to repeat the same particle state and check that each
     of these 'particles' behaves the same as a single particle.
     """

    ndim_state, nparticles = state_vec.shape
    if ndim_state == 2:
        single_state_vec = StateVector([[state_vec[0, 0]], [state_vec[1, 0]]])
    else:  # ndim_state == 3
        single_state_vec = StateVector([[state_vec[0, 0]],
                                        [state_vec[1, 0]],
                                        [state_vec[2, 0]]
                                        ])

    state = ParticleState(state_vector=state_vec, weight=[1/nparticles] * nparticles)

    # Check default translation_offset, rotation_offset and velocity is applied
    model_test = ModelClass(ndim_state=ndim_state,
                            mapping=mapping,
                            noise_covar=R)

    assert len(model_test.translation_offset) == ndim_state
    # assert len(model_test.rotation_offset) == 3

    # Create and a measurement model object
    model = ModelClass(ndim_state=ndim_state,
                       mapping=mapping,
                       noise_covar=R,
                       translation_offset=translation_offset,
                       rotation_offset=rotation_offset)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    eval_m = h(single_state_vec, mapping, model.translation_offset, model.rotation_offset)
    ndim_meas = np.shape(meas_pred_wo_noise)[0]
    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert approx(meas_pred_wo_noise[dimension][particle]) == eval_m[dimension]

    # Ensure inverse function returns original
    # TODO Would be nice if this worked
    # if isinstance(model, ReversibleModel):
    #     J = model.inverse_function(State(meas_pred_wo_noise))
    #     assert np.allclose(J, state_vec)

    # Ensure ```lg.covar()``` returns R
    assert np.array_equal(R, model.covar())

    # Ensure model creates noise
    rvs = model.rvs()
    assert rvs.shape == (model.ndim_meas, 1)
    assert isinstance(rvs, StateVector)
    rvs = model.rvs(10)
    assert rvs.shape == (model.ndim_meas, 10)
    assert isinstance(rvs, StateVectors)
    assert not isinstance(rvs, StateVector)

    # Project a state through the model
    # (without noise)
    meas_pred_wo_noise = model.function(state)
    test_meas = h(single_state_vec, mapping, model.translation_offset, model.rotation_offset)
    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert approx(meas_pred_wo_noise[dimension][particle]) == test_meas[dimension]

    # Evaluate the likelihood of the predicted measurement, given the state
    # (without noise)
    # PDF function only takes one measurement, so we drop the second measurement here.
    measurement = StateVector(meas_pred_wo_noise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement -
             np.array(h(single_state_vec,
                        mapping, model.translation_offset,
                        model.rotation_offset)
                      )
             ).T,
            cov=R)

    # Propagate a state vector through the model
    # (with internal noise)
    meas_pred_w_inoise = model.function(state, noise=True)
    test_meas = h(single_state_vec,
                  mapping,
                  model.translation_offset,
                  model.rotation_offset)

    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert not approx(meas_pred_w_inoise[dimension][particle]) == test_meas[dimension]

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    measurement = StateVector(meas_pred_w_inoise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement
             - np.array(h(single_state_vec,
                          mapping,
                          model.translation_offset,
                          model.rotation_offset)
                        )
             ).T,
            cov=R)

    # Propagate a state vector through the model
    # (with external noise)
    noise = model.rvs()
    meas_pred_w_enoise = model.function(state, noise=noise)
    test_meas = h(single_state_vec,
                  mapping,
                  model.translation_offset,
                  model.rotation_offset) + noise

    for particle in range(nparticles):
        for dimension in range(ndim_meas):
            assert approx(meas_pred_w_enoise[dimension][particle]) == test_meas[dimension]

    # Evaluate the likelihood of the predicted state, given the prior
    # (with noise)
    measurement = StateVector(meas_pred_w_enoise[:, 0].T)
    prob = model.pdf(State(measurement), state)
    for particle in range(nparticles):
        assert approx(prob[particle]) == multivariate_normal.pdf(
            (measurement
             - h(single_state_vec, model.mapping, model.translation_offset, model.rotation_offset)
             ).T,
            cov=R)


position_measurement_sets_rates = [
    # Case 1: Pure X-axis, no velocity
    (
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    ),
    # Case 2: Pure Y-axis, no velocity
    (
        (0, 0, 0, 0, 0, 0),
        (0, 5, 0, 0, 0, 0),
        (0.0, np.pi/2, 5.0, 0.0, 0.0, 0.0),
    ),
    # Case 3: Directly above (Z-axis) — azimuth undefined, expect 0 or NaN
    # (
    #     (0, 0, 0, 0, 0, 0),
    #     (0, 0, 10, 0, 0, 0),
    #     (np.pi/2, 0.0, 10.0, np.nan, np.nan, 0.0),
    # ),
    # Case 4: 45 degree elevation along X
    (
        (0, 0, 0, 0, 0, 0),
        (1, 0, 1, 0, 0, 0),
        (np.pi/4, 0.0, np.sqrt(2), 0.0, 0.0, 0.0),
    ),
    # Case 5: All three axes equal
    (
        (0, 0, 0, 0, 0, 0),
        (1, 1, 1, 0, 0, 0),
        (np.arcsin(1/np.sqrt(3)), np.pi/4, np.sqrt(3), 0.0, 0.0, 0.0),
    ),
    # Case 6: Purely radial velocity (moving directly away)
    (
        (0, 0, 0, 0, 0, 0),
        (3, 4, 0, 3, 4, 0),
        (0.0, np.arctan2(4, 3), 5.0, 0.0, 0.0, 5.0),
    ),
    # Case 7: Purely tangential velocity in XY plane (circular orbit)
    (
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 1, 0),
        (0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    ),
    # Case 8: All three rate components non-zero
    (
        (0, 0, 0, 0, 0, 0),
        (3, 0, 4, 1, 2, -1),
        (np.arcsin(4/5), 0.0, 5.0, -0.28, 2/3, -0.2),
    ),
    # Case 9: Negative quadrant (third quadrant in XY)
    (
        (0, 0, 0, 0, 0, 0),
        (-1, -1, 0, 0, 0, 0),
        (0.0, -3*np.pi/4, np.sqrt(2), 0.0, 0.0, 0.0),
    ),
    # Case 10: Sensor at non-zero position and velocity
    (
        (1, 1, 2, 1, 1, 1),
        (3, 4, 5, 1, 2, 3),
        (
            np.arcsin(3 / np.sqrt(22)),   # el
            np.arctan2(3, 2),     # az
            np.sqrt(22),                # range
            17 / (22 * np.sqrt(13)),    # del
            2 / 13,                     # daz
            9 / np.sqrt(22),            # drange
        ),
    ),
]


@pytest.mark.parametrize('sensor_state, target_state, expected_measurement',
                         position_measurement_sets_rates)
@pytest.mark.parametrize('model_class, measure_mapping, use_velocity',
                         [(CartesianToElevationRateBearingRateRangeRate,
                          [0, 1, 2, 3, 4, 5], True)])
def test_rates(sensor_state, target_state, expected_measurement, model_class,
               measure_mapping, use_velocity):

    sensor_state = StateVector(sensor_state)
    target_state = State(StateVector(target_state), timestamp=None)
    expected_measurement = StateVector([Elevation(expected_measurement[0]),
                                        Bearing(expected_measurement[1]),
                                        expected_measurement[2],  # range
                                        expected_measurement[3],  # elevation rate
                                        expected_measurement[4],  # bearing rate
                                        expected_measurement[5]])  # range rate
    pos_mapping = [0, 1, 2]
    vel_mapping = [3, 4, 5]
    sensor_velocity = sensor_state[vel_mapping]
    # _, bearing, elevation = cart2sphere(*sensor_velocity)
    # orientation = StateVector([0, elevation, bearing])
    orientation = StateVector([0, 0, 0])
    model = model_class(ndim_state=6,
                        translation_offset=sensor_state[pos_mapping],
                        rotation_offset=orientation,
                        mapping=pos_mapping,
                        velocity_mapping=vel_mapping,
                        noise_covar=np.eye(len(expected_measurement)))
    if use_velocity:
        model.velocity = sensor_velocity
    actual_measurement = model.function(target_state, noise=False)
    assert np.allclose(actual_measurement, expected_measurement[measure_mapping], rtol=1e-9)


position_input_sets = [
    # Case 1: Pure X-axis, no velocity
    [1, 0, 0, 0, 0, 0],
    # Case 2: Pure Y-axis, no velocity
    [0, 5, 0, 0, 0, 0],
    # Case 3: Directly above (Z-axis) — azimuth undefined, expect 0 or NaN
    # (
    #     (0, 0, 0, 0, 0, 0),
    #     (0, 0, 10, 0, 0, 0),
    #     (np.pi/2, 0.0, 10.0, np.nan, np.nan, 0.0),
    # ),
    # Case 4: 45 degree elevation along X
    [1, 0, 1, 0, 0, 0],
    # Case 5: All three axes equal
    [1, 1, 1, 0, 0, 0],
    # Case 6: Purely radial velocity (moving directly away)
    [3, 4, 0, 3, 4, 0],
    # Case 7: Purely tangential velocity in XY plane (circular orbit)
    [1, 0, 0, 0, 1, 0],
    # Case 8: All three rate components non-zero
    [3, 0, 4, 1, 2, -1],
    # Case 9: Negative quadrant (third quadrant in XY)
    [-1, -1, 0, 0, 0, 0]
]


@pytest.mark.parametrize('input_state',
                         position_input_sets)
def test_inverse_rates(input_state):
    input_state = State(StateVector(input_state))
    measurement_model = CartesianToElevationRateBearingRateRangeRate(
        ndim_state=6,
        mapping=np.array([0, 1, 2]),
        velocity_mapping=np.array([3, 4, 5]),
        noise_covar=np.array([[0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

    measurement = Detection(measurement_model.function(input_state), timestamp=None)
    inv_state = measurement_model.inverse_function(measurement)

    assert np.allclose(input_state.state_vector, inv_state)


def test_inverse_rates_state_vectors():
    """Invert every case of :data:`position_input_sets` in a single call."""
    input_states = State(StateVectors([StateVector(input_state)
                                       for input_state in position_input_sets]))
    measurement_model = CartesianToElevationRateBearingRateRangeRate(
        ndim_state=6,
        mapping=np.array([0, 1, 2]),
        velocity_mapping=np.array([3, 4, 5]),
        noise_covar=np.array([[0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

    measurements = Detection(measurement_model.function(input_states), timestamp=None)
    inv_states = measurement_model.inverse_function(measurements)

    assert isinstance(inv_states, StateVectors)
    assert inv_states.shape == (6, len(position_input_sets))
    assert np.allclose(np.asarray(input_states.state_vector, dtype=np.float64),
                       np.asarray(inv_states, dtype=np.float64))


def test_state_vectors():
    input_sv = StateVector([1, 0, 0, 0, 0, 0])
    expected_sv = StateVector([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    input_state = State(StateVectors((input_sv, input_sv)))
    expected_measurement = StateVectors((expected_sv, expected_sv))

    measurement_model = CartesianToElevationRateBearingRateRangeRate(
        ndim_state=6,
        mapping=np.array([0, 1, 2]),
        velocity_mapping=np.array([3, 4, 5]),
        noise_covar=np.array([[0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0]]))

    actual_measurement = measurement_model.function(input_state, noise=False)

    assert np.allclose(actual_measurement, expected_measurement, rtol=1e-9)


def test_elevation_logpdf_large_difference():
    model = CartesianToElevationBearing(
        ndim_state=3, mapping=(0, 1, 2), noise_covar=np.diag([np.radians(10)**2]*2))
    # Target at -80 degrees elevation, bearing 0
    state = State(StateVector([np.cos(np.radians(-80)), 0., np.sin(np.radians(-80))]))
    measurement = State(StateVector([Elevation(np.radians(80)), Bearing(0.)]))

    expected = multivariate_normal.logpdf(
        [np.radians(160), 0.], cov=model.covar())
    assert model.logpdf(measurement, state) == approx(expected)


@pytest.mark.parametrize('model_class, ndim_meas, ndim, velocity', [
    (CartesianToElevationBearingRange, 3, 3, False),
    (CartesianToBearingRange, 2, 2, False),
    (Cartesian3DToBearingRange, 2, 3, False),
    (CartesianToElevationBearing, 2, 3, False),
    (Cartesian2DToBearing, 1, 2, False),
    (CartesianToBearingRangeRate, 3, 3, True),
    (CartesianToBearingRangeRate2D, 3, 2, True),
    (CartesianToElevationBearingRangeRate, 4, 3, True),
    (CartesianToElevationRateBearingRateRangeRate, 6, 3, True),
    (CartesianToAzimuthElevationRange, 3, 3, False),
])
def test_analytic_jacobian(model_class, ndim_meas, ndim, velocity):
    """Test analytic Jacobian matches finite difference, with offsets and rotations"""
    rng = np.random.default_rng(1990)
    # Non-contiguous and out of order mapping, and extra state dimension
    mapping, velocity_mapping = [4, 0, 2][:ndim], [5, 1, 3][:ndim]
    for _ in range(20):
        if ndim == 2:
            # 2D models only support rotation about z
            rotation_offset = StateVector([0., 0., rng.uniform(-np.pi, np.pi)])
        else:
            rotation_offset = StateVector(rng.uniform(-np.pi, np.pi, 3))
        kwargs = dict(
            ndim_state=7, mapping=mapping, noise_covar=np.eye(ndim_meas),
            translation_offset=StateVector(rng.normal(0, 50, ndim)),
            rotation_offset=rotation_offset)
        if velocity:
            kwargs.update(velocity_mapping=velocity_mapping,
                          velocity=StateVector(rng.normal(0, 10, ndim)))
        model = model_class(**kwargs)
        state = State(StateVector(rng.normal(0, 100, 7)))
        if model_class is CartesianToAzimuthElevationRange:
            # Only defined in front of the sensor (positive z in sensor frame)
            xyz = model.rotation_matrix @ (state.state_vector[mapping, :]
                                           - model.translation_offset)
            xyz[2] = abs(xyz[2]) + 10
            state.state_vector[mapping, :] = (np.linalg.inv(model.rotation_matrix) @ xyz
                                              + model.translation_offset)

        jac = model.jacobian(state)
        assert jac.shape == (ndim_meas, 7)
        assert np.allclose(jac, compute_jac(model.function, state), rtol=5e-5, atol=5e-8)
        # Unmapped state dimension unaffected
        assert np.all(jac[:, 6] == 0)


@pytest.mark.parametrize('model_class, ndim_meas, ndim, velocity, singular_state', [
    # Target at sensor position
    (CartesianToElevationBearingRange, 3, 3, False, [0., 0., 0., 0., 0., 0.]),
    (CartesianToBearingRange, 2, 2, False, [0., 0., 0., 0., 0., 0.]),
    (Cartesian2DToBearing, 1, 2, False, [0., 0., 0., 0., 0., 0.]),
    (CartesianToBearingRangeRate2D, 3, 2, True, [0., 1., 0., 1., 0., 1.]),
    # Target directly above sensor
    (CartesianToElevationBearing, 2, 3, False, [0., 0., 0., 0., 10., 0.]),
    (Cartesian3DToBearingRange, 2, 3, False, [0., 0., 0., 0., 10., 0.]),
    (CartesianToBearingRangeRate, 3, 3, True, [0., 1., 0., 1., 10., 1.]),
    (CartesianToElevationBearingRangeRate, 4, 3, True, [0., 1., 0., 1., 10., 1.]),
    (CartesianToElevationRateBearingRateRangeRate, 6, 3, True, [0., 1., 0., 1., 10., 1.]),
    # Target along sensor x-axis
    (CartesianToAzimuthElevationRange, 3, 3, False, [10., 0., 0., 0., 0., 0.]),
])
def test_analytic_jacobian_singular(model_class, ndim_meas, ndim, velocity, singular_state):
    """Test finite difference fallback where analytic Jacobian is undefined"""
    kwargs = dict(ndim_state=6, mapping=[0, 2, 4][:ndim], noise_covar=np.eye(ndim_meas))
    if velocity:
        kwargs['velocity_mapping'] = [1, 3, 5][:ndim]
    model = model_class(**kwargs)
    state = State(StateVector(singular_state))

    # Falls back to finite difference where analytic Jacobian is undefined (the model function
    # itself may not be defined either, so this can include NaN)
    with np.errstate(divide='ignore', invalid='ignore'):
        assert np.array_equal(model.jacobian(state), compute_jac(model.function, state),
                              equal_nan=True)


def test_analytic_jacobian_not_implemented():
    """Test finite difference fallback when subclass raises NotImplementedError"""
    class ScaledRange(CartesianToBearingRange):
        """Subclass changing model function, without its own analytic Jacobian"""
        def _function(self, state, noise=False, **kwargs):
            out = super()._function(state, noise, **kwargs)
            out[1, :] *= 2
            return out

        def _jacobian(self, state, **kwargs):
            raise NotImplementedError

    model = ScaledRange(ndim_state=4, mapping=(0, 2), noise_covar=np.eye(2))
    state = State(StateVector([10., 1., 20., 2.]))

    jac = model.jacobian(state)
    assert np.array_equal(jac, compute_jac(model.function, state))
    # Range row reflects subclass' function, unlike parent's analytic Jacobian
    parent_jac = CartesianToBearingRange._jacobian(model, state)
    assert np.allclose(jac[1, :], 2*parent_jac[1, :])
