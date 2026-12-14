import datetime

import pytest
import numpy as np

from ..nonlinear import ConstantTurn
from ....functions import jacobian as compute_jac
from ....types.state import State


@pytest.mark.parametrize('sign', [1, -1])
def test_nlct(CT_model, sign):
    state = State(np.array([[3.0], [1.0], [2.0], [1.0], [-0.05]]))
    linear_noise_coeffs = np.array([0.1, 0.1])
    turn_noise_coeff = 0.01
    # Create an ConstantTurn model object
    model_obj = ConstantTurn(linear_noise_coeffs=linear_noise_coeffs,
                             turn_noise_coeff=turn_noise_coeff)

    # State related variables
    old_timestamp = datetime.datetime.now()
    timediff = 1 * sign  # 1sec
    new_timestamp = old_timestamp + datetime.timedelta(seconds=timediff)
    time_interval = datetime.timedelta(seconds=timediff)

    # Model-related components
    F = CT_model.function(state, time_interval=time_interval)

    Q = CT_model.covar(linear_noise_coeffs, turn_noise_coeff, time_interval)

    # Ensure ```model_obj.covar(time_interval)``` returns Q
    assert np.array_equal(Q, model_obj.covar(
        timestamp=new_timestamp, time_interval=time_interval))

    # Propagate a state vector through the mode (without noise)
    new_state_vec_wo_noise = model_obj.function(
        state,
        timestamp=new_timestamp,
        time_interval=time_interval)

    assert np.array_equal(new_state_vec_wo_noise, F)

    # Eliminated the pdf based tests since for nonlinear models these will no
    # longer be Gaussian

    # Propagate a state vector throughout the model
    # (with internal noise)
    new_state_vec_w_inoise = model_obj.function(
        state,
        noise=True,
        timestamp=new_timestamp,
        time_interval=time_interval)
    assert not np.array_equal(new_state_vec_w_inoise, F)

    # Propagate a state vector through the model
    # (with external noise)
    noise = model_obj.rvs(timestamp=new_timestamp, time_interval=time_interval)
    new_state_vec_w_enoise = model_obj.function(
        state,
        timestamp=new_timestamp,
        time_interval=time_interval,
        noise=noise)
    assert np.array_equal(new_state_vec_w_enoise, F + noise)


@pytest.mark.parametrize('turn_rate', [-0.05, 0.3, 2.])
@pytest.mark.parametrize('dt', [1, -1, 5.5])
def test_nlct_jacobian(turn_rate, dt):
    """Test analytic Jacobian matches finite difference"""
    model = ConstantTurn(linear_noise_coeffs=np.array([0.1, 0.1]), turn_noise_coeff=0.01)
    state = State(np.array([[3.0], [-1.5], [2.0], [4.0], [turn_rate]]))
    time_interval = datetime.timedelta(seconds=dt)

    expected = compute_jac(model.function, state, time_interval=time_interval)
    assert np.allclose(model.jacobian(state, time_interval=time_interval), expected,
                       rtol=5e-5, atol=5e-8)


@pytest.mark.parametrize('dt', [1, -1, 5.5])
def test_nlct_jacobian_zero_turn_rate(dt):
    """Test analytic Jacobian is exact at, and continuous near, zero turn rate"""
    model = ConstantTurn(linear_noise_coeffs=np.array([0.1, 0.1]), turn_noise_coeff=0.01)
    vx, vy = -1.5, 4.0
    state = State(np.array([[3.0], [vx], [2.0], [vy], [0.]]))
    time_interval = datetime.timedelta(seconds=dt)

    # Limit as turn rate tends to zero. (Finite difference is inaccurate here, as 1 - cos(w*dt)
    # rounds to zero for small steps in w).
    expected = np.array([[1, dt, 0, 0, -vy*dt**2/2],
                         [0, 1, 0, 0, -vy*dt],
                         [0, 0, 1, dt, vx*dt**2/2],
                         [0, 0, 0, 1, vx*dt],
                         [0, 0, 0, 0, 1]])
    assert np.allclose(model.jacobian(state, time_interval=time_interval), expected,
                       rtol=1e-15, atol=0)

    # Continuous for small turn rates, including either side of the series expansion threshold
    for turn_rate in [1e-12, 1e-6, 1e-2/dt*(1 - 1e-9), 1e-2/dt*(1 + 1e-9)]:
        state.state_vector[4] = turn_rate
        assert np.allclose(model.jacobian(state, time_interval=time_interval), expected,
                           rtol=0, atol=2*abs(turn_rate*dt)*max(abs(vx), abs(vy))*max(1, dt**2))
