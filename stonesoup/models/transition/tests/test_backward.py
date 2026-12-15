import datetime

import numpy as np
import pytest

from ..linear import (
    RandomWalk, ConstantVelocity, ConstantAcceleration, ConstantNthDerivative,
    NthDerivativeDecay, OrnsteinUhlenbeck, Singer)


@pytest.mark.parametrize('model', [
    RandomWalk(noise_diff_coeff=0.1),
    ConstantVelocity(noise_diff_coeff=0.1),
    ConstantAcceleration(noise_diff_coeff=0.1),
    ConstantNthDerivative(constant_derivative=3, noise_diff_coeff=0.1),
    NthDerivativeDecay(decay_derivative=2, noise_diff_coeff=0.1, damping_coeff=0.5),
    OrnsteinUhlenbeck(noise_diff_coeff=0.1, damping_coeff=0.5),
    Singer(noise_diff_coeff=0.1, damping_coeff=0.5),
], ids=lambda model: type(model).__name__)
def test_backward_covar(model):
    """Test covariance for negative time interval matches backward model F⁻¹QF⁻ᵀ"""
    time_interval = datetime.timedelta(seconds=2)
    F_backward = model.matrix(time_interval=-time_interval)
    assert np.allclose(F_backward, np.linalg.inv(model.matrix(time_interval=time_interval)))

    expected_covar = F_backward @ model.covar(time_interval=time_interval) @ F_backward.T
    assert np.allclose(model.covar(time_interval=-time_interval), expected_covar)
