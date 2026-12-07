from numbers import Real

import numpy as np

from ..linear import LinearGaussianTimeInvariantTransitionModel
from ....types.state import State
import pytest


def test_linear_gaussian():
    F = np.eye(3)
    Q = np.eye(3)
    model = LinearGaussianTimeInvariantTransitionModel(
        transition_matrix=F, covariance_matrix=Q)

    x_1 = np.ones([3, 1])
    x_2 = F @ x_1

    assert F.shape[0] == model.ndim_state
    assert np.array_equal(F, model.matrix())
    assert np.array_equal(Q, model.covar())
    assert np.array_equal(x_2, model.function(State(x_1),
                                              noise=np.zeros([3, 1])))
    assert isinstance(model.rvs(), np.ndarray)
    assert isinstance(model.pdf(State(x_2), State(x_1)), Real)

    model = LinearGaussianTimeInvariantTransitionModel(transition_matrix=F, covariance_matrix=None)
    with pytest.raises(ValueError, match="Cannot generate rvs from None-type covariance"):
        model.rvs()
    with pytest.raises(ValueError, match="Cannot generate pdf from None-type covariance"):
        model.pdf(State([0]), State([0]))


@pytest.mark.parametrize('ndim', [1, 2, 4])
@pytest.mark.parametrize('num_samples', [1, 5])
@pytest.mark.parametrize('rng', [np.random.RandomState, np.random.default_rng])
def test_linear_gaussian_rvs_logpdf_match_scipy(ndim, num_samples, rng):
    # Same random numbers as scipy.stats.multivariate_normal.rvs, and the same log densities
    from scipy.stats import multivariate_normal
    a = np.random.default_rng(3).normal(size=(ndim, ndim))
    Q = a @ a.T + np.eye(ndim)
    model = LinearGaussianTimeInvariantTransitionModel(
        transition_matrix=np.eye(ndim), covariance_matrix=Q)

    noise = model.rvs(num_samples, random_state=rng(1))
    expected = np.atleast_2d(multivariate_normal.rvs(
        np.zeros(ndim), Q, num_samples, random_state=rng(1)))
    if ndim > 1:
        expected = expected.T
    assert noise.shape == (ndim, num_samples)
    assert np.array_equal(noise, expected)

    state1, state2 = State(noise), State(np.zeros((ndim, 1)))
    logpdf = model.logpdf(state1, state2)
    assert np.allclose(logpdf, multivariate_normal.logpdf(noise.T, cov=Q), rtol=1e-12, atol=0)
    if num_samples == 1:
        assert isinstance(logpdf, Real)
