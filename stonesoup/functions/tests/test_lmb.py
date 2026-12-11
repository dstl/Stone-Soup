import math
from datetime import datetime

import numpy as np
import pytest
from scipy.integrate import quad

from ..lmb import Bernoulli, balanced_weights, fuse_lmb
from ...types.mixture import GaussianMixture
from ...types.state import GaussianState, ParticleState, WeightedGaussianState


def test_balanced_asymmetric_weights():
    posteriors = [
        {"a": Bernoulli(0.8, GaussianState([0, 1], np.diag([1, 1]))),
         "b": Bernoulli(0.5, GaussianState([3, 0], np.diag([1, 3])))},
        {"b": Bernoulli(0.95, GaussianState([4, 2], np.diag([3, 4]))),
         "a": Bernoulli(0.4, GaussianState([1, 2], np.diag([2, 3])))},
    ]
    wx, wr = balanced_weights(posteriors, delivered=[0, 2], dropped=[0, 1],
                              available=[True, True], overlap=[1, 2/3], nominal_drop=[0.1, 0.6])

    # Two neighbours suffice to obtain the weight ratio without normalising
    # three prior vectors. Full-state mean traces are 3 and 6. The first
    # neighbour has an empty stream (neutral); the second delivers 2/3.
    existence_ratio = (0.85 + 0.15 * (24/65)**2) / (0.85 + 0.15 * (187/270)**2)
    reliability_ratio = (37/22)**0.30
    x_ratio = 2 * 1.5 * existence_ratio**0.5 * ((6/5) * reliability_ratio)**0.45
    r_ratio = 2**0.85 * 1.5 * existence_ratio * ((6/7) * reliability_ratio)**0.08
    np.testing.assert_allclose(wx, [x_ratio / (1+x_ratio), 1 / (1+x_ratio)], rtol=1e-12)
    np.testing.assert_allclose(wr, [r_ratio / (1+r_ratio), 1 / (1+r_ratio)], rtol=1e-12)

    # Independently evaluate the same synthetic inputs in the paper's MATLAB
    # implementation (GNU Octave) and compare the complete labelled result.
    reference = {
        "a": (0.6762692003898623, [0.1283927047707672, 1.089422188740134],
              [1.128392704770767, 1.178844377480268]),
        "b": (0.6580886861715182, [3.089422188740134, 0.3619427124035235],
              [1.178844377480268, 3.180971356201763]),
    }
    fused = fuse_lmb(posteriors, wx, wr)
    for label, (probability, mean, variance) in reference.items():
        assert fused[label].existence_probability == pytest.approx(probability, rel=1e-12)
        np.testing.assert_allclose(fused[label].state.mean.ravel(), mean, rtol=1e-12)
        np.testing.assert_allclose(fused[label].state.covar, np.diag(variance), atol=1e-12)


def test_balanced_availability_and_smoothing():
    posteriors = [{"a": Bernoulli(0.7, GaussianState([0], [[1]]))}] * 3
    counts = dict(delivered=[1, 1, 0], dropped=[0, 0, 1], available=[True, False, True],
                  overlap=[1, 1, 1])
    first = balanced_weights(posteriors, **counts)
    np.testing.assert_allclose(first, [[20/21, 0, 1/21]] * 2)

    previous = ([0.2, 0.6, 0.2], [0.1, 0.8, 0.1])
    smoothed = balanced_weights(posteriors, previous=previous, **counts)
    # With current active weights (1, 0, 0), mask after blending and renormalise.
    np.testing.assert_allclose(smoothed, [[44/58, 0, 14/58], [37/44, 0, 7/44]])

    counts.update(delivered=[0, 0, 0], dropped=[1, 1, 1])
    np.testing.assert_allclose(balanced_weights(posteriors, **counts), [[0.5, 0, 0.5]] * 2)


def test_gaussian_overlap_against_quadrature():
    means, variances, probabilities = [-1, 2.5], [1, 4], [0.8, 0.35]
    posteriors = [{"a": Bernoulli(r, GaussianState([m], [[v]]))}
                  for m, v, r in zip(means, variances, probabilities)]
    wx, wr = [0.7, 0.3], [0.25, 0.75]
    component = fuse_lmb(posteriors, wx, wr)["a"]

    def product(x):
        densities = [math.exp(-(x-m)**2 / (2*v)) / math.sqrt(2*math.pi*v)
                     for m, v in zip(means, variances)]
        return densities[0]**wx[0] * densities[1]**wx[1]

    # Integrate the original density product, independent of precision and
    # log-determinant identities used in the merger.
    overlap = quad(product, -np.inf, np.inf)[0]
    mean = quad(lambda x: x * product(x), -np.inf, np.inf)[0] / overlap
    var = quad(lambda x: (x-mean)**2 * product(x), -np.inf, np.inf)[0] / overlap
    present = overlap * probabilities[0]**wr[0] * probabilities[1]**wr[1]
    absent = (1-probabilities[0])**wr[0] * (1-probabilities[1])**wr[1]
    np.testing.assert_allclose(component.state.mean, [[mean]], rtol=1e-11)
    np.testing.assert_allclose(component.state.covar, [[var]], rtol=1e-11)
    assert component.existence_probability == pytest.approx(present / (present+absent), rel=1e-11)


def test_correlated_states_far_from_origin():
    # Equal covariances give log(overlap) = -Mahalanobis_distance_squared / 8.
    # Translating both inputs must preserve this quantity.
    origin = np.array([1.e9, -1.e9])
    covariance = [[2, 1], [1, 2]]
    posteriors = [{"a": Bernoulli(0.8, GaussianState(origin + offset, covariance))}
                  for offset in ([0, 1], [2, 4])]
    component = fuse_lmb(posteriors, [0.5, 0.5], [0.5, 0.5])["a"]
    odds = 4 * math.exp(-7/12)
    assert component.existence_probability == pytest.approx(odds / (1+odds), rel=1e-10)
    np.testing.assert_allclose(component.state.mean.ravel()-origin, [1, 2.5], atol=5e-7)
    np.testing.assert_allclose(component.state.covar, covariance)


def test_equal_weights_and_mixture_projection():
    mixture = GaussianMixture([WeightedGaussianState([-2], [[1]], weight=0.25),
                               WeightedGaussianState([2], [[1]], weight=0.75)])
    a = Bernoulli(0.75, mixture)
    b = Bernoulli(0.25, GaussianState([3], [[1]]))
    posteriors = [{"a": a, "b": b}, {"b": b, "a": Bernoulli(0.75, GaussianState([1], [[4]]))}]
    wx, wr = balanced_weights(posteriors, [1, 1], [0, 0], [True, True], [1, 1])
    np.testing.assert_allclose([wx, wr], [[0.5, 0.5]] * 2)
    result = fuse_lmb(posteriors, wx, wr)
    for label, (mean, var, r) in {"a": (1, 4, 0.75), "b": (3, 1, 0.25)}.items():
        np.testing.assert_allclose(result[label].state.mean, [[mean]])
        np.testing.assert_allclose(result[label].state.covar, [[var]])
        assert result[label].existence_probability == pytest.approx(r)


def test_incompatible_support_and_labels():
    state = GaussianState([0], [[1]])
    absent, present = {"a": Bernoulli(0, state)}, {"a": Bernoulli(1, state)}
    with pytest.raises(ValueError):
        fuse_lmb([absent, present], [0.5, 0.5], [0.5, 0.5])
    assert fuse_lmb([absent, present], [0, 1], [0, 1])["a"].existence_probability == 1
    with pytest.raises(ValueError):
        fuse_lmb([present, {"b": Bernoulli(1, state)}], [0.5, 0.5], [0.5, 0.5])


def test_single_component_mixture_and_empty_lmb():
    time = datetime(2024, 1, 1)
    mixture = GaussianMixture([WeightedGaussianState([5, 1], [[3, 1], [1, 4]], time, weight=0.4)])
    result = fuse_lmb([{}, {"a": Bernoulli(0.0, mixture)}], [0, 1], [0, 1])["a"]
    np.testing.assert_allclose(result.state.mean, [[5], [1]])
    np.testing.assert_allclose(result.state.covar, [[3, 1], [1, 4]])
    assert result.existence_probability == 0
    assert result.state.timestamp == time
    assert fuse_lmb([{}, {}], [0.3, 0.7], [0.5, 0.5]) == {}


@pytest.mark.parametrize("field,value", [
    ("delivered", [1, -1]), ("dropped", [0, 0.5]), ("available", [False, False]),
    ("overlap", [1, 2]), ("nominal_drop", [0.1]), ("previous", ([1.0, 0.0], [0.0, 0.0])),
])
def test_invalid_weight_inputs(field, value):
    inputs = dict(delivered=[1, 0], dropped=[0, 1], available=[True, True], overlap=[1, 1])
    inputs[field] = value
    with pytest.raises(ValueError):
        balanced_weights([{}, {}], **inputs)


def test_invalid_gaussian_and_fusion_inputs():
    with pytest.raises(TypeError, match="Gaussian"):
        Bernoulli(0.5, ParticleState([[0., 1.]], weight=[0.4, 0.6]))
    with pytest.raises(ValueError):
        Bernoulli(0.5, GaussianState([0, 0], [[1, 2], [2, 1]]))
    with pytest.raises(ValueError):
        Bernoulli(np.nan, GaussianState([0], [[1]]))
    with pytest.raises(ValueError):
        Bernoulli(0.5, GaussianMixture([WeightedGaussianState([0], [[1]], weight=0)]))

    first = {"a": Bernoulli(0.5, GaussianState([0], [[1]], datetime(2024, 1, 1)))}
    later = {"a": Bernoulli(0.5, GaussianState([0], [[1]], datetime(2024, 1, 2)))}
    with pytest.raises(ValueError):
        fuse_lmb([first, later], [0.5, 0.5], [0.5, 0.5])
    with pytest.raises(ValueError):
        fuse_lmb([first], [1.0], [0.9])


def test_invalid_component_hidden_by_mixture_projection():
    mixture = GaussianMixture([WeightedGaussianState([0], [[-1]], weight=0.5),
                               WeightedGaussianState([0], [[3]], weight=0.5)])
    with pytest.raises(ValueError, match="positive definite"):
        Bernoulli(0.8, mixture)


def test_common_frame_across_labels():
    posterior = {"a": Bernoulli(0.6, GaussianState([3], [[1]])),
                 "b": Bernoulli(0.4, GaussianState([3, 1], np.eye(2)))}
    with pytest.raises(ValueError, match="dimension and timestamp"):
        balanced_weights([posterior], [1], [0], [True], [1])
    with pytest.raises(ValueError, match="dimension and timestamp"):
        fuse_lmb([posterior], [1], [1])
