import numpy as np
import pytest

from stonesoup.mixturereducer.gaussianmixture import GaussianMixtureReducer, CovarianceIntersection
from stonesoup.types.array import StateVector, CovarianceMatrix
from stonesoup.types.mixture import GaussianMixture
from stonesoup.types.state import (TaggedWeightedGaussianState,
                                   WeightedGaussianState, GaussianState)


@pytest.fixture(params=[None, 10])
def kdtree_max_distance(request):
    return request.param


def test_gaussianmixture_reducer_w_tags(kdtree_max_distance):
    dim = 4
    num_states = 10
    low_weight_states = [
        TaggedWeightedGaussianState(
            state_vector=np.random.rand(dim, 1)*10,
            covar=np.eye(dim),
            weight=1e-10,
            tag=i+1
        ) for i in range(num_states)
    ]
    states_to_be_merged = [
        TaggedWeightedGaussianState(
            state_vector=np.array([[1], [2], [1], [2]]),
            covar=np.eye(dim)*5,
            weight=0.05,
            tag=i+1
        ) for i in range(num_states, num_states*2)
    ]

    mixturestate = GaussianMixture(
        components=low_weight_states+states_to_be_merged
    )
    merge_threshold = 16
    prune_threshold = 1e-6
    mixturereducer = GaussianMixtureReducer(
        prune_threshold=prune_threshold,
        merge_threshold=merge_threshold,
        kdtree_max_distance=kdtree_max_distance)
    reduced_mixture_state = mixturereducer.reduce(mixturestate)
    assert len(reduced_mixture_state) == 1


def _random_components(order=None):
    rng = np.random.default_rng(1)
    components = [
        TaggedWeightedGaussianState(
            state_vector=rng.uniform(-10, 10, (2, 1)), covar=np.eye(2),
            weight=rng.uniform(0.1, 1), tag=i)
        for i in range(60)]
    return components if order is None else [components[i] for i in order]


def _reduce(components, kdtree_max_distance):
    mixturereducer = GaussianMixtureReducer(
        prune_threshold=1e-6, merge_threshold=4, kdtree_max_distance=kdtree_max_distance)
    return [(component.weight, component.state_vector, component.covar)
            for component in mixturereducer.reduce(GaussianMixture(components))]


def test_gaussianmixture_reducer_order_independence(kdtree_max_distance):
    result = _reduce(_random_components(), kdtree_max_distance)
    assert len(result) < 60  # Some merged

    rng = np.random.default_rng(2)
    for _ in range(3):
        np.testing.assert_equal(
            _reduce(_random_components(rng.permutation(60)), kdtree_max_distance), result)


def test_gaussianmixture_reducer_kdtree_beyond_components():
    # kdtree gating all components gives same result as without kdtree
    np.testing.assert_equal(
        _reduce(_random_components(), 1000), _reduce(_random_components(), None))


def test_gaussianmixture_reducer_merge_gate(kdtree_max_distance):
    # Both within threshold of highest weighted component, but not each other, and not of
    # highest weighted component once other is merged into it
    components = [
        WeightedGaussianState([[0], [0]], np.eye(2), weight=1),
        WeightedGaussianState([[3], [0]], np.eye(2), weight=0.6),
        WeightedGaussianState([[-3.5], [0]], np.eye(2), weight=0.5)]
    mixturereducer = GaussianMixtureReducer(
        merge_threshold=16, kdtree_max_distance=kdtree_max_distance)

    reduced_components = mixturereducer.reduce(GaussianMixture(components))

    assert len(reduced_components) == 1


def test_gaussianmixture_reducer(kdtree_max_distance):
    dim = 4
    num_states = 10
    low_weight_states = [
        WeightedGaussianState(
            state_vector=np.random.rand(dim, 1)*10,
            covar=np.eye(dim),
            weight=1e-10,
        ) for i in range(num_states)
    ]
    states_to_be_merged = [
        WeightedGaussianState(
            state_vector=np.array([[1], [2], [1], [2]]),
            covar=np.eye(dim)*5,
            weight=0.05,
        ) for i in range(num_states, num_states*2)
    ]

    mixturestate = GaussianMixture(
        components=low_weight_states+states_to_be_merged
    )
    merge_threshold = 16
    prune_threshold = 1e-6
    mixturereducer = GaussianMixtureReducer(
        prune_threshold=prune_threshold,
        merge_threshold=merge_threshold,
        kdtree_max_distance=kdtree_max_distance)
    reduced_mixture_state = mixturereducer.reduce(mixturestate)
    assert len(reduced_mixture_state) == 1


def test_gaussianmixture_truncating():
    """
    Test that the truncating function of the GaussianMixtureReducer works
    properly. It should remove low weight components and keep only a certain
    number of them (in this case, 5).
    """
    dim = 4
    num_states = 10
    states = [
        WeightedGaussianState(
            state_vector=np.random.rand(dim, 1)*10,
            covar=np.eye(dim),
            weight=i/10,
        ) for i in range(1, num_states+1)
    ]
    mixture = GaussianMixture(components=states)

    prune_threshold = 0.15  # one component will be pruned
    mixturereducer = GaussianMixtureReducer(prune_threshold=prune_threshold,
                                            merging=False,
                                            max_number_components=5)
    reduced_mixture = mixturereducer.reduce(mixture)
    assert len(reduced_mixture) == 5


state_0 = GaussianState([0, 0, 0, 0], np.diag([1, 1, 1, 1]))
state_1 = GaussianState([1, 1, 1, 1], np.diag([1, 1, 1, 1]))
state_2 = GaussianState([-1, -1, -1, -1], np.diag([1, 1, 1, 1]))
state_3 = GaussianState([3, 3, 3, 3], np.diag([3, 3, 3, 3]))
state_4 = GaussianState([-3, -3, -3, -3], np.diag([3, 3, 3, 3]))
state_5 = GaussianState([1, 3, -1, -3], np.diag([1, 3, 1, 3]))
state_6 = GaussianState([-1, -3, 1, 3], np.diag([1, 3, 1, 3]))
state_7 = GaussianState([3, 1, -3, -1], np.diag([3, 1, 3, 1]))
state_8 = GaussianState([-3, -1, 3, 1], np.diag([3, 1, 3, 1]))


@pytest.mark.parametrize(("test_state_1", "test_state_2"), [(state_0, state_0),
                                                            (state_1, state_2),
                                                            (state_1, state_4),
                                                            (state_2, state_3),
                                                            (state_3, state_4),
                                                            (state_5, state_6),
                                                            (state_5, state_8),
                                                            (state_6, state_7),
                                                            (state_7, state_8),])
def test_covariance_intersection_position(test_state_1, test_state_2):
    result = CovarianceIntersection.merge_components(test_state_1, test_state_2)
    assert np.array_equal(result.state_vector, StateVector([0]*4))


@pytest.mark.parametrize(("test_state_1", "test_state_2"), [(state_1, state_3),
                                                            (state_1, state_4),
                                                            (state_2, state_3),
                                                            (state_2, state_4),
                                                            (state_5, state_7),
                                                            (state_5, state_8),
                                                            (state_6, state_7),
                                                            (state_6, state_8),])
def test_covariance_intersection_covar(test_state_1, test_state_2):
    result = CovarianceIntersection.merge_components(test_state_1, test_state_2)
    assert np.array_equal(result.covar, CovarianceMatrix(np.diag([3/2]*4)))
