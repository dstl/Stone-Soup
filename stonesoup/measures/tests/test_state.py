import datetime
import pickle

import numpy as np
import pytest
from scipy.spatial import distance
from scipy.stats import multivariate_normal

from .. import state as measures
from ...types.angle import Angle
from ...types.array import StateVector, CovarianceMatrix, StateVectors
from ...types.state import GaussianState, State, ParticleState, ASDState

# Create a time stamp to use for both states
t = datetime.datetime.now()

# Set target ground truth prior
u = StateVector([[10.], [1.], [10.], [1.]])
ui = CovarianceMatrix(np.diag([100., 10., 100., 10.]))

state_u = GaussianState(u, ui, timestamp=t)
stateB_u = State(u, timestamp=t)

v = StateVector([[11.], [10.], [100.], [2.]])
vm = StateVectors(np.random.random((4, 10)))
vi = CovarianceMatrix(np.diag([20., 3., 7., 10.]))

state_v = GaussianState(v, vi, timestamp=t)
state_vm = State(vm)
stateB_v = State(v, timestamp=t)


def test_measure_raise_error():
    with pytest.raises(ValueError) as excinfo:
        measures.Euclidean(mapping2=[0, 3])
    assert "Cannot set mapping2 if mapping is None." in str(excinfo.value)


def test_euclidean():

    measure = measures.Euclidean()
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0])

    with pytest.raises(ValueError, match="mismatch between state1 and state2"):
        measure = measure(state_u, State([0, 1]))

    mapping = np.array([0, 1])
    mapping2 = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="mismatch between mapping and mapping2"):
        measures.Euclidean(mapping=mapping, mapping2=mapping2)


def test_euclideanweighted():
    weight = np.array([1, 2, 3, 1])
    measure = measures.EuclideanWeighted(weight)
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0], weight)
    assert measure(stateB_u, stateB_v) == distance.euclidean(u[:, 0], v[:, 0], weight)

    with pytest.raises(ValueError, match="mismatch between state1 and state2"):
        measure = measure(state_u, State([0, 1]))

    mapping = np.array([0, 1])
    mapping2 = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="mismatch between mapping and mapping2"):
        measures.EuclideanWeighted(weight, mapping=mapping, mapping2=mapping2)


def test_mahalanobis():
    measure = measures.Mahalanobis()
    assert measure(state_u, state_v) == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                           v[:, 0],
                                                                           np.linalg.inv(ui)))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                  vec[:, 0],
                                                                  np.linalg.inv(ui)))

    with pytest.raises(ValueError, match="mismatch between state1 and state2"):
        measure = measure(state_u, State([0, 1]))


def test_hellinger():
    v = StateVector([[11.], [10.], [10.], [2.]])
    state_v = GaussianState(v, vi, timestamp=t)
    measure = measures.GaussianHellinger()
    assert np.isclose(measure(state_u, state_v), 0.940, atol=1e-3)


def test_observation_accuracy():
    measure = measures.ObservationAccuracy()
    for _ in range(5):
        TP = np.random.random()
        TN = 1 - TP
        FP = np.random.random()
        FN = 1 - FP

        u = StateVector([TP, TN])
        v = StateVector([FP, FN])
        U = State(u)
        V = State(v)

        assert measure(u, v) == (min([TP, FP]) + min(TN, FN)) / (max([TP, FP]) + max(TN, FN))
        assert measure(U, V) == (min([TP, FP]) + min(TN, FN)) / (max([TP, FP]) + max(TN, FN))


@pytest.mark.xfail(reason="Singular Matrix with all zero covariances.")
def test_zero_hellinger():
    measure = measures.GaussianHellinger()
    # Set target ground truth prior
    u = StateVector([[10.], [1.], [10.], [1.]])
    ui = CovarianceMatrix(np.diag([0., 0., 0., 0.]))
    state_u = GaussianState(u, ui, timestamp=t)

    v = StateVector([[11.], [10.], [100.], [2.]])
    vi = CovarianceMatrix(np.diag([0., 0., 0., 0.]))
    state_v = GaussianState(v, vi, timestamp=t)
    assert np.isclose(measure(state_u, state_v), 1, atol=1e-3)


def test_squared_hellinger():
    measure = measures.SquaredGaussianHellinger()
    v = StateVector([[11.], [10.], [10.], [2.]])
    state_v = GaussianState(v, vi, timestamp=t)
    assert np.isclose(measure(state_u, state_v), 0.884, atol=1e-3)


@pytest.fixture(params=[np.array, list, tuple], ids=['array', 'list', 'tuple'])
def mapping_type(request):
    return request.param


def test_hellinger_full_mapping(mapping_type):
    mapping = mapping_type(np.arange(len(u)))
    v = StateVector([[11.], [10.], [10.], [2.]])
    state_v = GaussianState(v, vi, timestamp=t)
    measure = measures.GaussianHellinger(mapping=mapping)
    assert np.isclose(measure(state_u, state_v), 0.940, atol=1e-3)
    measure = measures.GaussianHellinger(mapping=mapping, mapping2=mapping)
    assert np.isclose(measure(state_u, state_v), 0.940, atol=1e-3)


def test_hellinger_partial_mapping(mapping_type):
    mapping = mapping_type([0, 1])
    v = StateVector([[11.], [10.], [10.], [2.]])
    state_v = GaussianState(v, vi, timestamp=t)
    measure = measures.GaussianHellinger(mapping=mapping)
    assert np.isclose(measure(state_u, state_v), 0.913, atol=1e-3)
    mapping = np.array([0, 3])
    measure = measures.GaussianHellinger(mapping=mapping)
    assert np.isclose(measure(state_u, state_v), 0.386, atol=1e-3)

    mapping = mapping_type([0, 1])
    measure = measures.GaussianHellinger(mapping=mapping, mapping2=mapping)
    assert np.isclose(measure(state_u, state_v), 0.913, atol=1e-3)
    mapping = np.array([0, 3])
    measure = measures.GaussianHellinger(mapping=mapping, mapping2=mapping)
    assert np.isclose(measure(state_u, state_v), 0.386, atol=1e-3)

    v = StateVector([[11.], [2.], [10.], [10.]])
    state_v = GaussianState(v, vi, timestamp=t)
    mapping = mapping_type([0, 1])
    mapping2 = np.array([0, 3])
    measure = measures.GaussianHellinger(mapping=mapping, mapping2=mapping2)
    assert np.isclose(measure(state_u, state_v), 0.829, atol=1e-3)


@pytest.mark.parametrize('measure_class',
                         [measures.SquaredGaussianHellinger, measures.GaussianHellinger])
def test_hellinger_different_mappings(measure_class):
    rng = np.random.default_rng(1)

    def random_state(mean):
        factor = rng.normal(size=(4, 4))
        return GaussianState(StateVector(mean), CovarianceMatrix(factor @ factor.T + np.eye(4)))

    state1 = random_state([1., 2., 3., 4.])
    state2 = random_state([4., 3., 2., 1.])
    mapping, mapping2 = [0, 2], [3, 1]
    measure = measure_class(mapping=mapping, mapping2=mapping2)
    expected = measure_class()(
        GaussianState(state1.mean[mapping, :], state1.covar[np.ix_(mapping, mapping)]),
        GaussianState(state2.mean[mapping2, :], state2.covar[np.ix_(mapping2, mapping2)]))
    assert np.isclose(measure(state1, state2), expected)

    # N(0, 1) against dimension 1 (variance 9) of a 3-d state. For two 1-d Gaussians with
    # equal means the squared Hellinger distance is 1 - sqrt(2 * s1 * s2 / (s1**2 + s2**2)),
    # with the standard deviations s1 = 1 and s2 = 3.
    measure = measure_class(mapping=[0], mapping2=[1])
    state_1d = GaussianState(StateVector([0.]), CovarianceMatrix([[1.]]))
    state_3d = GaussianState(StateVector([5., 0., 7.]), CovarianceMatrix(np.diag([2., 9., 4.])))
    squared = 1 - np.sqrt(2 * 1 * 3 / (1 + 9))
    expected = squared if measure_class is measures.SquaredGaussianHellinger else np.sqrt(squared)
    assert np.isclose(measure(state_1d, state_3d), expected)


@pytest.mark.parametrize('measure_class',
                         [measures.SquaredGaussianHellinger, measures.GaussianHellinger])
def test_hellinger_lower_dimensional_state2(measure_class):
    track = GaussianState(
        StateVector([1., 2., 3., 4.]), CovarianceMatrix(np.diag([1., 2., 3., 4.])))
    state = GaussianState(StateVector([1.5, 2.5]), CovarianceMatrix(np.diag([2., 5.])))
    measure = measure_class(mapping=[0, 2], mapping2=[0, 1])
    expected = measure_class()(
        GaussianState(StateVector([1., 3.]), CovarianceMatrix(np.diag([1., 3.]))), state)
    assert np.isclose(measure(track, state), expected)


def test_mahalanobis_full_mapping(mapping_type):
    mapping = mapping_type(np.arange(len(u)))
    measure = measures.Mahalanobis(mapping=mapping)
    assert measure(state_u, state_v) == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                           v[:, 0],
                                                                           np.linalg.inv(ui)))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                  vec[:, 0],
                                                                  np.linalg.inv(ui)))
    measure = measures.Mahalanobis(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                           v[:, 0],
                                                                           np.linalg.inv(ui)))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[:, 0],
                                                                  vec[:, 0],
                                                                  np.linalg.inv(ui)))


def test_mahalanobis_partial_mapping(mapping_type):
    mapping = mapping_type([0, 1])
    measure = measures.Mahalanobis(mapping=mapping)
    reduced_ui = CovarianceMatrix(np.diag([100, 10]))
    assert measure(state_u, state_v) == \
        distance.mahalanobis([10, 1],
                             [11, 10], np.linalg.inv(reduced_ui))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[mapping, 0],
                                                                  vec[mapping, 0],
                                                                  np.linalg.inv(reduced_ui)))
    mapping = np.array([0, 3])
    reduced_ui = CovarianceMatrix(np.diag([100, 10]))
    measure = measures.Mahalanobis(mapping=mapping)
    assert measure(state_u, state_v) == \
        distance.mahalanobis([10, 1],
                             [11, 2], np.linalg.inv(reduced_ui))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[mapping, 0],
                                                                  vec[mapping, 0],
                                                                  np.linalg.inv(reduced_ui)))

    mapping = mapping_type([0, 1])
    measure = measures.Mahalanobis(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.mahalanobis([10, 1],
                             [11, 10], np.linalg.inv(reduced_ui))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[mapping, 0],
                                                                  vec[mapping, 0],
                                                                  np.linalg.inv(reduced_ui)))
    mapping = np.array([0, 3])
    measure = measures.Mahalanobis(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.mahalanobis([10, 1],
                             [11, 2], np.linalg.inv(reduced_ui))
    result_nm = measure(state_u, state_vm)
    for i, vec in enumerate(vm):
        assert result_nm[i] == pytest.approx(distance.mahalanobis(u[mapping, 0],
                                                                  vec[mapping, 0],
                                                                  np.linalg.inv(reduced_ui)))

    mapping = mapping_type([0, 1])
    mapping2 = np.array([0, 3])
    measure = measures.Mahalanobis(mapping=mapping, mapping2=mapping2)
    assert measure(state_u, state_v) == \
        distance.mahalanobis([10, 1],
                             [11, 2], np.linalg.inv(reduced_ui))

    mapping = mapping_type([0, 1])
    mapping2 = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="mismatch between mapping and mapping2"):
        measures.Mahalanobis(mapping=mapping, mapping2=mapping2)


def test_euclidean_full_mapping(mapping_type):
    mapping = mapping_type(np.arange(len(u)))
    measure = measures.Euclidean(mapping=mapping)
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0])
    measure = measures.Euclidean(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0])


def test_euclidean_partial_mapping(mapping_type):
    mapping = mapping_type([0, 1])
    measure = measures.Euclidean(mapping=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 10])
    mapping = np.array([0, 3])
    measure = measures.Euclidean(mapping=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2])

    mapping = mapping_type([0, 1])
    measure = measures.Euclidean(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 10])
    mapping = np.array([0, 3])
    measure = measures.Euclidean(mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2])

    mapping = mapping_type([0, 1])
    mapping2 = np.array([0, 3])
    measure = measures.Euclidean(mapping=mapping, mapping2=mapping2)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2])


def test_euclideanweighted_full_mapping(mapping_type):
    mapping = mapping_type(np.arange(len(u)))
    weight = np.array([1, 2, 3, 1])
    measure = measures.EuclideanWeighted(weight, mapping=mapping)
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0], weight)
    measure = measures.EuclideanWeighted(weight, mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == distance.euclidean(u[:, 0], v[:, 0], weight)


def test_euclideanweighted_partial_mapping(mapping_type):
    mapping = mapping_type([0, 1])
    weight = np.array([1, 2])
    measure = measures.EuclideanWeighted(weight, mapping=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 10], weight)
    mapping = np.array([0, 3])
    measure = measures.EuclideanWeighted(weight, mapping=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2], weight)

    mapping = mapping_type([0, 1])
    measure = measures.EuclideanWeighted(weight, mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 10], weight)
    mapping = np.array([0, 3])
    measure = measures.EuclideanWeighted(weight, mapping=mapping, mapping2=mapping)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2], weight)

    mapping = np.array([0, 1])
    mapping2 = np.array([0, 3])
    measure = measures.EuclideanWeighted(weight, mapping=mapping, mapping2=mapping2)
    assert measure(state_u, state_v) == \
        distance.euclidean([10, 1], [11, 2], weight)


@pytest.mark.parametrize(
    'measure,result',
    [
        (measures.Mahalanobis(), distance.mahalanobis(u[:, 0], v[:, 0], np.linalg.inv(ui))),
        (measures.Mahalanobis(state_covar_inv_cache_size=0),
         distance.mahalanobis(u[:, 0], v[:, 0], np.linalg.inv(ui))),
        (measures.SquaredMahalanobis(),
         distance.mahalanobis(u[:, 0], v[:, 0], np.linalg.inv(ui))**2),
    ],
    ids=['Mahalanobis', 'Mahalanobis-no-cache', 'SquaredMahalanobis'],
)
def test_mahalanobis_pickle(measure, result):
    assert measure(state_u, state_v) == pytest.approx(result)
    if measure.state_covar_inv_cache_size > 0:
        assert measure._inv_cov.cache_info().currsize == 1

    measure = pickle.loads(pickle.dumps(measure))
    assert measure(state_u, state_v) == pytest.approx(result)
    if measure.state_covar_inv_cache_size > 0:
        assert measure._inv_cov.cache_info().hits == 0  # Cache not pickled currently
        assert measure._inv_cov.cache_info().currsize == 1


def test_kld():

    measure = measures.KLDivergence()

    part_state_a = ParticleState(
        state_vector=StateVectors(np.random.uniform(np.array([[0], [0], [0], [0]]),
                                                    np.array([[20], [2], [20], [2]]),
                                                    size=(4, 100))))
    part_state_b = ParticleState(
        state_vector=StateVectors(np.random.multivariate_normal(np.ravel(u),
                                                                ui,
                                                                100).T))

    part_state_a.log_weight = multivariate_normal.logpdf((part_state_a.state_vector - u).T, cov=ui)
    part_state_b.log_weight = multivariate_normal.logpdf((part_state_b.state_vector - u).T, cov=ui)

    kld = measure(part_state_a, part_state_b)

    # Verify that KLD is not reversible
    assert kld != measure(part_state_b, part_state_a)

    eval_kld = np.sum(np.exp(part_state_a.log_weight)
                      * (part_state_a.log_weight - part_state_b.log_weight))

    assert np.isclose(kld, eval_kld)

    # Verify that if both distributions are the same then KLD is 0
    assert measure(part_state_a, part_state_a) == 0.
    assert measure(part_state_b, part_state_b) == 0.

    # Check errors
    part_state_c = ParticleState(
        state_vector=StateVectors(np.random.uniform(np.array([[0], [0], [0], [0]]),
                                                    np.array([[20], [2], [20], [2]]),
                                                    size=(4, 101))))
    with pytest.raises(ValueError) as e:
        measure(part_state_a, part_state_c)
    assert f'The input sizes are not compatible ' \
           f'({len(part_state_a)} != {len(part_state_c)})' in str(e.value)

    with pytest.raises(NotImplementedError) as e:
        asd_state = ASDState(multi_state_vector=state_u.state_vector,
                             timestamps=[state_u.timestamp],
                             max_nstep=0)
        measure(state_u, asd_state)
    assert 'This measure is currently only compatible with ParticleState or GaussianState types' \
           in str(e.value)


def test_gaussian_kld_no_mapping():

    x1 = StateVector([[10.], [1.], [10.], [1.]])
    cov1 = CovarianceMatrix(np.diag([100., 10., 100., 10.]))

    x2 = StateVector([[11.], [10.], [100.], [2.]])
    cov2 = CovarianceMatrix(np.diag([20., 3., 7., 10.]))

    state1 = GaussianState(x1, cov1, timestamp=t)
    state2 = GaussianState(x2, cov2, timestamp=t)

    # measure function with no mapping
    measure = measures.KLDivergence()

    eval_meas1 = (0.5 * ((np.log(np.linalg.det(state2.covar) / np.linalg.det(state1.covar))) -
                         state1.ndim + (np.trace(np.linalg.inv(state2.covar) @ state1.covar)) +
                         (np.transpose(state2.state_vector - state1.state_vector) @
                          np.linalg.inv(state2.covar) @ (state2.state_vector -
                                                         state1.state_vector)))
                  )

    eval_meas2 = (0.5 * ((np.log(np.linalg.det(state1.covar) / np.linalg.det(state2.covar))) -
                         state2.ndim + (np.trace(np.linalg.inv(state1.covar) @ state2.covar)) +
                         (np.transpose(state1.state_vector - state2.state_vector) @
                          np.linalg.inv(state1.covar) @ (state1.state_vector -
                                                         state2.state_vector)))
                  )

    # Check that measure from u to v is calculated as expected
    assert measure(state1, state2) == eval_meas1

    # Check that measure from v to u is calculated as expected
    assert measure(state2, state1) == eval_meas2

    # Check distance from u to v is not equal to v to u
    assert measure(state1, state2) != measure(state2, state1)


def test_gaussian_kld_partial_mapping():

    x1 = StateVector([[10.], [1.], [10.], [1.]])
    cov1 = CovarianceMatrix(np.diag([100., 10., 100., 10.]))

    x2 = StateVector([[11.], [10.], [100.], [2.]])
    cov2 = CovarianceMatrix(np.diag([20., 3., 7., 10.]))

    state1 = GaussianState(x1, cov1, timestamp=t)
    state2 = GaussianState(x2, cov2, timestamp=t)

    eval_state1 = GaussianState(StateVector([[10.], [10.]]),
                                CovarianceMatrix(np.diag([100., 100.])), timestamp=t)

    eval_state2 = GaussianState(StateVector([[11.], [100.]]),
                                CovarianceMatrix(np.diag([20., 7.])), timestamp=t)

    eval_meas1 = (0.5 * ((np.log(np.linalg.det(eval_state2.covar) /
                                 np.linalg.det(eval_state1.covar))) -
                         eval_state1.ndim +
                         (np.trace(np.linalg.inv(eval_state2.covar) @ eval_state1.covar)) +
                         (np.transpose(eval_state2.state_vector - eval_state1.state_vector) @
                          np.linalg.inv(eval_state2.covar) @ (eval_state2.state_vector -
                                                              eval_state1.state_vector)))
                  )

    eval_meas2 = (0.5 * ((np.log(np.linalg.det(eval_state1.covar) /
                                 np.linalg.det(eval_state2.covar))) -
                         eval_state2.ndim +
                         (np.trace(np.linalg.inv(eval_state1.covar) @ eval_state2.covar)) +
                         (np.transpose(eval_state1.state_vector - eval_state2.state_vector) @
                          np.linalg.inv(eval_state1.covar) @ (eval_state1.state_vector -
                                                              eval_state2.state_vector)))
                  )

    measure = measures.KLDivergence(mapping=[0, 2])

    # Check that measure from u to v is calculated as expected
    assert measure(state1, state2) == eval_meas1

    # Check that measure from v to u is calculated as expected
    assert measure(state2, state1) == eval_meas2

    # Check distance from u to v is not equal to v to u
    assert measure(state1, state2) != measure(state2, state1)


def test_gaussian_kld_different_mappings():

    x1 = StateVector([[10.], [1.], [10.], [1.]])
    cov1 = CovarianceMatrix(np.diag([100., 10., 100., 10.]))

    x2 = StateVector([[11.], [10.], [100.], [2.]])
    cov2 = CovarianceMatrix(np.diag([20., 3., 7., 10.]))

    state1 = GaussianState(x1, cov1, timestamp=t)
    state2 = GaussianState(x2, cov2, timestamp=t)

    eval_state1 = GaussianState(StateVector([[10.], [10.]]),
                                CovarianceMatrix(np.diag([100., 100.])), timestamp=t)

    eval_state2 = GaussianState(StateVector([[10.], [2.]]),
                                CovarianceMatrix(np.diag([3., 10.])), timestamp=t)

    eval_meas1 = (0.5 * ((np.log(np.linalg.det(eval_state2.covar) /
                                 np.linalg.det(eval_state1.covar))) -
                         eval_state1.ndim +
                         (np.trace(np.linalg.inv(eval_state2.covar) @ eval_state1.covar)) +
                         (np.transpose(eval_state2.state_vector - eval_state1.state_vector) @
                          np.linalg.inv(eval_state2.covar) @ (eval_state2.state_vector -
                                                              eval_state1.state_vector)))
                  )

    eval_meas2 = (0.5 * ((np.log(np.linalg.det(eval_state1.covar) /
                                 np.linalg.det(eval_state2.covar))) -
                         eval_state2.ndim +
                         (np.trace(np.linalg.inv(eval_state1.covar) @ eval_state2.covar)) +
                         (np.transpose(eval_state1.state_vector - eval_state2.state_vector) @
                          np.linalg.inv(eval_state1.covar) @ (eval_state1.state_vector -
                                                              eval_state2.state_vector)))
                  )

    measure1 = measures.KLDivergence(mapping=[0, 2], mapping2=[1, 3])
    measure2 = measures.KLDivergence(mapping=[1, 3], mapping2=[0, 2])

    # Check that measure from u to v is calculated as expected
    measurement1 = measure1(state1, state2)
    assert measurement1 == eval_meas1

    # Check that measure from v to u is calculated as expected
    measurement2 = measure2(state2, state1)
    assert measurement2 == eval_meas2

    # Check distance from u to v is not equal to v to u
    assert measure1(state1, state2) != measure2(state2, state1)


def test_gaussian_kld_raise_errors():

    x1 = StateVector([[10.], [1.], [10.], [1.], [10.], [1.]])
    cov1 = CovarianceMatrix(np.diag([100., 10., 100., 10., 20., 40.]))

    x2 = StateVector([[11.], [10.], [100.], [2.]])
    cov2 = CovarianceMatrix(np.diag([20., 3., 7., 10.]))

    state1 = GaussianState(x1, cov1, timestamp=t)
    state2 = GaussianState(x2, cov2, timestamp=t)

    measure = measures.KLDivergence()

    with pytest.raises(ValueError):
        measure(state1, state2)


def test_angular_difference():
    state1 = State(StateVector([[1.], [0.]]))
    state2 = State(StateVector([[0.], [1.]]))
    measure = measures.AngularDifference(mapping=[0, 1])

    result = measure(state1, state2)

    assert isinstance(result, Angle)
    assert float(result) == pytest.approx(-np.pi / 2)


def test_angular_difference_no_mapping():
    with pytest.raises(TypeError):
        measures.AngularDifference()


def test_angular_difference_with_ambiguity():
    state = State(StateVector([0., 1.]))
    state1 = State(StateVector([1., 1.]))
    state2 = State(StateVector([-1., 1.]))
    measure = measures.AngularDifferenceWithLeftRightAmbiguity(mapping=[0, 1])

    result1 = measure(state, state1)
    result2 = measure(state, state2)

    assert isinstance(result1, Angle)
    assert isinstance(result2, Angle)
    assert float(result1) == float(result2)


def test_angular_difference_wrong_mapping():
    with pytest.raises(IndexError):
        measures.AngularDifference(mapping=[1, 2, 3])
