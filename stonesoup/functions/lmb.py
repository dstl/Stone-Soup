"""Fusion of aligned labelled multi-Bernoulli posteriors.

The Balanced operating point follows H. Lang, J. Chen and T. Wo,
"Communication-aware adaptive weights for consensus-oriented distributed
KLA-based LMB fusion", Information Fusion 139(B), 104907,
https://doi.org/10.1016/j.inffus.2026.104907.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit

from . import gm_reduce_single
from ..types.mixture import GaussianMixture
from ..types.state import GaussianState


def _validate_gaussian(state):
    mean = np.asarray(state.mean)
    covar = np.asarray(state.covar)
    if (mean.size == 0 or covar.shape != (mean.size, mean.size)
            or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covar))
            or not np.allclose(covar, covar.T, rtol=1e-12, atol=0)):
        raise ValueError("Expected finite Gaussian moments and a symmetric covariance")
    try:
        np.linalg.cholesky(covar)
    except np.linalg.LinAlgError as error:
        raise ValueError("Covariance must be positive definite") from error


@dataclass(frozen=True)
class Bernoulli:
    """Existence probability and conditional spatial density of one label.

    Parameters
    ----------
    existence_probability : float
        Probability that the object with this label exists.
    state : GaussianState or GaussianMixture
        Conditional on existence. A mixture is projected to its first two
        moments on construction. Its component weights describe location.
        The enclosing posterior dictionary supplies the physical label.
    """

    existence_probability: float
    state: GaussianState

    def __post_init__(self):
        if not 0 <= self.existence_probability <= 1:
            raise ValueError("Existence probability must be in [0, 1]")
        if not isinstance(self.state, GaussianState):
            raise TypeError("Expected a GaussianState or GaussianMixture for the spatial density")
        if isinstance(self.state, GaussianMixture):
            mixture = self.state
            weights = np.asarray(mixture.weights, dtype=float)
            if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
                    or not np.any(weights > 0)):
                raise ValueError("A mixture needs finite nonnegative weights with positive mass")
            if len({(component.ndim, component.timestamp) for component in mixture}) != 1:
                raise ValueError("Mixture components must share one dimension and timestamp")
            for component in mixture:
                _validate_gaussian(component)
            mean, covar = gm_reduce_single(mixture.means, mixture.covars, weights)
            object.__setattr__(self, 'state', GaussianState(mean, covar, mixture.timestamp))
        _validate_gaussian(self.state)


def _check_frame(posteriors, indices):
    frames = {(component.state.ndim, component.state.timestamp)
              for j in indices for component in posteriors[j].values()}
    if len(frames) > 1:
        raise ValueError("Contributing components must share one state dimension and timestamp")


def _vector(values, size):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError("Expected a finite vector with one entry per neighbour")
    return vector


def _simplex(values, size):
    weights = _vector(values, size)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1, rtol=1e-10, atol=1e-12):
        raise ValueError("Weights must be nonnegative and sum to one")
    return weights / weights.sum()


def _stabilise(scores, active, previous):
    def normalise(values):
        masked = np.where(active, values, 0)
        total = masked.sum()
        return masked / total if total > 0 else active / active.sum()

    weights = normalise(scores)
    if previous is not None:
        history = _simplex(previous, len(active))
        weights = normalise(0.7 * history + 0.3 * weights)
    return normalise(np.maximum(weights, 0.05))


def balanced_weights(posteriors, delivered, dropped, available, overlap,
                     nominal_drop=None, previous=None):
    """Calculate the spatial and existence weights at one receiving node.

    Parameters
    ----------
    posteriors : sequence of dict
        One measurement-updated posterior per neighbour, including the
        receiver. Each maps labels to :class:`Bernoulli` components at a
        common time and in the same coordinate system.
    delivered, dropped : array_like
        Counts of measurements delivered and lost in each stream at this
        step. An empty stream has neutral delivery quality.
    available : array_like of bool
        Hard availability mask in the same order. At least one entry must be
        true. A sampled stream can be active even when every measurement drops.
    overlap : array_like
        Jaccard overlaps of the receiver's closed neighbourhood with each
        neighbour's closed neighbourhood. Include the receiver's self-overlap.
    nominal_drop : array_like, optional
        Configured long-run drop probabilities for the same streams. Omit
        for a neutral nominal reliability prior.
    previous : pair of array_like, optional
        Previous spatial and existence weights in the same neighbour order.
        Omit to initialise from current evidence. The paper experiment seeds
        both branches with the receiver's fixed Metropolis row.

    Returns
    -------
    spatial_weights, existence_weights : numpy.ndarray
        Two probability vectors shared by all labels at this receiver.
    """
    size = len(posteriors)
    mask = _vector(available, size)
    if not np.all((mask == 0) | (mask == 1)) or not np.any(mask):
        raise ValueError("A binary mask must include at least one available neighbour")
    active = mask.astype(bool)
    _check_frame(posteriors, np.flatnonzero(active))
    delivered = _vector(delivered, size)
    dropped = _vector(dropped, size)
    if any(np.any((counts < 0) | (counts != np.floor(counts)))
           for counts in (delivered, dropped)):
        raise ValueError("Measurement counts must be nonnegative integers")
    attempts = delivered + dropped
    delivery = np.divide(delivered, attempts, out=np.ones(size), where=attempts > 0)
    overlap = _vector(overlap, size)
    nominal = np.zeros(size) if nominal_drop is None else _vector(nominal_drop, size)
    if np.any((overlap < 0) | (overlap > 1) | (nominal < 0) | (nominal > 1)):
        raise ValueError("Neighbourhood overlaps and drop probabilities must be in [0, 1]")

    concentration = np.zeros(size)
    confidence = np.ones(size)
    eps = np.finfo(float).eps
    for j in np.flatnonzero(active):
        components = posteriors[j].values()
        if components:
            traces = [np.trace(component.state.covar) for component in components]
            concentration[j] = 1 / (eps + np.mean(traces))
            r = np.array([float(component.existence_probability) for component in components])
            certainty = np.dot(r, np.abs(2 * r - 1)) / (eps + r.sum())
            confidence[j] = 0.85 + 0.15 * certainty**2

    # Geometric interpolation of the shared and dedicated scores, with
    # eta_x = 0.5 and eta_r = 0.15. Neighbourhood-wide scale factors from
    # unit-mean prior normalisation cancel when each branch is normalised.
    reliability = (0.25 + 0.75 * (1 - nominal))**0.30
    spatial = (concentration * delivery * confidence**0.5
               * ((1 + overlap) * reliability)**0.45)
    existence = (concentration**0.85 * delivery * confidence
                 * ((1 + 0.5 * (1 - overlap)) * reliability)**0.08)
    prev_x, prev_r = (None, None) if previous is None else previous
    return _stabilise(spatial, active, prev_x), _stabilise(existence, active, prev_r)


def _spatial_product(states, weights):
    """Return Gaussian product moments and log integral for one label."""
    means = np.stack([np.asarray(state.mean, dtype=float).ravel() for state in states])
    # Work relative to a local origin to preserve small separations at large
    # absolute coordinates. The log-overlap uses residuals at the fused mean.
    offsets = means - means[0]
    identity = np.eye(means.shape[1])
    factors = [cho_factor(np.asarray(state.covar), lower=True) for state in states]
    precisions = np.stack([cho_solve(factor, identity) for factor in factors])
    precision = np.einsum('i,ijk->jk', weights, precisions)
    factor = cho_factor(precision, lower=True)
    covariance = cho_solve(factor, identity)
    covariance = (covariance + covariance.T) / 2
    offset = cho_solve(factor, np.einsum('i,ijk,ik->j', weights, precisions, offsets))
    residuals = offsets - offset
    scatter = np.einsum('i,ij,ijk,ik->', weights, residuals, precisions, residuals)
    log_dets = [2 * np.log(chol.diagonal()).sum() for chol, _ in factors]
    log_det_fused = -2 * np.log(factor[0].diagonal()).sum()
    log_overlap = (log_det_fused - np.dot(weights, log_dets) - scatter) / 2
    state = GaussianState(means[0] + offset, covariance, states[0].timestamp)
    return state, log_overlap


def fuse_lmb(posteriors, spatial_weights, existence_weights):
    """Fuse aligned LMB components with a moment-projected geometric average.

    Parameters
    ----------
    posteriors : sequence of dict
        Label-to-:class:`Bernoulli` maps. Contributing neighbours must agree
        on label identities, time and coordinates. Dictionary order may differ.
        An empty dict at every contributing neighbour represents an empty LMB.
    spatial_weights, existence_weights : array_like
        Nonnegative unit-sum vectors over the same neighbours. The spatial
        weights determine both Gaussian moments and the spatial overlap. The
        existence weights combine the Bernoulli log odds.

    Returns
    -------
    dict
        A :class:`Bernoulli` with a single Gaussian state for each input label.

    Raises
    ------
    ValueError
        For unaligned label sets, incompatible state times or dimensions, or
        an undefined product of mutually exclusive certain presence and absence.
    """
    wx = _simplex(spatial_weights, len(posteriors))
    wr = _simplex(existence_weights, len(posteriors))
    contributing = np.flatnonzero((wx > 0) | (wr > 0))
    _check_frame(posteriors, contributing)
    labels = posteriors[contributing[0]].keys()
    if any(posteriors[j].keys() != labels for j in contributing):
        raise ValueError("Contributing neighbours must supply the same label set")

    result = {}
    for label in labels:
        spatial_states = [posteriors[j][label].state for j in np.flatnonzero(wx)]
        state, log_overlap = _spatial_product(spatial_states, wx[wx > 0])
        r = np.array([float(posteriors[j][label].existence_probability)
                      for j in np.flatnonzero(wr)])
        if np.any(r == 0) and np.any(r == 1):
            raise ValueError("Certain presence and absence give a zero-mass product")
        probability = expit(log_overlap + np.dot(wr[wr > 0], logit(r)))
        result[label] = Bernoulli(probability, state)
    return result
