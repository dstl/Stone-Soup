"""
Communication-aware fusion of labelled Bernoulli posteriors
===========================================================

Four wildlife monitoring stations exchange estimates of radio-tagged animals along a
river. A tag ID provides a common label. A station may miss a tag or report an
absent tag, and its measurement stream can lose individual reports before the local
update. All stations can exchange the resulting posteriors with their graph neighbours.

The Balanced method of Lang, Chen and Wo [1]_ allocates separate weights to the spatial
and existence parts of a labelled multi-Bernoulli (LMB) posterior. Here each conditional
position density is a single Gaussian, so its geometric pool and overlap integral are
analytic. We compare one synchronous round of Balanced and Fixed Metropolis fusion on
identical local posteriors, under both heterogeneous packet loss and ideal delivery.
This isolates the fusion layer. The example uses independent scan priors, known IDs,
and a scalar tag observation model in place of a recursive multi-object tracker.

.. [1] H. Lang, J. Chen and T. Wo, "Communication-aware adaptive weights for
   consensus-oriented distributed KLA-based LMB fusion", *Information Fusion*,
   vol. 139, Part B, 104907 (2027). https://doi.org/10.1016/j.inffus.2026.104907
"""

# %%
# Generate measurements and delivery draws
# ----------------------------------------
# Three IDs are registered. The first animal is always present, the second enters
# and leaves the region, and the third ID can only produce false reports. Each station
# generates at most one report per ID per scan. False positions follow the spatial
# prior predictive distribution. A report therefore updates existence by the ratio of
# detection to false-report probabilities, and updates position by Gaussian conditioning.

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

from stonesoup.functions.lmb import Bernoulli, balanced_weights, fuse_lmb
from stonesoup.metricgenerator.ospametric import OSPAMetric
from stonesoup.types.state import GaussianState, State

LABELS = ("A", "B", "C")
PRIOR_MEAN = np.array([25., 65., 105.])  # m, centre of each tag's home range
PRIOR_VARIANCE = 15.**2  # m²
PRIOR_EXISTENCE = 0.45
DETECTION_PROB = np.array([0.70, 0.85, 0.90, 0.75])
FALSE_REPORT_PROB = 0.08
MEASUREMENT_SD = np.array([8., 5., 3., 7.])  # m
LOSS = np.array([0.15, 0., 0.45, 0.65])  # station 1 has a wired measurement link
# Closed undirected neighbourhoods. The wired station belongs to every neighbourhood.
NEIGHBOURS = ((0, 1, 2), (0, 1, 2, 3), (0, 1, 2), (1, 3))
METRIC_NAMES = ("Network OSPA (m)", "Dispersion (animals)", "Truth OSPA (m)")


def simulate_reports(seed=20261201, scans=48):
    """Draw the ground truth, raw reports (NaN for a miss), and delivery uniforms."""
    rng = np.random.default_rng(seed)
    time = np.arange(scans)
    position = PRIOR_MEAN + 9 * np.sin(time[:, None] / 7 + np.arange(len(LABELS)))
    present = np.zeros_like(position, dtype=bool)
    present[:, 0] = True
    present[scans // 4:3 * scans // 4, 1] = True
    shape = (scans, len(NEIGHBOURS), len(LABELS))
    hit_probability = np.where(present[:, None, :], DETECTION_PROB[:, None], FALSE_REPORT_PROB)
    hit = rng.random(shape) < hit_probability
    centre = np.where(present, position, PRIOR_MEAN)[:, None, :]
    noise_sd = np.where(present[:, None, :], MEASUREMENT_SD[:, None],
                        np.sqrt(PRIOR_VARIANCE + MEASUREMENT_SD[:, None]**2))
    reports = np.where(hit, centre + noise_sd * rng.standard_normal(shape), np.nan)
    truth = [[State([value]) for value in row[mask]] for row, mask in zip(position, present)]
    return truth, reports, rng.random(shape)


# %%
# Construct the local posteriors
# ------------------------------
# Each scan starts with the same independent Bernoulli priors at every station.
# With nominal loss probability q, a delivered hit has probabilities
# (1-q) P_D and (1-q) P_F under presence and absence. For a miss we use their
# complements. No local posterior has access to the ground truth. Packet counters
# are measured per station and per scan. An empty raw stream carries no dropped
# packets. A non-empty stream that loses every report has zero realised delivery
# quality. The posterior exchange has no node outages in either link condition.

def local_posteriors(reports, loss):
    """Condition each station's common-label prior on its delivered reports."""
    posteriors = []
    for sensor, values in enumerate(reports):
        received = np.isfinite(values)
        hit_given_present = (1 - loss[sensor]) * DETECTION_PROB[sensor]
        hit_given_absent = (1 - loss[sensor]) * FALSE_REPORT_PROB
        present_mass = PRIOR_EXISTENCE * np.where(
            received, hit_given_present, 1 - hit_given_present)
        absent_mass = (1 - PRIOR_EXISTENCE) * np.where(
            received, hit_given_absent, 1 - hit_given_absent)
        existence = present_mass / (present_mass + absent_mass)
        gain = PRIOR_VARIANCE / (PRIOR_VARIANCE + MEASUREMENT_SD[sensor]**2)
        means = np.where(received, PRIOR_MEAN + gain * (values - PRIOR_MEAN), PRIOR_MEAN)
        variance = np.where(received, (1 - gain) * PRIOR_VARIANCE, PRIOR_VARIANCE)
        posteriors.append({label: Bernoulli(r, GaussianState([m], [[v]]))
                           for label, r, m, v in zip(LABELS, existence, means, variance)})
    return posteriors


# %%
# How Balanced assigns weights
# ----------------------------
# For each station :math:`j`, let :math:`C_j` be the reciprocal of the mean covariance
# trace across its labels (with machine epsilon in the denominator). Let :math:`D_j`
# be the fraction of attempted measurements actually delivered, or one for an empty
# stream. The existence cue gives more influence to labels with high probability.
#
# .. math::
#
#    E_j = 0.85 + 0.15 \left(
#      \frac{\sum_\ell r_{j\ell}|2r_{j\ell}-1|}
#           {\epsilon + \sum_\ell r_{j\ell}}\right)^2 .
#
# Write :math:`J_{ij}` for the Jaccard overlap of the two closed neighbourhoods, and
# :math:`R_j=(0.25+0.75(1-q_j))^{0.30}` for the prior derived from nominal loss
# :math:`q_j`. At receiver :math:`i`, the unnormalised Balanced scores are
#
# .. math::
#
#    s^x_{ij} &= C_j D_j E_j^{0.5} [(1+J_{ij})R_j]^{0.45},\\
#    s^r_{ij} &= C_j^{0.85} D_j E_j [(1+0.5(1-J_{ij}))R_j]^{0.08}.
#
# For each branch, normalise over available neighbours, mix 70% of the previous row
# with 30% of the current row, clip active entries from below at 0.05, and normalise
# again. For a label with conditional densities :math:`p_j`, the spatial weights
# define :math:`Z=\int \prod_j p_j(x)^{w^x_{ij}}dx`. The pooled density is this
# product divided by :math:`Z`. Its overlap also changes the fused existence odds.
#
# .. math::
#
#    \operatorname{logit} r_{\rm fused}
#      = \log Z + \sum_j w^r_{ij}\operatorname{logit}r_j .
#
# When both branches use the same weights this gives the usual single KLA of the
# aligned LMBs. Distinct rows let the two branches respond differently to reliability.

def graph_rows():
    """Return the Metropolis rows and closed-neighbourhood Jaccard coefficients."""
    rows, overlaps = [], []
    for receiver, neighbours in enumerate(NEIGHBOURS):
        weights = np.array([0. if peer == receiver else
                            1 / (1 + max(len(neighbours), len(NEIGHBOURS[peer])))
                            for peer in neighbours])
        weights[neighbours.index(receiver)] = 1 - np.sum(weights)
        rows.append(weights)
        local = set(neighbours)
        overlaps.append(np.array([len(local.intersection(NEIGHBOURS[peer])) /
                                  len(local.union(NEIGHBOURS[peer])) for peer in neighbours]))
    return rows, overlaps


# %%
# Score agreement and accuracy separately
# ---------------------------------------
# The cardinality of an LMB is a sum of independent Bernoulli variables. We
# convolve their two-point distributions, choose the smallest mode if tied, and
# select that many labels of highest existence. Network OSPA averages the distance
# between every unordered pair of station estimates. Count dispersion averages
# absolute deviation from the median extracted node count, in animals. Truth OSPA compares
# each station to the actual animals. Both OSPA metrics ignore tag names and use
# a 20 m cutoff with order 1. Each reported value averages over scans.

def extract(posterior):
    """Extract conditional means at the MAP cardinality."""
    components = sorted(posterior.values(), key=lambda item: item.existence_probability,
                        reverse=True)
    cardinality = np.array([1.])
    for item in components:
        r = item.existence_probability
        cardinality = np.convolve(cardinality, [1 - r, r])
    return [item.state for item in components[:np.argmax(cardinality)]]


def scan_metrics(estimates, truth, ospa):
    """Return pairwise agreement, count dispersion and mean truth error for a scan."""
    def distance(left, right):
        # The two-empty-set distance is defined although there is no state timestamp.
        return ospa.compute_OSPA_distance(left, right).value if left or right else 0.

    counts = np.array([len(points) for points in estimates])
    return [np.mean([distance(a, b) for a, b in combinations(estimates, 2)]),
            np.mean(np.abs(counts - np.median(counts))),
            np.mean([distance(points, truth) for points in estimates])]


def compare(truth, raw, uniforms, loss):
    """Run the paired policies on the same realised measurement delivery trajectory."""
    hits = np.isfinite(raw)
    received = hits & (uniforms >= loss[None, :, None])
    reports = np.where(received, raw, np.nan)
    delivered = received.sum(axis=2)
    dropped = hits.sum(axis=2) - delivered
    available = np.ones(len(NEIGHBOURS), dtype=bool)
    rows, overlaps = graph_rows()
    previous = [(row, row) for row in rows]
    ospa = OSPAMetric(p=1, c=20)
    series = {"Fixed Metropolis": [], "Balanced": []}
    for step, observations in enumerate(reports):
        local = local_posteriors(observations, loss)
        fixed, balanced = [], []
        for node, neighbours in enumerate(NEIGHBOURS):
            index = list(neighbours)
            inputs = [local[peer] for peer in neighbours]
            wx, wr = balanced_weights(inputs, delivered[step, index], dropped[step, index],
                                      available[index], overlaps[node], loss[index],
                                      previous[node])
            previous[node] = wx, wr
            balanced.append(extract(fuse_lmb(inputs, wx, wr)))
            fixed.append(extract(fuse_lmb(inputs, rows[node], rows[node])))
        for name, estimates in (("Fixed Metropolis", fixed), ("Balanced", balanced)):
            series[name].append(scan_metrics(estimates, truth[step], ospa))
    fully_lost = (delivered == 0) & (dropped > 0)
    counts = int(delivered.sum()), int(dropped.sum()), int(fully_lost.sum())
    return {name: np.mean(values, axis=0) for name, values in series.items()}, counts


# %%
# Run both link conditions
# ------------------------
# We draw raw data once. Within each link condition both policies receive the
# same local posteriors, packet counts and topology. Weight smoothing starts
# from the Fixed Metropolis row and carries over between scans. Fused posteriors
# are scored immediately, without feeding the result back into the next scan.

def main():
    """Run the fixed-seed example and plot its scan-mean metrics."""
    truth, raw, uniforms = simulate_reports()
    results = {}
    for name, loss in (("Heterogeneous", LOSS), ("Ideal", np.zeros_like(LOSS))):
        results[name], (delivered, dropped, fully_lost) = compare(truth, raw, uniforms, loss)
        print(f"{name}: {delivered} delivered, {dropped} dropped, "
              f"{fully_lost} non-empty station-scans lost every report")
        print(f"{'Policy':18s}" + "".join(f"{metric:>22s}" for metric in METRIC_NAMES))
        for policy, values in results[name].items():
            print(f"{policy:18s}" + "".join(f"{value:22.4f}" for value in values))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for column, axis in enumerate(axes):
        x = np.arange(len(results))
        for policy, offset in (("Fixed Metropolis", -0.18), ("Balanced", 0.18)):
            axis.bar(x + offset, [values[policy][column] for values in results.values()],
                     width=0.36, label=policy)
        axis.set_xticks(x, results.keys())
        axis.set_title(METRIC_NAMES[column])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2)
    if fig.canvas.required_interactive_framework:
        plt.show()


if __name__ == "__main__":
    main()
