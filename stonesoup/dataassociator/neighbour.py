import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment

from .base import DataAssociator
from ..base import Property
from ..hypothesiser import Hypothesiser
from ..types.orderedset import OrderedSet
from ..types.hypothesis import JointHypothesis, ProbabilityHypothesis


def _replace_infinite_missed_costs(costs, rows, missed, n_rows):
    """Replace infinite missed detection costs with a finite cost.

    Costs are distances, or negative log probabilities. The default missed distance of
    :class:`~.DistanceHypothesiser` is infinite, as is the negative log of a zero missed
    detection probability (e.g. :class:`~.PDAHypothesiser` with probabilities of
    detection and gating of one). As a result, the total cost of every joint hypothesis
    containing a missed detection is also infinite, such that these joint hypotheses
    cannot be distinguished from one another, or are infeasible for an assignment
    algorithm. This affects any association where a missed detection is unavoidable, such
    as when there are more tracks than (gated) detections.

    Infinite missed detection costs are therefore replaced with a cost greater than the
    total finite cost of any joint hypothesis, such that a joint hypothesis with fewer
    missed detections is always preferred, whilst allowing joint hypotheses with equal
    numbers of missed detections to be compared. Every joint hypothesis has exactly one
    hypothesis per track, so shifting all costs by the least finite cost, making them
    non-negative, changes the total cost of every joint hypothesis equally. The total
    (shifted) finite cost of any joint hypothesis is then at most the sum over tracks of
    each track's greatest (shifted) finite cost. The replacement is double this, as a
    margin for rounding, or one where it is zero (all finite costs being equal). Costs are
    shifted, rather than the replacement offset by the least finite cost, as the margin
    could otherwise be lost to rounding where the least finite cost is large. Infinite
    costs of detections are unchanged.

    Note this modifies `costs` in place (shifting them, if any are replaced), rather than
    the hypotheses.

    Parameters
    ----------
    costs : :class:`numpy.ndarray` of float
        Cost of each hypothesis
    rows : :class:`numpy.ndarray` of int
        Index of the track of each hypothesis
    missed : :class:`numpy.ndarray` of bool
        Whether each hypothesis is a missed detection
    n_rows : int
        Number of tracks

    Returns
    -------
    bool
        Whether any costs were replaced
    """
    infinite_missed = missed & np.isposinf(costs)
    if not np.any(infinite_missed):
        return False

    finite = np.isfinite(costs)
    if np.any(finite):
        costs -= costs[finite].min()
        track_max_costs = np.full(n_rows, -np.inf)
        np.maximum.at(track_max_costs, rows[finite], costs[finite])
        max_total_cost = np.sum(track_max_costs[np.isfinite(track_max_costs)])
        costs[infinite_missed] = 2*max_total_cost if max_total_cost > 0 else 1
    else:
        # Any finite cost will do
        costs[infinite_missed] = 0
    return True


class NearestNeighbour(DataAssociator):
    """Nearest Neighbour Associator

    Scores and associates detections to a predicted state using the Nearest
    Neighbour method.
    """

    hypothesiser: Hypothesiser = Property(
        doc="Generate a set of hypotheses for each prediction-detection pair")

    def associate(self, tracks, detections, timestamp, **kwargs):

        # Generate a set of hypotheses for each track on each detection
        hypotheses = self.generate_hypotheses(tracks, detections, timestamp, **kwargs)

        # Only associate tracks with one or more hypotheses
        associate_tracks = OrderedSet(track
                                      for track, track_hypotheses in hypotheses.items()
                                      if track_hypotheses)

        associations = {}
        associated_measurements = set()
        while associate_tracks > associations.keys():
            # Define a 'greedy' association
            best_hypothesis = None
            for track in associate_tracks - associations.keys():
                for hypothesis in hypotheses[track]:
                    # A measurement may only be associated with a single track
                    if hypothesis.measurement in associated_measurements:
                        continue
                    # best_hypothesis is 'greater than' other
                    if (best_hypothesis is None
                            or hypothesis > best_hypothesis):
                        best_hypothesis = hypothesis
                        best_hypothesis_track = track

            associations[best_hypothesis_track] = best_hypothesis
            if best_hypothesis:
                associated_measurements.add(best_hypothesis.measurement)

        return associations


class GlobalNearestNeighbour(DataAssociator):
    """Global Nearest Neighbour Associator

    Scores and associates detections to a predicted state using the Global
    Nearest Neighbour method, assuming a distance-based hypothesis score.

    Note
    ----
    Infinite missed detection distances (the default of :class:`~.DistanceHypothesiser`)
    are treated as a distance greater than the total finite distance of any joint
    hypothesis, so that joint hypotheses including a missed detection remain comparable,
    whilst those with fewer missed detections are preferred. Similarly, zero missed
    detection probabilities (e.g. :class:`~.PDAHypothesiser` with probabilities of
    detection and gating of one) are treated as a probability less than the (non-zero)
    probability of any joint hypothesis. The hypotheses themselves are not modified.
    """

    hypothesiser: Hypothesiser = Property(
        doc="Generate a set of hypotheses for each prediction-detection pair")

    def associate(self, tracks, detections, timestamp, **kwargs):

        # Generate a set of hypotheses for each track on each detection
        hypotheses = self.generate_hypotheses(tracks, detections, timestamp, **kwargs)

        # Link hypotheses into a set of joint_hypotheses and evaluate
        joint_hypotheses = self.enumerate_joint_hypotheses(hypotheses)

        # Cost (distance, or negative log probability) of each hypothesis, keyed by
        # identity, so that infinite missed detection costs can be replaced without
        # modifying the hypotheses
        hypothesis_ids, costs, rows, missed = [], [], [], []
        for i, track_hypotheses in enumerate(hypotheses.values()):
            for hypothesis in track_hypotheses:
                hypothesis_ids.append(id(hypothesis))
                costs.append(-np.log(hypothesis.probability)
                             if isinstance(hypothesis, ProbabilityHypothesis)
                             else hypothesis.distance)
                rows.append(i)
                missed.append(not hypothesis)
        costs = np.asarray(costs, dtype=float)

        if _replace_infinite_missed_costs(
                costs, np.asarray(rows, dtype=int), np.asarray(missed, dtype=bool),
                len(hypotheses)):
            hypothesis_costs = dict(zip(hypothesis_ids, costs.tolist()))
            associations = min(
                joint_hypotheses,
                key=lambda joint_hypothesis: sum(
                    hypothesis_costs[id(hypothesis)]
                    for hypothesis in joint_hypothesis.values()))
        else:
            associations = max(joint_hypotheses)

        return associations

    @staticmethod
    def isvalid(joint_hypothesis):
        """Determine whether a joint_hypothesis is valid.

        Check the set of hypotheses that define a joint hypothesis to ensure a
        single detection is not associated to more than one track.

        Parameters
        ----------
        joint_hypothesis : :class:`JointHypothesis`
            A set of hypotheses linking each prediction to a single detection

        Returns
        -------
        bool
            Whether joint_hypothesis is a valid set of hypotheses
        """

        number_hypotheses = len(joint_hypothesis)
        unique_hypotheses = len(
            {hyp.measurement for hyp in joint_hypothesis if hyp})
        number_null_hypotheses = sum(not hyp for hyp in joint_hypothesis)

        # joint_hypothesis is invalid if one detection is assigned to more than
        # one prediction. Multiple missed detections are valid.
        if unique_hypotheses + number_null_hypotheses == number_hypotheses:
            return True
        else:
            return False

    @classmethod
    def enumerate_joint_hypotheses(cls, hypotheses):
        """Enumerate the possible joint hypotheses.

        Create a list of all possible joint hypotheses from the individual
        hypotheses and determine whether each is valid.

        Parameters
        ----------
        hypotheses : dict of :class:`~.Track`: :class:`~.Hypothesis`
            A list of all hypotheses linking predictions to detections,
            including missed detections

        Returns
        -------
        joint_hypotheses : list of :class:`JointHypothesis`
            A list of all valid joint hypotheses with a score on each
        """

        # Create a list of dictionaries of valid track-hypothesis pairs
        joint_hypotheses = [
            JointHypothesis({
                track: hypothesis
                for track, hypothesis in zip(hypotheses, joint_hypothesis)})
            for joint_hypothesis in itertools.product(*hypotheses.values())
            if cls.isvalid(joint_hypothesis)]

        return joint_hypotheses


class GNNWith2DAssignment(DataAssociator):
    """Global Nearest Neighbour Associator

    Associates detections to a predicted state using the
    Global Nearest Neighbour method, utilising a 2D matrix of
    distances and a "shortest path" assignment algorithm.

    For distance based hypotheses the sum of distances is minimised. For probability
    based hypotheses the product of probabilities (the joint probability) is maximised,
    by maximising the sum of log probabilities, consistent with
    :class:`~.GlobalNearestNeighbour`.

    Note
    ----
    Infinite missed detection distances (the default of :class:`~.DistanceHypothesiser`)
    are treated as a distance greater than the total finite distance of any assignment,
    so that an assignment including a missed detection remains feasible, whilst those
    with fewer missed detections are preferred. Similarly, zero missed detection
    probabilities (e.g. :class:`~.PDAHypothesiser` with probabilities of detection and
    gating of one) are treated as a probability less than the (non-zero) probability of
    any assignment. The hypotheses themselves are not modified.
    """

    hypothesiser: Hypothesiser = Property(
        doc="Generate a set of hypotheses for each prediction-detection pair")

    def associate(self, tracks, detections, timestamp, **kwargs):
        """Associate a set of detections with predicted states.

        Parameters
        ----------
        tracks : set of :class:`Track`
            Current tracked objects
        detections : set of :class:`Detection`
            Retrieved measurements
        timestamp : datetime.datetime
            Detection time to predict to

        Returns
        -------
        dict
            Key value pair of tracks with associated detection
        """

        # Generate a set of hypotheses for each track on each detection
        hypotheses = self.generate_hypotheses(tracks, detections, timestamp, **kwargs)

        # Create dictionary for associations
        associations = {}

        # Extract detected tracks
        detected_tracks = [track
                           for track, track_hypotheses in hypotheses.items()
                           if any(track_hypotheses)]

        # Store associations for undetected/missed tracks
        # NOTE: It is assumed that if a track is undetected/missed, then it
        #       will only have a single missed detection hypothesis
        detected_tracks_set = set(detected_tracks)
        for track, track_hypotheses in hypotheses.items():
            if track not in detected_tracks_set and track_hypotheses:
                associations[track] = track_hypotheses[0]

        # No need to perform data association if all tracks are missed
        if not detected_tracks:
            return associations

        # Locate each detection's column once, rather than searching the list per hypothesis
        n_detections = len(detections)
        detection_index = {detection: k for k, detection in enumerate(detections)}

        # Single pass over the hypotheses, collecting the (row, column, cost) of each.
        # Columns are the detections, followed by one missed detection column per track.
        # Costs to minimise are distances, or negative log probabilities (maximising the
        # product of probabilities, i.e. the joint probability of the assignment).
        rows, columns, costs, row_hypotheses = [], [], [], []
        hypothesis_types = set()
        for i, track in enumerate(detected_tracks):
            column_hypotheses = {}
            for hypothesis in hypotheses[track]:
                is_probability = isinstance(hypothesis, ProbabilityHypothesis)
                hypothesis_types.add(is_probability)
                column = detection_index[hypothesis.measurement] if hypothesis \
                    else n_detections + i
                rows.append(i)
                columns.append(column)
                costs.append(
                    -np.log(hypothesis.probability) if is_probability else hypothesis.distance)
                # Later hypotheses for the same column replace earlier ones
                column_hypotheses[column] = hypothesis
            row_hypotheses.append(column_hypotheses)

        # Determine type of hypothesis used, probability or distance
        # Mixed hypotheses cannot be computed at this time
        if len(hypothesis_types) > 1:
            raise RuntimeError(
                "2d assignment does not support mixed hypothesis types")

        costs = np.asarray(costs, dtype=float)
        rows = np.asarray(rows, dtype=int)
        columns = np.asarray(columns, dtype=int)
        _replace_infinite_missed_costs(
            costs, rows, columns >= n_detections, len(detected_tracks))

        # Generate 2d array "matrix" of costs, with absent track-detection pairs infeasible
        cost_matrix = np.full(
            (len(detected_tracks), n_detections + len(detected_tracks)), np.inf)
        cost_matrix[rows, columns] = costs

        # Use "shortest path" assignment algorithm on cost matrix
        # to assign tracks to nearest detection
        try:
            row4col, col4row = linear_sum_assignment(cost_matrix)
        except ValueError:
            raise RuntimeError("Assignment was not feasible")

        # Generate dict of key/value pairs
        for track, column_hypotheses, column in zip(
                detected_tracks, row_hypotheses, col4row.tolist()):
            associations[track] = column_hypotheses[column]

        return associations
