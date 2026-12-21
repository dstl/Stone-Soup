import itertools
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .base import DataAssociator
from ..base import Property
from ..hypothesiser import Hypothesiser
from ..types.orderedset import OrderedSet
from ..types.hypothesis import SingleDistanceHypothesis, JointHypothesis, \
    ProbabilityHypothesis


def _finite_missed_distances(hypotheses):
    """Replace infinite missed detection distances with a finite distance.

    The default missed distance of :class:`~.DistanceHypothesiser` is infinite. As a
    result, the total distance of every joint hypothesis containing a missed detection
    is also infinite, such that these joint hypotheses cannot be distinguished from one
    another. This affects any association where a missed detection is unavoidable, such
    as when there are more tracks than (gated) detections.

    Infinite missed detection distances are therefore replaced with a distance
    marginally greater than the greatest finite distance, keeping a missed detection
    less favourable than any detection, whilst allowing joint hypotheses to be compared.

    Note this modifies the hypotheses in place.

    Parameters
    ----------
    hypotheses : dict of :class:`~.Track`: :class:`~.MultipleHypothesis`
        Hypotheses, including missed detections, for each track
    """
    # Single pass: gather the infinite missed detection hypotheses, whilst tracking the
    # greatest finite detection distance. There is typically only one missed detection
    # hypothesis per track, so only these need be held on to.
    missed_hypotheses = []
    max_distance = -np.inf
    for track_hypotheses in hypotheses.values():
        for hypothesis in track_hypotheses:
            if not isinstance(hypothesis, SingleDistanceHypothesis):
                continue
            distance = hypothesis.distance
            if not hypothesis:
                if not isfinite(distance):
                    missed_hypotheses.append(hypothesis)
            elif distance > max_distance and isfinite(distance):
                max_distance = distance

    # Nothing to do without both a missed detection hypothesis to replace, and a
    # detection hypothesis for it to be less favourable than
    if missed_hypotheses and isfinite(max_distance):
        missed_distance = np.nextafter(max_distance, np.inf)
        for hypothesis in missed_hypotheses:
            hypothesis.distance = missed_distance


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
    are replaced with a distance marginally greater than the greatest finite distance,
    so that joint hypotheses including a missed detection remain comparable.
    """

    hypothesiser: Hypothesiser = Property(
        doc="Generate a set of hypotheses for each prediction-detection pair")

    def associate(self, tracks, detections, timestamp, **kwargs):

        # Generate a set of hypotheses for each track on each detection
        hypotheses = self.generate_hypotheses(tracks, detections, timestamp, **kwargs)
        _finite_missed_distances(hypotheses)

        # Link hypotheses into a set of joint_hypotheses and evaluate
        joint_hypotheses = self.enumerate_joint_hypotheses(hypotheses)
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
    are replaced with a distance marginally greater than the greatest finite distance,
    so that an assignment including a missed detection remains feasible.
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
        _finite_missed_distances(hypotheses)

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

        # Single pass over the hypotheses, collecting the (row, column, score) of each.
        # Columns are the detections, followed by one missed detection column per track.
        rows, columns, scores, row_hypotheses = [], [], [], []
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
                scores.append(
                    np.log(hypothesis.probability) if is_probability else hypothesis.distance)
                # Later hypotheses for the same column replace earlier ones
                column_hypotheses[column] = hypothesis
            row_hypotheses.append(column_hypotheses)

        # Determine type of hypothesis used, probability or distance
        # Probability is a maximise problem, distance is a minimise problem
        # Mixed hypotheses cannot be computed at this time
        if len(hypothesis_types) > 1:
            raise RuntimeError(
                "2d assignment does not support mixed hypothesis types")
        probability_flag = hypothesis_types.pop()

        # Generate 2d array "matrix" of distances (log probabilities for probability based
        # hypotheses), with absent track-detection pairs scored as least favourable
        distance_matrix = np.full(
            (len(detected_tracks), n_detections + len(detected_tracks)),
            -np.inf if probability_flag else np.inf)
        distance_matrix[rows, columns] = np.asarray(scores, dtype=float)

        # Use "shortest path" assignment algorithm on distance matrix
        # to assign tracks to nearest detection
        # Maximise flag = true for probability instance
        # (converts minimisation problem to maximisation problem)
        try:
            row4col, col4row = linear_sum_assignment(distance_matrix, probability_flag)
        except ValueError:
            raise RuntimeError("Assignment was not feasible")

        # Generate dict of key/value pairs
        for track, column_hypotheses, column in zip(
                detected_tracks, row_hypotheses, col4row.tolist()):
            associations[track] = column_hypotheses[column]

        return associations
