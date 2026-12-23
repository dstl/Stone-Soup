import numpy as np
from scipy.stats import poisson
from collections.abc import Callable, Sequence
from typing import Union
from abc import ABC

from ..base import Model
from ...base import Property
from ...random import RandomMixIn
from ...types.groundtruth import GroundTruthState
from ...types.array import StateVector, StateVectors
from ...types.numeric import Probability
from ...types.orderedset import OrderedSet
from ...types.state import State


class ClutterModel(RandomMixIn, Model, ABC):
    """A model for generating sensor clutter (false alarms) according to a specified
    distribution in state space.

    Note
    ----
    Clutter is only produced for the dimensions specified in :attr:`mapping`.
    If multiple sensors operate on different state dimensions then the mapping should include all
    these dimensions.
    """

    ndim_state: int = Property(doc="Number of state dimensions")
    mapping: Sequence[int] = Property(doc="Mapping between measurement and state dims")
    clutter_rate: float = Property(
        default=1.0,
        doc="The average number of clutter points per time step. The actual "
            "number is Poisson distributed")
    distribution: Callable = Property(
        default=np.random.uniform,
        doc="A function which represents the distribution of the clutter over the "
            "state space. The function should return a single value (ie, do "
            "not use multivariate distributions). Default is a uniform distribution, drawn "
            "using the clutter model's random state (see :attr:`seed`).")
    dist_params: tuple = Property(
        default=((-200, 200), (-200, 200)),
        doc="The required parameters for the clutter distribution function. The "
        "length of the list must be equal to the number of state dimensions in the mapping "
        "and should be defined for use in Cartesian space."
        "The default defines the space for a uniform distribution in 2D. The call "
        "`np.array([self.distribution(*arg) for arg in self.dist_params])` "
        "must return a numpy array of length equal to the number of dimensions.")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.mapping) != len(self.dist_params):
            raise ValueError("The length of property `dist_params` must be equal to the `mapping`")

    def function(self, ground_truths: set[GroundTruthState], random_state=None,
                 default_random_state=None, **kwargs) -> set[State]:
        """
        Use the defined distribution and parameters to create simulated clutter
        for the current time step. Return this clutter to the calling sensor so
        that it can be added to the measurements.

        Parameters
        ----------
        ground_truths : a set of :class:`~.GroundTruthState`
            The truth states which exist at this time step.
        random_state : :data:`~stonesoup.random.RandomStateType`, optional
            Random state used for the number of clutter points, and their positions when using
            the default :attr:`distribution`. Default `None`, where the clutter model's own random
            state is used (see :mod:`stonesoup.random`).
        default_random_state : :data:`~stonesoup.random.RandomStateType`, optional
            Random state used if the clutter model is unseeded, typically that of the sensor
            using it (see :mod:`stonesoup.random`).

        Returns
        -------
        : set of :class:`~.State`
            The simulated clutter locations.
        """
        # Extract the timestamp from the ground_truths. Groundtruth is
        # necessary to get the proper timestamp. If there is no
        # groundtruth return a set of no Clutter.
        if not ground_truths:
            return OrderedSet()
        timestamp = next(iter(ground_truths)).timestamp

        rng = self._get_random_state(random_state, default_random_state)
        distribution = self.distribution
        if distribution is np.random.uniform:
            # Default distribution, drawn using clutter model's random state
            distribution = rng.uniform

        # Generate the clutter for this time step
        clutter = OrderedSet()
        for _ in range(poisson.rvs(self.clutter_rate, random_state=rng)):
            # Call the distribution function to generate a random vector in the space
            random_vector = np.array([distribution(*arg) for arg in self.dist_params])

            # Make a State object with the random vector
            state = State([0.0] * self.ndim_state, timestamp=timestamp)
            state.state_vector[self.mapping, 0] += random_vector
            clutter.add(state)
        return clutter

    @property
    def ndim(self) -> int:
        """
        Return the number of state dimensions.
        """
        return self.ndim_state

    def rvs(self, num_samples: int = 1, **kwargs) -> Union[StateVector, StateVectors]:
        """
        Must be implemented to properly inherit the parent Model.
        """
        return None

    def pdf(self, state1: State, state2: State, **kwargs) -> Union[Probability, np.ndarray]:
        """
        Must be implemented to properly inherit the parent Model.
        """
        return None
