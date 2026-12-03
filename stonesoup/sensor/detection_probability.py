from abc import abstractmethod
import numpy as np

from stonesoup.base import Base, Property
from stonesoup.types.state import State


class DetectionProbability(Base):
    """Base class to define sensor detection probability"""
    @abstractmethod
    def __call__(self, state: State, *args, **kwargs) -> float:
        """
        Method to determine the probability of detection based on the location of the target in
        bearing, range space. Note for a 2D sensor the state vector will be [bearing, range] and
        for a 3D sensor the state vector will be [elevation, bearing, range]

        Parameters
        ----------
        state : State
            Location of the target in state space

        Returns
        -------
        float
            The resulting probability of detection
        """


class ConstantDetectionProbability(DetectionProbability):
    """:class:`.DetectionProbability` class to implement a constant probability of detection"""
    p_d: float = Property(default=1., doc="The probaiblity of detection")

    def __call__(self, *args, **kwargs) -> float:
        return self.p_d


class ExponentialDecayDetectionProbability(DetectionProbability):
    """:class:`.DetectionProbability` class to implement a probability of detection which decays as
    the distance to the target increases in a given measurement dimension."""
    decay_rate: float = Property(default=np.inf, doc="The characteristic distance of the "
                                                     "exponential decay")
    mapping: int = Property(default=-1, doc="The index of the measurement space which probabiity "
                                            "of detection is dependent on.")

    def __call__(self, state, measurement_model, *args, **kwargs) -> float:
        sv = measurement_model.function(state, noise=False, **kwargs)
        dist = np.abs(sv[self.mapping, :].astype(float))
        return np.exp(-dist / self.decay_rate)


class SigmoidDetectionProbability(DetectionProbability):
    """:class:`.DetectionProbability` class to implement a probability of detection which observes
    a sigmoid function"""
    decay_rate: float = Property(doc="The characteristic distance of the Sigmoid function decay")
    midpoint: float = Property(doc="The distance at which the probability of detection is 50%")
    mapping: float = Property(default=-1, doc="The index of the measurement space which "
                                              "probability of detection is dependent on.")

    def __call__(self, state, measurement_model, *args, **kwargs):
        sv = measurement_model.function(state, noise=False, **kwargs)
        dist = np.abs(sv[self.mapping, :].astype(float))
        return 1 - 1/(1 + np.exp(-(dist-self.midpoint)/self.decay_rate))
