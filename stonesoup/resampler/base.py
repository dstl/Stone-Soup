from abc import abstractmethod

from ..base import Base


class Resampler(Base):
    """Resampler base class"""

    @abstractmethod
    def resample(self, particles, nparts=None, **kwargs):
        """Resample the particles

        Parameters
        ----------
        particles : :class:`~.ParticleState` or list of :class:`~.Particle`
            The particles or particle state to be resampled according to their weights
        nparts : int, optional
            The number of particles to be returned from resampling. Default is the number of
            particles in :obj:`particles`.
        **kwargs : various, optional
            Additional keyword arguments, e.g. ``random_state`` (see :mod:`stonesoup.random`).

        Returns
        -------
        particle state : :class:`~.ParticleState`
            The particle state after resampling
        """
        raise NotImplementedError
