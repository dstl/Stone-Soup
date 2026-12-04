"""Random number generation in Stone Soup.

Components which draw random numbers themselves (or create sub-components which do, which
can't be seeded directly) have a :attr:`seed` property, and methods which draw random numbers
accept optional ``random_state`` and ``default_random_state`` arguments. The random state used
is, in order of precedence:

1. the ``random_state`` argument passed to the method (which is also passed on to any
   sub-components the method uses, e.g. models, overriding their seeds);
2. the component's own random state, created from its :attr:`seed`;
3. the ``default_random_state`` argument, which is the random state of the component using this
   one (so an unseeded sub-component, e.g. a model, inherits the random state of whatever is
   using it);
4. NumPy's global random state (as set by :func:`numpy.random.seed`), for backwards
   compatibility.

So the most specific seed is used. For example, a seeded sensor's measurement noise uses the
measurement model's seed if it has one, and otherwise the sensor's. This covers models which
can't be seeded directly (e.g. a radar's measurement model, created by the radar).

Components which don't draw random numbers themselves (e.g. particle predictors, data
associators, hypothesisers) don't have a seed, but pass these arguments on to their
sub-components. So, for example, a particle filter's random numbers are controlled by seeding
its transition model and updater (whose random state is used for noise in predicted
measurements, and by an unseeded resampler and regulariser), or by passing a ``random_state``
argument. A seeded model shared between components (e.g. a transition
model used both to simulate ground truth and in a tracker's predictor) draws from the same random
state for both, so use separate models for independent random numbers.

A seed can be an integer, or either NumPy's legacy :class:`numpy.random.RandomState` or newer
:class:`numpy.random.Generator`. A :class:`~numpy.random.RandomState` or
:class:`~numpy.random.Generator` is used directly (not copied), so can be shared between
components. An integer creates a new :class:`~numpy.random.RandomState` (see
:func:`make_random_state`).

A ``random_state`` argument must be a :class:`~numpy.random.RandomState` or
:class:`~numpy.random.Generator` (e.g. ``numpy.random.default_rng(1)``), not an integer. It may
be passed on to many sub-component calls (e.g. a data associator passes it to the predictor for
every track), each of which would otherwise create the same random state from the integer, and
so draw the same random numbers.

Implementing components
-----------------------
Components should subclass :class:`RandomMixIn`, which provides a keyword only :attr:`seed`
property (so as not to change the position of existing arguments, of the component or its
subclasses), and draw random numbers via the random state returned by
:meth:`RandomMixIn._get_random_state`:

.. code-block:: python

    class Foo(RandomMixIn, Base):
        bar: float = Property(doc="Bar")

        def do_something(self, random_state=None, default_random_state=None):
            rng = self._get_random_state(random_state, default_random_state)
            return rng.normal(scale=self.bar)

Components which use sub-components that draw random numbers (e.g. models, resamplers) pass on
their random state with the keyword arguments from :meth:`RandomMixIn._get_random_kwargs`, and
draw any of their own random numbers from the random state it returns:

.. code-block:: python

    def measure(self, truths, random_state=None, default_random_state=None):
        rng, random_kwargs = self._get_random_kwargs(random_state, default_random_state)
        return [self.model.function(truth, noise=True, **random_kwargs)
                for truth in truths if rng.random() < self.probability_detection]

These pass a ``random_state`` argument on as ``random_state`` (overriding sub-components'
seeds), and otherwise the component's own (or inherited) random state as
``default_random_state`` (used only by unseeded sub-components). They are empty if neither, so
nothing is passed on when nothing is seeded.

Components which don't draw random numbers themselves, but use sub-components which may, don't
subclass :class:`RandomMixIn`, and just pass on the keyword arguments they're given. So methods
which may draw random numbers, directly or via sub-components, accept arbitrary keyword
arguments (``**kwargs``).

So that both :class:`~numpy.random.RandomState` and :class:`~numpy.random.Generator` work, only
methods common to both should be used, e.g. :meth:`~numpy.random.Generator.random` (not
``rand``/``random_sample``), :meth:`~numpy.random.Generator.standard_normal` (not ``randn``),
and :meth:`~numpy.random.Generator.choice` (not ``randint``/``integers``). For a
:class:`~numpy.random.RandomState`, these generate the same numbers as their legacy
counterparts. SciPy distributions accept either, via their ``random_state`` argument.
"""
from typing import Optional, Union

import numpy as np

from .base import Base, Property

__all__ = ['RandomStateType', 'SeedType', 'make_random_state', 'resolve_random_state',
           'RandomMixIn', 'random_state_to_dict', 'random_state_from_dict']

#: Types which can be used as a ``random_state`` argument.
RandomStateType = Union[np.random.RandomState, np.random.Generator]

#: Types which can be used as a seed.
SeedType = Union[int, RandomStateType]

# NumPy's global (legacy) random state, as used by `numpy.random.*` functions
_GLOBAL_RANDOM_STATE = np.random.mtrand._rand


def make_random_state(seed: SeedType) -> Union[np.random.RandomState, np.random.Generator]:
    """Create a random state from a seed.

    This is the single place which determines what kind of random state is created from an
    integer seed.

    Parameters
    ----------
    seed : int, :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Seed. A :class:`~numpy.random.RandomState` or :class:`~numpy.random.Generator` is
        returned as is.

    Returns
    -------
    : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Random state.
    """
    if isinstance(seed, (np.random.RandomState, np.random.Generator)):
        return seed
    return np.random.RandomState(seed)


def resolve_random_state(random_state: Optional[RandomStateType] = None,
                         default: Optional[SeedType] = None,
                         ) -> Union[np.random.RandomState, np.random.Generator]:
    """Return random state to use.

    Parameters
    ----------
    random_state : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
        Random state, typically passed as an argument, which takes precedence. Not an integer
        (see :mod:`stonesoup.random`).
    default : int, :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
        Random state (or seed) used if `random_state` is `None`, typically a component's own.

    Returns
    -------
    : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Random state. If both `random_state` and `default` are `None`, this is NumPy's global
        random state.

    Raises
    ------
    TypeError
        If `random_state` isn't a :class:`~numpy.random.RandomState` or
        :class:`~numpy.random.Generator`.
    """
    if random_state is not None:
        if not isinstance(random_state, (np.random.RandomState, np.random.Generator)):
            raise TypeError(
                "random_state argument must be a numpy.random.RandomState or "
                f"numpy.random.Generator (e.g. numpy.random.default_rng({random_state!r})), "
                f"not {type(random_state).__name__}")
        return random_state
    if default is None:
        return _GLOBAL_RANDOM_STATE
    return make_random_state(default)


class RandomMixIn(Base):
    """Mix-in for components which use random numbers.

    Provides a keyword only :attr:`seed` property, from which :attr:`random_state` is set,
    including when :attr:`seed` is changed (see :mod:`stonesoup.random`).

    Attributes
    ----------
    random_state : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator` or None
        Component's own random state, created from :attr:`seed`, or `None` if no seed.
    """
    seed: Optional[SeedType] = Property(
        default=None, keyword_only=True,
        doc="Seed for random number generation. Either an integer, used to create a "
            ":class:`numpy.random.RandomState`, or a :class:`numpy.random.RandomState` or "
            ":class:`numpy.random.Generator`, which is used directly (and so can be shared). "
            "Default `None`, where the random state of whatever is using this component is "
            "used, if any, otherwise NumPy's global random state (see "
            ":mod:`stonesoup.random`).")

    @seed.setter
    def seed(self, value):
        self._property_seed = value
        self.random_state = None if value is None else make_random_state(value)

    def _get_random_state(self, random_state=None, default_random_state=None):
        """Return random state to use.

        Parameters
        ----------
        random_state : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
            Random state, typically passed as an argument, which takes precedence.
        default_random_state : :class:`numpy.random.RandomState` or \
:class:`numpy.random.Generator`, optional
            Random state used if `random_state` is `None` and the component is unseeded,
            typically inherited from the component using this one.

        Returns
        -------
        : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
            `random_state` if not `None`, otherwise the component's own random state, otherwise
            `default_random_state`, otherwise NumPy's global random state (see
            :func:`resolve_random_state`).
        """
        own = self.random_state if self.random_state is not None else default_random_state
        return resolve_random_state(random_state, own)

    def _get_random_kwargs(self, random_state=None, default_random_state=None):
        """Return random state to use, and keyword arguments to pass it on to sub-components.

        Parameters
        ----------
        random_state : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
            Random state, typically passed as an argument, which takes precedence.
        default_random_state : :class:`numpy.random.RandomState` or \
:class:`numpy.random.Generator`, optional
            Random state used if `random_state` is `None` and the component is unseeded,
            typically inherited from the component using this one.

        Returns
        -------
        : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
            `random_state` if not `None`, otherwise the component's own random state, otherwise
            `default_random_state`, otherwise NumPy's global random state (see
            :func:`resolve_random_state`).
        : dict
            Keyword arguments to pass the random state on to sub-components with: as
            ``random_state`` if `random_state` given (overriding sub-components' seeds),
            otherwise as ``default_random_state`` (used only by unseeded sub-components), or
            empty if NumPy's global random state (so nothing is passed on when nothing is
            seeded).
        """
        rng = self._get_random_state(random_state, default_random_state)
        if random_state is not None:
            return rng, {'random_state': rng}
        elif rng is not _GLOBAL_RANDOM_STATE:
            return rng, {'default_random_state': rng}
        else:
            return rng, {}


def random_state_to_dict(random_state: Union[np.random.RandomState, np.random.Generator]) -> dict:
    """Return the full state of a random state, as a dictionary (e.g. for serialisation).

    Parameters
    ----------
    random_state : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Random state.

    Returns
    -------
    : dict
        State, as :meth:`numpy.random.RandomState.get_state` (with ``legacy=False``) for a
        :class:`~numpy.random.RandomState`, or :attr:`numpy.random.BitGenerator.state` for a
        :class:`~numpy.random.Generator`.

    See Also
    --------
    random_state_from_dict
    """
    if isinstance(random_state, np.random.RandomState):
        return random_state.get_state(legacy=False)
    elif isinstance(random_state, np.random.Generator):
        return random_state.bit_generator.state
    raise TypeError(f"Unsupported random state type {type(random_state).__name__!r}")


def _cast_like(value, template):
    """Cast value to match the types in template (e.g. array dtypes lost in serialisation)."""
    if isinstance(template, dict):
        return {key: _cast_like(item, template.get(key)) for key, item in value.items()}
    elif isinstance(template, np.ndarray):
        return np.asarray(value, dtype=template.dtype)
    return value


def random_state_from_dict(class_: type, state: dict
                           ) -> Union[np.random.RandomState, np.random.Generator]:
    """Create a random state from its state dictionary (e.g. from deserialisation).

    Parameters
    ----------
    class_ : type
        Either :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`.
    state : dict
        State, as returned by :func:`random_state_to_dict`.

    Returns
    -------
    : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Random state.
    """
    bit_generator_class = getattr(np.random, state['bit_generator'], None)
    if not (isinstance(bit_generator_class, type)
            and issubclass(bit_generator_class, np.random.BitGenerator)):
        raise ValueError(f"Unknown bit generator {state['bit_generator']!r}")
    bit_generator = bit_generator_class()
    state = _cast_like(state, bit_generator.state)
    if class_ is np.random.RandomState:
        random_state = np.random.RandomState(bit_generator)
        random_state.set_state(state)
        return random_state
    elif class_ is np.random.Generator:
        bit_generator.state = state
        return np.random.Generator(bit_generator)
    raise TypeError(f"Unsupported random state type {class_.__name__!r}")
