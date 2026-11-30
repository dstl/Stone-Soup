"""Random number generation in Stone Soup.

Components which use random numbers have a :attr:`seed` property, and methods which draw random
numbers accept an optional ``random_state`` argument. The random state used is, in order of
precedence:

1. the ``random_state`` argument passed to the method (which is also passed on to any
   sub-components the method uses, e.g. models);
2. the component's own random state, created from its :attr:`seed`;
3. NumPy's global random state (as set by :func:`numpy.random.seed`), for backwards
   compatibility.

A seed, or ``random_state`` argument, can be an integer, or either NumPy's legacy
:class:`numpy.random.RandomState` or newer :class:`numpy.random.Generator`. A
:class:`~numpy.random.RandomState` or :class:`~numpy.random.Generator` is used directly (not
copied), so can be shared between components. An integer creates a new
:class:`~numpy.random.RandomState` (see :func:`make_random_state`).

Implementing components
-----------------------
Components should subclass :class:`RandomMixIn`, which provides a keyword only :attr:`seed`
property (so as not to change the position of existing arguments, of the component or its
subclasses), and draw random numbers via the random state returned by
:meth:`RandomMixIn._get_random_state`:

.. code-block:: python

    class Foo(RandomMixIn, Base):
        bar: float = Property(doc="Bar")

        def do_something(self, random_state=None):
            rng = self._get_random_state(random_state)
            return rng.normal(scale=self.bar)

Only pass a ``random_state`` on to sub-components (e.g. models) when a ``random_state``
argument is given, so that sub-components otherwise still use their own seed. When passing it
on, pass the resolved random state, so that an integer gives a single random state shared with
the sub-components (rather than each creating identical random states from the same integer).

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

__all__ = ['SeedType', 'make_random_state', 'resolve_random_state', 'RandomMixIn',
           'random_state_to_dict', 'random_state_from_dict']

#: Types which can be used as a seed, or ``random_state`` argument.
SeedType = Union[int, np.random.RandomState, np.random.Generator]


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


def resolve_random_state(random_state: Optional[SeedType] = None,
                         default: Optional[SeedType] = None,
                         ) -> Union[np.random.RandomState, np.random.Generator]:
    """Return random state to use.

    Parameters
    ----------
    random_state : int, :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
        Random state (or seed), typically passed as an argument, which takes precedence.
    default : int, :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`, \
optional
        Random state (or seed) used if `random_state` is `None`, typically a component's own.

    Returns
    -------
    : :class:`numpy.random.RandomState` or :class:`numpy.random.Generator`
        Random state. If both `random_state` and `default` are `None`, this is NumPy's global
        random state.
    """
    if random_state is None:
        random_state = default
    if random_state is None:
        # NumPy's global (legacy) random state, as used by `numpy.random.*` functions
        return np.random.mtrand._rand
    return make_random_state(random_state)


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
            "Default `None`, where NumPy's global random state is used.")

    @seed.setter
    def seed(self, value):
        self._property_seed = value
        self.random_state = None if value is None else make_random_state(value)

    def _get_random_state(self, random_state=None):
        """Return random state to use: `random_state` if not `None`, otherwise the component's
        own, otherwise NumPy's global random state (see :func:`resolve_random_state`)."""
        return resolve_random_state(random_state, self.random_state)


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
