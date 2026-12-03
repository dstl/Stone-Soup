"""Reusable checks for components' random number generation (see :mod:`stonesoup.random`)."""
import random
from contextlib import contextmanager

import numpy as np

from ..base import Base


@contextmanager
def assert_global_random_state_unchanged():
    """Assert that NumPy's and Python's global random states aren't used within the context."""
    np_state = np.random.get_state()
    py_state = random.getstate()
    yield
    new_np_state = np.random.get_state()
    assert np_state[0] == new_np_state[0] \
        and np.array_equal(np_state[1], new_np_state[1]) \
        and np_state[2:] == new_np_state[2:], "NumPy global random state used"
    assert py_state == random.getstate(), "Python global random state used"


def _equal(a, b):
    try:
        np.testing.assert_equal(a, b)
    except AssertionError:
        return False
    return True


def check_seeding(factory, call, random_state_arg=True, check_different=True):
    """Check a component's random number generation can be controlled.

    Checks that, without using the global random state:

    - an integer seed gives reproducible results (and different seeds differ);
    - a :class:`numpy.random.RandomState` seed is equivalent to an integer seed;
    - a :class:`numpy.random.Generator` seed works and gives reproducible results;
    - a ``random_state`` argument takes precedence over the seed, including for an unseeded
      component;
    - an integer ``random_state`` argument is equivalent to a
      :class:`numpy.random.RandomState` (e.g. a single random state is shared with any
      sub-components, rather than each creating their own from the same integer).

    Parameters
    ----------
    factory : callable
        Takes a seed (which may be `None`) and returns a new component. This should not itself
        use random numbers.
    call : callable
        Takes the component and a ``random_state`` (which may be `None`), and returns a result,
        comparable with :func:`numpy.testing.assert_equal`.
    random_state_arg : bool
        Whether `call` supports a ``random_state`` argument. Default `True`.
    check_different : bool
        Whether to check that different seeds give different results. Default `True`.
    """
    def run(seed, random_state=None):
        if seed is None:
            # Unseeded component may use global random state on construction
            component = factory(seed)
        with assert_global_random_state_unchanged():
            if seed is not None:
                component = factory(seed)
            return call(component, random_state)

    assert _equal(run(1), run(1)), "Same seed gave different results"
    if check_different:
        assert not _equal(run(1), run(2)), "Different seeds gave same results"
    assert _equal(run(np.random.RandomState(1)), run(1)), \
        "RandomState seed not equivalent to integer seed"
    assert _equal(run(np.random.default_rng(1)), run(np.random.default_rng(1))), \
        "Generator seed gave different results"

    if random_state_arg:
        # Result shouldn't depend on seed, when random_state argument given. (Not compared to
        # seeded result, as random_state argument may also be passed on to sub-components)
        assert _equal(run(2, np.random.RandomState(1)), run(3, np.random.RandomState(1))), \
            "random_state argument didn't take precedence over seed"
        assert _equal(run(None, np.random.default_rng(1)), run(2, np.random.default_rng(1))), \
            "random_state argument didn't take precedence over seed"
        if check_different:
            assert not _equal(
                run(2, np.random.RandomState(1)), run(2, np.random.RandomState(3))), \
                "random_state argument not used"
        assert _equal(run(2, 1), run(2, np.random.RandomState(1))), \
            "Integer random_state argument not equivalent to RandomState"


@contextmanager
def salted_hash(salt):
    """Hash Stone Soup components and types (those hashed by identity) mixed with `salt`.

    This changes the iteration order of (built-in) sets of them, as varies between runs, e.g. due
    to memory layout.
    """
    assert '__hash__' not in Base.__dict__
    Base.__hash__ = lambda self: hash((id(self), salt))
    try:
        yield
    finally:
        del Base.__hash__


def check_set_order_independence(run, salts=(1, 2, 3)):
    """Check result of `run` doesn't depend on iteration order of sets of Stone Soup objects.

    `run` is called with Stone Soup objects hashed with different salts (see
    :func:`salted_hash`), and so different set iteration orders, and the results compared. It
    should be fully seeded, not using global random state, and create any components itself.

    Parameters
    ----------
    run : callable
        Takes no arguments, and returns a result comparable with
        :func:`numpy.testing.assert_equal`.
    salts : sequence of int
        Salts to use.
    """
    results = []
    for salt in salts:
        with salted_hash(salt), assert_global_random_state_unchanged():
            results.append(run())
    for result in results[1:]:
        assert _equal(results[0], result), "Result depends on set iteration order"
