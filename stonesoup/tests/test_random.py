
import numpy as np
import pytest

from ..base import Base, Property
from ..random import RandomMixIn, make_random_state, resolve_random_state
from .seeding import assert_global_random_state_unchanged, check_seeding


class RandomComponent(RandomMixIn, Base):
    scale: float = Property(doc="Scale")
    offset: float = Property(default=0., doc="Offset")

    def sample(self, random_state=None):
        rng = self._get_random_state(random_state)
        return self.offset + rng.normal(scale=self.scale, size=5)


def test_make_random_state():
    random_state = make_random_state(1)
    assert isinstance(random_state, np.random.RandomState)
    assert np.array_equal(random_state.random(3), np.random.RandomState(1).random(3))

    random_state = np.random.RandomState(2)
    assert make_random_state(random_state) is random_state
    generator = np.random.default_rng(2)
    assert make_random_state(generator) is generator


def test_resolve_random_state():
    generator = np.random.default_rng(1)
    random_state = np.random.RandomState(2)
    assert resolve_random_state(generator, random_state) is generator
    assert resolve_random_state(None, random_state) is random_state
    assert isinstance(resolve_random_state(3), np.random.RandomState)
    assert isinstance(resolve_random_state(None, 3), np.random.RandomState)
    # Global random state
    assert resolve_random_state() is np.random.mtrand._rand


def test_mixin():
    component = RandomComponent(1.)
    assert component.random_state is None
    # Seed property keyword only, so positional order of other properties unchanged
    assert list(type(component).properties) == ['scale', 'offset', 'seed']
    assert RandomComponent(1., 2., seed=3).seed == 3
    with pytest.raises(TypeError, match="too many positional arguments"):
        RandomComponent(1., 2., 3)

    component = RandomComponent(1., seed=1)
    assert isinstance(component.random_state, np.random.RandomState)

    generator = np.random.default_rng(1)
    component = RandomComponent(1., seed=generator)
    assert component.random_state is generator


def test_mixin_set_seed():
    component = RandomComponent(1., seed=1)
    first_sample = component.sample()
    component.seed = 1  # Resets random state
    assert np.array_equal(component.sample(), first_sample)

    component.seed = None
    assert component.random_state is None
    generator = np.random.default_rng(2)
    component.seed = generator
    assert component.random_state is generator


def test_mixin_shared_random_state():
    generator = np.random.default_rng(1)
    component1 = RandomComponent(1., seed=generator)
    component2 = RandomComponent(1., seed=generator)
    sample1 = component1.sample()
    sample2 = component2.sample()
    assert not np.array_equal(sample1, sample2)  # Shared stream continues
    expected = np.random.default_rng(1).normal(size=10)
    assert np.allclose(np.concatenate([sample1, sample2]), expected)


def test_check_seeding():
    check_seeding(lambda seed: RandomComponent(1., seed=seed),
                  lambda component, random_state: component.sample(random_state))


def test_check_seeding_global():
    class GlobalComponent(RandomComponent):
        def sample(self, random_state=None):
            return np.random.normal(size=5)

    with pytest.raises(AssertionError, match="global random state used"):
        check_seeding(lambda seed: GlobalComponent(1., seed=seed),
                      lambda component, random_state: component.sample(random_state))


def test_check_seeding_ignored_random_state():
    class IgnoredRandomState(RandomComponent):
        def sample(self, random_state=None):
            return super().sample()

    with pytest.raises(AssertionError, match="precedence"):
        check_seeding(lambda seed: IgnoredRandomState(1., seed=seed),
                      lambda component, random_state: component.sample(random_state))


def test_assert_global_random_state_unchanged():
    with pytest.raises(AssertionError, match="NumPy"):
        with assert_global_random_state_unchanged():
            np.random.random()
