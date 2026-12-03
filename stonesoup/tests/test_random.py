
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
    assert isinstance(resolve_random_state(None, 3), np.random.RandomState)
    # Integer argument rejected (seed is fine), as may be passed on to many sub-component calls
    with pytest.raises(TypeError, match="random_state argument must be"):
        resolve_random_state(3)
    with pytest.raises(TypeError, match="random_state argument must be"):
        resolve_random_state(3, random_state)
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


def test_get_random_kwargs():
    class Component(RandomMixIn, Base):
        pass

    # Nothing seeded: global random state, nothing passed on
    rng, kwargs = Component()._get_random_kwargs()
    assert rng is np.random.mtrand._rand
    assert kwargs == {}

    # Seeded: own random state passed on as default
    component = Component(seed=1)
    rng, kwargs = component._get_random_kwargs()
    assert rng is component.random_state
    assert kwargs == {'default_random_state': rng}

    # Inherited default passed on as default, but own seed takes precedence
    default = np.random.default_rng(2)
    rng, kwargs = Component()._get_random_kwargs(default_random_state=default)
    assert rng is default
    assert kwargs == {'default_random_state': default}
    assert component._get_random_kwargs(default_random_state=default)[0] \
        is component.random_state

    # Argument: takes precedence, passed on as override
    random_state = np.random.RandomState(3)
    rng, kwargs = component._get_random_kwargs(random_state, default)
    assert rng is random_state
    assert kwargs == {'random_state': random_state}


@pytest.mark.parametrize('component_seed, model_seed, expected_seed', [
    (2, None, 2),  # Unseeded model inherits component's random state
    (None, 1, 1),  # Model's own seed
    (2, 1, 1),  # Most specific seed (model's) used
])
def test_model_inherits_random_state(component_seed, model_seed, expected_seed):
    from ..models.measurement.linear import LinearGaussian
    from ..random import random_state_to_dict

    class Component(RandomMixIn, Base):
        model: LinearGaussian = Property()

        def draw(self, random_state=None):
            rng, random_kwargs = self._get_random_kwargs(random_state)
            return self.model.rvs(10, **random_kwargs)

    def model(seed=None):
        return LinearGaussian(2, [0, 1], np.eye(2), seed=seed)

    with assert_global_random_state_unchanged():
        component = Component(model(model_seed), seed=component_seed)
        assert np.array_equal(component.draw(), model(expected_seed).rvs(10))
        if model_seed is not None and component_seed is not None:
            # Component's random state not used
            state = random_state_to_dict(component.random_state)
            component.draw()
            np.testing.assert_equal(random_state_to_dict(component.random_state), state)
        # Argument overrides both
        assert np.array_equal(
            Component(model(model_seed), seed=component_seed).draw(np.random.RandomState(3)),
            model(3).rvs(10))


def _import_all_modules():
    import importlib
    import pkgutil
    import stonesoup
    for module_info in pkgutil.walk_packages(stonesoup.__path__, 'stonesoup.'):
        if '.tests' in module_info.name:
            continue
        try:
            importlib.import_module(module_info.name)
        except ImportError:  # e.g. missing optional dependencies
            pass


def _subclasses(cls):
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _subclasses(subclass)


def test_methods_pass_on_random_state():
    """Methods which may draw random numbers (directly or via sub-components) must accept
    arbitrary keyword arguments, so ``random_state``/``default_random_state`` can be passed through
    them (and wrappers can pass on keyword arguments they're given)."""
    import inspect
    from ..dataassociator import DataAssociator
    from ..hypothesiser import Hypothesiser
    from ..initiator import Initiator
    from ..models.base import Model
    from ..movable import Movable
    from ..predictor import Predictor
    from ..proposal.base import Proposal
    from ..regulariser import Regulariser
    from ..resampler import Resampler
    from ..sampler import Sampler
    from ..sensor.sensor import Sensor
    from ..sensormanager.base import SensorManager
    from ..sensormanager.reward import RewardFunction
    from ..smoother import Smoother
    from ..updater import Updater
    _import_all_modules()

    methods = {
        DataAssociator: ['associate'], Hypothesiser: ['hypothesise'], Initiator: ['initiate'],
        Model: ['function', 'rvs'], Movable: ['move'], Predictor: ['predict'],
        Proposal: ['rvs'], Regulariser: ['regularise'], Resampler: ['resample'],
        Sampler: ['sample'], Sensor: ['measure'], SensorManager: ['choose_actions'],
        RewardFunction: ['__call__'], Smoother: ['smooth'],
        Updater: ['predict_measurement', 'update'],
    }
    failures = set()
    for base_class, names in methods.items():
        for cls in (base_class, *_subclasses(base_class)):
            if not cls.__module__.startswith('stonesoup.') or '.tests' in cls.__module__:
                continue
            for name in names:
                method = getattr(cls, name, None)
                if method is None:
                    continue
                parameters = inspect.signature(method).parameters.values()
                if not any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
                    failures.add(f"{cls.__module__}.{cls.__qualname__}.{name}")
    assert not failures, f"Methods not accepting **kwargs: {sorted(failures)}"
