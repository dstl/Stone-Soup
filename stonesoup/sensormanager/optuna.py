import warnings
from collections import defaultdict
from collections.abc import Iterable

try:
    import optuna
except ImportError as error:
    raise ImportError("Usage of Optuna Sensor Manager requires that the optional package "
                      "`optuna`is installed") from error

from ..base import Property
from ..random import RandomMixIn
from ..sensor.sensor import Sensor
from .action import RealNumberActionGenerator, Action
from . import SensorManager


class OptunaSensorManager(RandomMixIn, SensorManager):
    """Sensor Manager that uses the optuna package to determine the best actions available within
    a time frame specified by :attr:`timeout`, and/or number of trials specified by
    :attr:`n_trials`.

    For reproducible results, the number of trials should be set with :attr:`n_trials`, and
    :attr:`timeout` set to `None`, as the number of trials completed within a timeout depends on
    computation time. The Optuna sampler is seeded from the sensor manager's random state (see
    :mod:`stonesoup.random`).
    """
    timeout: float = Property(
        doc="Number of seconds that the sensor manager should optimise for each time-step. "
            "If `None`, :attr:`n_trials` must be set.",
        default=10.)
    n_trials: int = Property(
        doc="Number of trials that the sensor manager should run for each time-step. Default "
            "`None`, where the number of trials is limited only by :attr:`timeout`.",
        default=None)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.timeout is None and self.n_trials is None:
            raise ValueError("At least one of `timeout` and `n_trials` must be set")
        optuna.logging.set_verbosity(optuna.logging.CRITICAL)

    def choose_actions(self, tracks, timestamp, nchoose=1, random_state=None,
                       **kwargs) -> Iterable[tuple[Sensor, Action]]:
        """Method to find the best actions for the given :attr:`sensors` to according to the
        :attr:`reward_function`.

        Parameters
        ----------
        tracks_list : List[Track]
            List of Tracks for the sensor manager to observe.
        timestamp: datetime.datetime
            The time for the actions to be produced for.
        random_state : :data:`~stonesoup.random.SeedType`, optional
            Random state used to seed the Optuna sampler. Default `None`, where the sensor
            manager's own random state is used (see :mod:`stonesoup.random`).

        Returns
        -------
        Iterable[Tuple[Sensor, Action]]
            The actions and associated sensors produced by the sensor manager."""
        all_action_generators = dict()

        for sensor in self.sensors:
            action_generators = sensor.actions(timestamp)
            all_action_generators[sensor] = action_generators  # set of generators

        def config_from_trial(trial):
            config = defaultdict(list)
            for i, (sensor, generators) in enumerate(all_action_generators.items()):

                for j, generator in enumerate(generators):
                    if isinstance(generator, RealNumberActionGenerator):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            value = trial.suggest_float(
                                f'{i}{j}', generator.min, generator.max + generator.epsilon,
                                step=getattr(generator, 'resolution', None))
                    else:
                        raise TypeError(f"type {type(generator)} not handled yet")
                    action = generator.action_from_value(value)
                    if action is not None:
                        config[sensor].append(action)
                    else:
                        config[sensor].append(generator.default_action)
            return config

        def optimise_func(trial):
            config = config_from_trial(trial)

            return -self.reward_function(config, tracks, timestamp)

        # Optuna samplers require an integer seed
        sampler_seed = int(self._get_random_state(random_state).choice(2**31 - 1))
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=sampler_seed))
        # Will finish study after `n_trials` or `timeout` seconds has elapsed, whichever first
        study.optimize(optimise_func, n_trials=self.n_trials, timeout=self.timeout)

        best_params = study.best_params
        config = defaultdict(list)
        for i, (sensor, generators) in enumerate(all_action_generators.items()):
            for j, generator in enumerate(generators):
                if isinstance(generator, RealNumberActionGenerator):
                    action = generator.action_from_value(best_params[f'{i}{j}'])
                else:
                    raise TypeError(f"generator type {type(generator)} not supported")
                if action is not None:
                    config[sensor].append(action)
                else:
                    config[sensor].append(generator.default_action)

        # Return mapping of sensors and chosen actions for sensors
        return [config]
