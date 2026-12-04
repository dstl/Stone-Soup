from abc import abstractmethod, ABC
from collections.abc import Sequence
from typing import Union, TYPE_CHECKING

try:
    from shapely import STRtree
    from shapely.geometry import Polygon, Point, MultiPoint, LineString, MultiLineString
    has_shapely = True
except ImportError:
    has_shapely = False

import numpy as np

from .base import PlatformMountable
from .action.dwell_action import StationaryDwellActionsGenerator
from .action.tilt_action import TiltActionsGenerator
from .detection_probability import DetectionProbability
from ..base import Property
from ..models.clutter.clutter import ClutterModel
from ..random import RandomMixIn, make_random_state
from ..models.measurement import MeasurementModel
from ..models.measurement.nonlinear import (CartesianToBearingRange,
                                            CartesianToElevationBearingRange)
from ..models.measurement.linear import LinearGaussian
from ..sensormanager.action import Actionable, ActionableProperty
from ..types.angle import Angle
from ..types.array import CovarianceMatrix
from ..types.detection import TrueDetection, Detection, Clutter
from ..types.groundtruth import GroundTruthState
from ..types.orderedset import OrderedSet
from ..types.state import ParticleState, State, StateVector

if TYPE_CHECKING:
    from ..platform.base import Obstacle


class Sensor(PlatformMountable, Actionable):
    """Sensor Base class for general use.

    Most properties and methods are inherited from :class:`~.PlatformMountable`.

    Notes
    -----
    * Sensors must have a measure function.
    * Attributes that are modifiable via actioning the sensor should be
      :class:`~.ActionableProperty` types.
    * The sensor has a timestamp property that should be updated via its
      :meth:`~Actionable.act` method.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.timestamp = None

    def validate_timestamp(self):

        if self.timestamp:
            return True

        try:
            self.timestamp = self.movement_controller.state.timestamp
        except AttributeError:
            return False
        if self.timestamp is None:
            return False
        return True

    @abstractmethod
    def measure(self, ground_truths: set[GroundTruthState], noise: Union[np.ndarray, bool] = True,
                **kwargs) -> set[TrueDetection]:
        """Generate a measurement for a given state

        Parameters
        ----------
        ground_truths : Set[:class:`~.GroundTruthState`]
            A set of :class:`~.GroundTruthState`
        noise: :class:`numpy.ndarray` or bool
            An externally generated random process noise sample (the default is `True`, in which
            case :meth:`~.Model.rvs` is used; if `False`, no noise will be added)

        Returns
        -------
        Set[:class:`~.TrueDetection`]
            A set of measurements generated from the given states. The timestamps of the
            measurements are set equal to that of the corresponding states that they were
            calculated from. Each measurement stores the ground truth path that it was produced
            from.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def measurement_model(self):
        """Measurement model of the sensor, describing general sensor model properties"""
        raise NotImplementedError


class SimpleSensor(RandomMixIn, Sensor, ABC):

    clutter_model: ClutterModel = Property(
        default=None,
        doc="An optional clutter generator that adds a set of simulated "
            ":class:`Clutter` objects to the measurements at each time step. "
            "The clutter is simulated according to the provided distribution.")

    def measure(self, ground_truths: set[GroundTruthState], noise: Union[np.ndarray, bool] = True,
                random_state=None, **kwargs) -> set[Detection]:

        measurement_model = self.measurement_model
        if random_state is not None:
            # Single random state, shared with sub-components
            random_state = make_random_state(random_state)
        # Only random state argument (not sensor's own) passed to clutter model
        clutter_kwargs = {'random_state': random_state} if random_state is not None else {}

        detectable_ground_truths = [truth for truth in ground_truths
                                    if self.is_detectable(truth, measurement_model)]

        if noise is True:
            # Sensor's random state (if set) passed on, taking precedence over model's own
            random_state = random_state if random_state is not None else self.random_state
            if len(detectable_ground_truths) > 1:
                noise_vectors_iter = iter(measurement_model.rvs(len(detectable_ground_truths),
                                                                random_state=random_state,
                                                                **kwargs))
            else:
                noise_vectors_iter = iter([measurement_model.rvs(random_state=random_state,
                                                                 **kwargs)])

        detections = OrderedSet()
        for truth in detectable_ground_truths:
            measurement_vector = measurement_model.function(truth, noise=False, **kwargs)

            if noise is True:
                measurement_noise = next(noise_vectors_iter)
            else:
                measurement_noise = noise

            # Add in measurement noise to the measurement vector
            measurement_vector += measurement_noise

            detection = TrueDetection(measurement_vector,
                                      measurement_model=measurement_model,
                                      timestamp=truth.timestamp,
                                      groundtruth_path=truth)
            detections.add(detection)

        # Generate clutter at this time step
        if self.clutter_model is not None:
            clutter = self.clutter_model.function(ground_truths, **clutter_kwargs)
            detectable_clutter = [cltr for cltr in clutter
                                  if self.is_detectable(cltr, measurement_model)]
            for clutter in detectable_clutter:
                measurement_vector = measurement_model.function(clutter)
                detection = Clutter(state_vector=measurement_vector,
                                    timestamp=clutter.timestamp,
                                    measurement_model=measurement_model)
                detections.add(detection)

        return detections

    @abstractmethod
    def is_detectable(self, state: GroundTruthState, measurement_model=None) -> bool:
        raise NotImplementedError

    def is_visible(self, state: State) -> bool:
        return True


class SensorSuite(Sensor):
    """Sensor composition type

    Models a suite of sensors all returning detections at the same 'time'. Returns all detections
    in one go.
    Can append information of the sensors to the metadata of their corresponding detections.
    """

    sensors: Sequence[Sensor] = Property(doc="Suite of sensors to get detections from.")

    attributes_inform: set[str] = Property(
        doc="Names of attributes to store the value of at time of detection."
    )

    def measure(self, ground_truths: set[GroundTruthState], noise: Union[bool, np.ndarray] = True,
                **kwargs) -> set[TrueDetection]:
        """Call each sub-sensor's measure method in turn. Key word arguments are passed to the
        measure method of each sensor.

        Append additional metadata to each sensor's set of detections. Which keys are appended is
        dictated by :attr:`attributes_inform`."""

        all_detections = OrderedSet()

        for sensor in self.sensors:

            detections = sensor.measure(ground_truths, noise, **kwargs)

            attributes_dict = {attribute_name: sensor.__getattribute__(attribute_name)
                               for attribute_name in self.attributes_inform}

            for detection in detections:
                detection.metadata.update(attributes_dict)

            all_detections.update(detections)

        return all_detections

    @property
    def measurement_model(self):
        """Measurement model of the sensor, describing general sensor model properties"""
        raise NotImplementedError


class Generic2DSensor(SimpleSensor):
    """
    Generic :class:`~.SimpleSensor` implementation which takes a 2D input truth state and produces
    measurements using a desired measurement model.
    """
    measurement_model_class: MeasurementModel = Property(
        default=CartesianToBearingRange,
        doc="The :class:`stonesoup.models.measurement.MeasurementModel` desired to make"
            "measurements")
    ndim_state: int = Property(
        default=2,
        doc="Number of state dimensions. This is utilised by (and follows in format) "
            "the underlying measurement model")
    position_mapping: tuple[int, int] = Property(
        doc="Mapping between the target's state space and the sensor's "
            "measurement capability")
    velocity_mapping: tuple[int, int] = Property(
        default=None,
        doc="Optional mapping for velocity components between the target's state space and the "
            "sensor's measurement capability")
    noise_covar: CovarianceMatrix = Property(
        doc="The sensor noise covariance matrix. This is utilised by "
            "(and follows in format) the underlying measurement model")

    min_range: float = Property(default=0,
                                doc="The minimum detection range of the radar (in meters)")
    max_range: float = Property(default=np.inf,
                                doc="The maximum detection range of the radar (in meters)")
    fov_angle: float = Property(default=2*np.pi,
                                doc="The angular extent to which the sensor can observe a target "
                                    "in the horizontal axis")

    @property
    def _rotation_offset(self):
        orientation = self.orientation
        if orientation is None:
            orientation = StateVector([0, 0, 0])
        return orientation

    def create_measurement_model(self, measurement_model=None, check_visibility=False
                                 ) -> MeasurementModel:
        """Method to generate a measurement model using the sensor's attributes

        Parameters
        ----------
        measurement_model : MeasurementModel, optional
            Measurement model to produce new model from, by default None
        check_visibility : bool, optional
            Boolean dictating whether this model is being used to check visibility,
            by default False

        Returns
        -------
        MeasurementModel
        """

        if measurement_model is None:
            model_class = self.measurement_model_class
            ndim_state = self.ndim_state
            mapping = self.position_mapping
            noise_covar = self.noise_covar
            translation_offset = self.position
            rotation_offset = self._rotation_offset
            velocity_mapping = self.velocity_mapping
            velocity = self.velocity
        else:
            model_class = type(measurement_model)
            ndim_state = measurement_model.ndim_state
            mapping = measurement_model.mapping
            noise_covar = measurement_model.noise_covar
            translation_offset = getattr(measurement_model, "translation_offset", self.position)
            rotation_offset = getattr(measurement_model, "rotation_offset", self._rotation_offset)
            velocity_mapping = getattr(measurement_model, "velocity_mapping",
                                       self.velocity_mapping)
            velocity = getattr(measurement_model, "velocity", self.velocity)

        if check_visibility:
            model_class = CartesianToBearingRange
        if issubclass(model_class, LinearGaussian):
            if self.velocity_mapping is not None and measurement_model is None:
                mapping = tuple([*self.position_mapping, *self.velocity_mapping])
            return LinearGaussian(ndim_state=ndim_state,
                                  mapping=mapping,
                                  noise_covar=self.noise_covar)
        model = model_class(ndim_state=ndim_state,
                            mapping=mapping,
                            noise_covar=noise_covar,
                            translation_offset=translation_offset,
                            rotation_offset=rotation_offset)
        model.velocity_mapping = velocity_mapping
        model.velocity = velocity
        return model

    @property
    def measurement_model(self):
        return self.create_measurement_model()

    def measure(self, ground_truths: set[GroundTruthState], noise: Union[np.ndarray, bool] = True,
                **kwargs) -> set[TrueDetection]:

        if self.timestamp is None:
            # Read timestamp from ground truth
            try:
                self.timestamp = next(iter(ground_truths)).timestamp
            except StopIteration:
                # No ground truths to get timestamp from
                return OrderedSet()

        return super().measure(ground_truths, noise, **kwargs)

    def is_detectable(self, state, measurement_model=None):
        measurement_model = self.create_measurement_model(measurement_model=measurement_model,
                                                          check_visibility=True)
        measurement_vector = measurement_model.function(state, noise=False)
        return self._is_detectable(measurement_vector) & self.is_visible(state)

    def _is_detectable(self, measurement_vector: StateVector) -> bool:
        fov_min = -self.fov_angle / 2
        fov_max = +self.fov_angle / 2

        bearing_t = measurement_vector[0, :]
        true_range = measurement_vector[1, :]
        return (np.logical_and(fov_min <= bearing_t, bearing_t <= fov_max) &
                np.logical_and(self.min_range <= true_range, true_range <= self.max_range))


class Rotating2DSensor(Generic2DSensor):
    dwell_centre: StateVector = ActionableProperty(
        doc="A `state_vector` property that describes the rotation angle of the centre of the "
            "sensor's current FOV (i.e. the dwell centre) relative to the positive x-axis of the "
            "sensor frame/orientation. The angle is positive if the rotation is in the "
            "counter-clockwise direction when viewed by an observer looking down the z-axis of "
            "the sensor frame, towards the origin. Angle units are in radians",
        generator_cls=StationaryDwellActionsGenerator,
        generator_kwargs_mapping={"rpm": "rpm", "resolution": "resolution",
                                  "min_angle": "min_dwell", "max_angle": "max_dwell"})
    min_dwell: float = Property(default=-np.inf)
    max_dwell: float = Property(default=np.inf)

    rpm: float = Property(
        doc="The number of antenna rotations per minute (RPM)")
    resolution: Angle = Property(
        default=Angle(np.radians(1)),
        doc="Resolution of the dwell_centre. Used by the :class:`~.DwellActionsGenerator` "
            "during sensor management.")

    @property
    def _rotation_offset(self):
        orientation = self.orientation
        if orientation is None:
            orientation = StateVector([0, 0, 0])
        return orientation + StateVector([0, 0, self.dwell_centre[0, 0]])


class VisibilityInformed2DSensor(Generic2DSensor):
    """The base class of 2D sensors that evaluate the visibility of
    targets in known cluttered environments. Two different techniques
    are adopted for visibility checking. The first is a ray casting
    approach that is used with small to modest numbers of obstacles.
    The second adopts the STR Tree algorithm which is more efficient
    for large numbers of obstacles.
    """
    # TODO: Establish the suitable number of obstacles to use when
    # switching between STR Tree and ray casting.

    obstacles: set['Obstacle'] = Property(default=None,
                                          doc="Set of :class:`~.Obstacle` type "
                                              "platforms that represent obstacles in the "
                                              "environment")

    moving_obstacle_flag: bool = Property(default=False,
                                          doc="Boolean flag indicating if obstacles are mobile")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.obstacles is None:
            self.obstacles = set()

        self._str_tree_is_visible_trigger = has_shapely and len(self.obstacles) > 100
        self._cached_obstacle_tree = None

        self._relevant_obs = []
        self._relevant_obs_idx = []

        self._all_verts = [obstacle.vertices for obstacle in self.obstacles]
        self._all_rel_edges = [obstacle.relative_edges for obstacle in self.obstacles]

    @property
    def _relevant_obstacles(self):
        self._get_relevant_obstacles()
        # return self._relevant_obs
        return self._relevant_obs_idx

    def _get_relevant_obstacles(self):

        if self.moving_obstacle_flag:
            # Call vertices for each obstacle to update self._all_verts and self._all_rel_edges
            _ = [obstacle.vertices for obstacle in self.obstacles]

        # Relevant obstacles depend on the obstacles' positions as well as
        # the sensor's, so they are recalculated on each call
        if self.max_range < np.inf:
            self._relevant_obs_idx = \
                np.where([np.any(np.sqrt(
                                         np.sum((vertices[0:2, :]-self.position[0:2])**2, axis=0))
                                 < self.max_range)
                         for vertices in self._all_verts])[0].astype(int)
        else:
            self._relevant_obs_idx = \
                np.linspace(0, len(self.obstacles)-1, len(self.obstacles)).astype(int)

    @property
    def _obstacle_tree(self):
        if self.moving_obstacle_flag or self._cached_obstacle_tree is None:
            self._cached_obstacle_tree = \
                STRtree([Polygon(obstacle.vertices.T) for obstacle in self.obstacles])
        return self._cached_obstacle_tree

    def measure(self, ground_truths: set[GroundTruthState], noise: Union[np.ndarray, bool] = True,
                **kwargs) -> set[TrueDetection]:

        # In the event that obstacles have been passed to the measure function,
        # they are removed from the set of known obstacles.
        if self.obstacles:
            ground_truths = ground_truths - self.obstacles

        return super().measure(ground_truths, noise, **kwargs)

    def is_visible(self, state):
        """Function for evaluating the visibility of states in the
        environment based on a 2D line of sight intersection check with
        obstacles edges. Note that this method does not check sensor field of
        view in evaluating visibility. If no obstacles are provided, the
        method will return `True` or `True` array of equivalent shape of state.

        Parameters
        ----------
        state : :class:`~.State`
            A state object that describes `n` positions to check line of sight to from
            the sensor position.

        Returns
        -------
        : :class:`~numpy.ndarray`
            (1, n) array of booleans indicating the visibility of `state`. True represents
            that the state is visible."""

        # Check number of states if `state` is `ParticleState`
        if isinstance(state, ParticleState):
            nstates = len(state)
        else:
            nstates = 1

        if not self.obstacles:
            return np.full(nstates, True)

        if self._str_tree_is_visible_trigger:

            if isinstance(state, StateVector):
                line_segments = \
                    [LineString([self.position[0:2], state[self.position_mapping[0:2], :]])]
            elif isinstance(state, ParticleState):
                position_concat = np.tile(self.position, [nstates])
                line_segments = \
                    MultiLineString(
                        [*np.array([position_concat,
                                    state.state_vector[self.position_mapping[0:2], :]])
                            .transpose(2, 0, 1)]).geoms
            else:
                nstates = 1
                line_segments = \
                    [LineString([self.position[0:2],
                                 state.state_vector[self.position_mapping[0:2], :]])]

            intersections = np.full((nstates,), True)

            obstacle_tree = self._obstacle_tree

            non_vis_rays = obstacle_tree.query(line_segments, predicate='intersects')[0, :]
            intersections[np.unique(non_vis_rays)] = False

            return intersections

        else:

            intersections = self._ray_cast_check(state, nstates)

            intersections = np.invert(np.any(intersections, 0))
            if nstates == 1:
                intersections = intersections[0]

            return intersections

    def in_obstacle(self, state):
        """Function for evaluating whether states are inside the boundary of obstacles
        in the environment. If no obstacles are provided, the method will return
        `True` or `True` array of equivalent shape of state.

        Parameters
        ----------
        state : :class:`~.State`
            A state object that describes `n` positions to check line of sight to from
            the sensor position.

        Returns
        -------
        : :class:`~numpy.ndarray`
            (1, n) array of booleans indicating whether `state` is inside an obstacle
            and is `True` when a state is inside an obstacle."""

        if isinstance(state, ParticleState):
            nstates = len(state)
        else:
            nstates = 1

        in_obstacles = np.full((nstates), False)
        if not self.obstacles:
            return in_obstacles

        if self._str_tree_is_visible_trigger:

            if isinstance(state, StateVector):
                point_sequence = [Point(state[self.position_mapping[0:2], :].T)]
            elif isinstance(state, ParticleState):
                point_sequence = \
                    MultiPoint(state.state_vector[self.position_mapping[0:2], :].T).geoms
            else:
                point_sequence = [Point(state.state_vector[self.position_mapping[0:2], :].T)]

            obstacle_tree = self._obstacle_tree

            in_obs_states = obstacle_tree.query(point_sequence, predicate='within')[0, :]
            in_obstacles[in_obs_states] = True
        else:

            intersections = self._ray_cast_check(state, nstates)

            in_obstacles = sum(intersections, 0) % 2 != 0

        return in_obstacles

    def _ray_cast_check(self, state, nstates):
        # method for performing raycast visibility check.

        relevant_obstacle_idx = self._relevant_obstacles

        relative_edges = np.hstack([self._all_rel_edges[n] for n in relevant_obstacle_idx])

        # Calculate relative vector between sensor position and state position
        if isinstance(state, StateVector):
            relative_ray = np.array([state[self.position_mapping[0], :]
                                    - self.position[0, 0],
                                    state[self.position_mapping[1], :]
                                    - self.position[1, 0]])
        else:
            relative_ray = np.array([state.state_vector[self.position_mapping[0], :]
                                    - self.position[0, 0],
                                    state.state_vector[self.position_mapping[1], :]
                                    - self.position[1, 0]])

        relative_sensor_to_edge = self.position[0:2] - \
            np.hstack([self._all_verts[n] for n in relevant_obstacle_idx])

        # Initialise the intersection vector
        intersections = np.full((relative_edges.shape[1], nstates), False)

        # Perform intersection check
        for n in range(relative_edges.shape[1]):
            denom = relative_ray[1, :]*relative_edges[0, n] \
                - relative_ray[0, :]*relative_edges[1, n]
            with np.errstate(divide='ignore'):
                alpha = (relative_edges[1, n]*relative_sensor_to_edge[0, n]
                         - relative_edges[0, n]*relative_sensor_to_edge[1, n])/denom
                beta = (relative_ray[0, :]*relative_sensor_to_edge[1, n]
                        - relative_ray[1, :]*relative_sensor_to_edge[0, n])/denom

            intersections[n, :] = np.logical_and.reduce((alpha >= 0,
                                                         alpha <= 1,
                                                         beta >= 0,
                                                         beta <= 1))

        return intersections


class ProbabilityOfDetectionSensor(Generic2DSensor):
    detection_probability_models: Sequence[DetectionProbability] = Property(
        default_factory=list,
        doc="A :class:`.DetectionProbability` used to determine the probability of making a "
            "detection of a given target"
    )

    def get_pd(self, state: State, measurement_model=None, **kwargs) -> np.ndarray:
        """Method to calculate the probability of the sensor detecting the input state.

        Parameters
        ----------
        state : State
            The state to calculate the probability of detection for
        measurement_model : MeasurementModel, optional
            The measurement model to use for the calculation, by default None

        Returns
        -------
        np.ndarray
            The probability of detecting the state
        """
        measurement_model = self.create_measurement_model(measurement_model=measurement_model,
                                                          check_visibility=True)
        nstates = state.state_vector.shape[1]

        p_d = np.ones(nstates)
        for detection_probability_model in self.detection_probability_models:
            p_d *= detection_probability_model(state, measurement_model=measurement_model,
                                               **kwargs)
            if np.all(p_d) == 0:
                return p_d
        return p_d

    def measure(self, ground_truths: set[GroundTruthState], noise: Union[np.ndarray, bool] = True,
                random_state=None, **kwargs) -> set[TrueDetection]:
        if self.timestamp is None:
            try:
                self.timestamp = next(iter(ground_truths)).timestamp
            except StopIteration:
                return OrderedSet()

        measurement_model = self.measurement_model

        detectable_ground_truths = [truth for truth in ground_truths
                                    if self.is_detectable(truth, measurement_model)]
        random_state = self._get_random_state(random_state)

        if noise is True:
            if len(detectable_ground_truths) > 1:
                noise_vectors_iter = iter(measurement_model.rvs(len(detectable_ground_truths),
                                                                random_state=random_state,
                                                                **kwargs))
            else:
                noise_vectors_iter = iter([measurement_model.rvs(random_state=random_state,
                                                                 **kwargs)])

        detections = OrderedSet()
        for truth in detectable_ground_truths:

            if random_state.random() > self.get_pd(truth, measurement_model, **kwargs):
                continue

            measurement_vector = measurement_model.function(truth, noise=False, **kwargs)

            if noise is True:
                measurement_noise = next(noise_vectors_iter)
            else:
                measurement_noise = noise

            # Add in measurement noise to the measurement vector
            measurement_vector += measurement_noise

            detection = TrueDetection(measurement_vector,
                                      measurement_model=measurement_model,
                                      timestamp=truth.timestamp,
                                      groundtruth_path=truth)
            detections.add(detection)

        # Generate clutter at this time step
        if self.clutter_model is not None:
            clutter = self.clutter_model.function(ground_truths)
            detectable_clutter = [cltr for cltr in clutter
                                  if self.is_detectable(cltr, measurement_model)]
            for clutter in detectable_clutter:
                measurement_vector = measurement_model.function(clutter)
                detection = Clutter(state_vector=measurement_vector,
                                    timestamp=clutter.timestamp,
                                    measurement_model=measurement_model)
                detections.add(detection)

        return detections


class Generic3DSensor(Generic2DSensor):
    """
    Generic :class:`~.SimpleSensor` implementation which takes a 3D input truth state and produces
    measurements using a desired measurement model.
    """
    measurement_model_class: type[MeasurementModel] = Property(
        default=CartesianToElevationBearingRange,
        doc="The :class:`stonesoup.models.measurement.MeasurementModel` desired to make"
            "measurements")
    ndim_state: int = Property(
        default=3,
        doc="Number of state dimensions. This is utilised by (and follows in format) "
            "the underlying measurement model")
    position_mapping: tuple[int, int, int] = Property(
        doc="Mapping between the target's state space and the sensor's "
            "measurement capability")
    velocity_mapping: tuple[int, int, int] = Property(
        default=None,
        doc="Optional mapping for velocity components between the target's state space and the "
            "sensor's measurement capability")

    vertical_extent: float = Property(
        default=np.pi,
        doc="The angular extent to which the sensor can observe a target in the vertical axis")

    def create_measurement_model(self, measurement_model=None, check_visibility=False):
        """Method to generate a measurement model using the sensor's attributes

        Parameters
        ----------
        measurement_model : MeasurementModel, optional
            Measurement model to produce new model from, by default None
        check_visibility : bool, optional
            Boolean dictating whether this model is being used to check visibility,
            by default False

        Returns
        -------
        MeasurementModel
        """
        if measurement_model is None:
            model_class = self.measurement_model_class
            ndim_state = self.ndim_state
            mapping = self.position_mapping
            noise_covar = self.noise_covar
            translation_offset = self.position
            rotation_offset = self._rotation_offset
            velocity_mapping = self.velocity_mapping
            velocity = self.velocity
        else:
            model_class = type(measurement_model)
            ndim_state = measurement_model.ndim_state
            mapping = measurement_model.mapping
            noise_covar = measurement_model.noise_covar
            translation_offset = getattr(measurement_model, "translation_offset", self.position)
            rotation_offset = getattr(measurement_model, "rotation_offset", self._rotation_offset)
            velocity_mapping = getattr(measurement_model, "velocity_mapping",
                                       self.velocity_mapping)
            velocity = getattr(measurement_model, "velocity", self.velocity)

        if check_visibility:
            model_class = CartesianToElevationBearingRange
        if issubclass(model_class, LinearGaussian):
            mapping = self.position_mapping
            if self.velocity_mapping is not None and measurement_model is None:
                mapping = tuple([*self.position_mapping, *self.velocity_mapping])
            return LinearGaussian(ndim_state=self.ndim_state,
                                  mapping=mapping,
                                  noise_covar=self.noise_covar)
        model = model_class(ndim_state=ndim_state,
                            mapping=mapping,
                            noise_covar=noise_covar,
                            translation_offset=translation_offset,
                            rotation_offset=rotation_offset)
        model.velocity_mapping = velocity_mapping
        model.velocity = velocity
        return model

    def _is_detectable(self, measurement_vector: StateVector) -> bool:
        ver_min = -self.vertical_extent / 2
        ver_max = +self.vertical_extent / 2

        fov_min = -self.fov_angle / 2
        fov_max = +self.fov_angle / 2

        elevation_t = measurement_vector[0, :]
        bearing_t = measurement_vector[1, :]
        true_range = measurement_vector[2, :]
        return (np.logical_and(ver_min <= elevation_t, elevation_t <= ver_max) &
                np.logical_and(fov_min <= bearing_t, bearing_t <= fov_max) &
                np.logical_and(self.min_range <= true_range, true_range <= self.max_range))


class Rotating3DSensor(Generic3DSensor, Rotating2DSensor):
    tilt_centre: StateVector = ActionableProperty(
        generator_cls=TiltActionsGenerator,
        generator_kwargs_mapping={"rpm": "rpm", "resolution": "resolution",
                                  "min_angle": "min_tilt", "max_angle": "max_tilt"}
    )
    min_tilt: float = Property(default=-np.pi/2)
    max_tilt: float = Property(default=np.pi/2)

    @property
    def _rotation_offset(self):
        orientation = self.orientation
        if orientation is None:
            orientation = StateVector([0, 0, 0])
        return orientation + StateVector([0, self.tilt_centre[0, 0], self.dwell_centre[0, 0]])
