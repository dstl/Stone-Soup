from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pytest

from stonesoup.dataassociator.neighbour import NearestNeighbour
from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.measures import Mahalanobis
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, \
    ConstantVelocity
from stonesoup.platform.base import Obstacle
from stonesoup.platform.shape import Shape
from stonesoup.plotter import Plotter, Dimension, AnimatedPlotterly, AnimationPlotter, Plotterly, \
    PolarPlotterly, AnimatedPolarPlotterly, MetricPlotter, merge_dicts
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.sensor.radar.radar import RadarElevationBearingRange
from stonesoup.types.detection import TrueDetection, Clutter
from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
from stonesoup.types.metric import SingleTimeMetric, TimeRangeMetric
from stonesoup.types.orderedset import OrderedSet
from stonesoup.types.state import GaussianState, State, StateVector
from stonesoup.types.track import Track
from stonesoup.updater.kalman import KalmanUpdater

# Setup simulation to test the plotter functionality
start_time = datetime.now()
transition_model = CombinedLinearGaussianTransitionModel([ConstantVelocity(0.005),
                                                          ConstantVelocity(0.005)])
truth = GroundTruthPath([GroundTruthState([0, 1, 0, 1], timestamp=start_time)])
for k in range(1, 21):
    truth.append(GroundTruthState(
        transition_model.function(truth[k-1], noise=True, time_interval=timedelta(seconds=1)),
        timestamp=start_time+timedelta(seconds=k)))
timesteps = [start_time + timedelta(seconds=k) for k in range(1, 21)]

measurement_model = LinearGaussian(
    ndim_state=4,
    mapping=(0, 2),
    noise_covar=np.array([[0.75, 0],
                          [0, 0.75]]))
true_measurements = []
for state in truth:
    measurement_set = set()
    # Generate actual detection from the state with a 1-p_d chance that no detection is received.
    measurement = measurement_model.function(state, noise=True)
    measurement_set.add(TrueDetection(state_vector=measurement,
                                      groundtruth_path=truth,
                                      timestamp=state.timestamp,
                                      measurement_model=measurement_model))

    true_measurements.append(measurement_set)

clutter_measurements = []
for state in truth:
    clutter_measurement_set = set()
    random_state = state.from_state(
        state=state,
        state_vector=np.random.uniform(-20, 20, size=state.state_vector.size)
    )
    measurement = measurement_model.function(random_state, noise=True)
    clutter_measurement_set.add(Clutter(state_vector=measurement,
                                        timestamp=state.timestamp,
                                        measurement_model=measurement_model))

    clutter_measurements.append(clutter_measurement_set)

all_measurements = [*true_measurements, *clutter_measurements]

predictor = KalmanPredictor(transition_model)
updater = KalmanUpdater(measurement_model)
hypothesiser = DistanceHypothesiser(predictor, updater, measure=Mahalanobis(), missed_distance=3)
data_associator = NearestNeighbour(hypothesiser)

# Run Kalman filter with data association
# Create prior
prior = GaussianState([[0], [1], [0], [1]], np.diag([1.5, 0.5, 1.5, 0.5]), timestamp=start_time)
track = Track([prior])
for n, measurements in enumerate(true_measurements):
    hypotheses = data_associator.associate([track],
                                           measurements,
                                           start_time + timedelta(seconds=n))
    hypothesis = hypotheses[track]  # get the hypothesis for the specified track

    if hypothesis.measurement:
        post = updater.update(hypothesis)
        track.append(post)
    else:  # When data associator says no detections are good enough, we'll keep the prediction
        track.append(hypothesis.prediction)

sensor2d = RadarElevationBearingRange(
    position_mapping=(0, 2),
    noise_covar=np.array([[0, 0],
                          [0, 0]]),
    ndim_state=4,
    position=np.array([[10], [50]]))

sensor3d = RadarElevationBearingRange(
    position_mapping=(0, 2, 4),
    noise_covar=np.array([[0, 0, 0],
                          [0, 0, 0]]),
    ndim_state=6,
    position=np.array([[10], [50], [0]])
)

shape = Shape(shape_data=np.array([[-2, -2, 2, 2], [-2, 2, 2, -2]]))
obstacle_list = [Obstacle(shape=shape,
                          states=State(StateVector([[0], [0]])),
                          position_mapping=(0, 1)),
                 Obstacle(shape=shape,
                          states=State(StateVector([[0], [5]])),
                          position_mapping=(0, 1)),
                 Obstacle(shape=shape,
                          states=State(StateVector([[5], [0]])),
                          position_mapping=(0, 1))]


@pytest.fixture(autouse=True)
def close_figs():
    existing_figs = set(plt.get_fignums())
    yield None
    for fignum in set(plt.get_fignums()) - existing_figs:
        plt.close(fignum)


@pytest.fixture(scope="module")
def plotter_class(request):

    plotter_class = request.param
    assert plotter_class in {Plotter, Plotterly, AnimationPlotter,
                             PolarPlotterly, AnimatedPlotterly, AnimatedPolarPlotterly}

    def _generate_animated_plotterly(*args, **kwargs):
        return plotter_class(*args, timesteps=timesteps, **kwargs)

    def _generate_plotter(*args, **kwargs):
        return plotter_class(*args, **kwargs)

    if plotter_class in {Plotter, Plotterly, AnimationPlotter, PolarPlotterly}:
        yield _generate_plotter
    elif plotter_class in {AnimatedPlotterly, AnimatedPolarPlotterly}:
        yield _generate_animated_plotterly
    else:
        raise ValueError("Invalid Plotter type.")


# Test functions
def test_dimension_inlist():  # ensure dimension type is in predefined enum list
    with pytest.raises(AttributeError):
        Plotter(dimension=Dimension.TESTERROR)


def test_particle_3d():  # warning should arise if particle is attempted in 3d mode
    plotter3 = Plotter(dimension=Dimension.THREE)

    with pytest.raises(NotImplementedError):
        plotter3.plot_tracks(track, [0, 1, 2], particle=True, uncertainty=False)


def test_plot_sensors():
    plotter3d = Plotter(Dimension.THREE)
    plotter3d.plot_sensors(sensor3d, marker='o', color='red')
    assert 'Sensors' in plotter3d.legend_dict


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter, Plotterly, AnimationPlotter, PolarPlotterly, AnimatedPlotterly,
     AnimatedPolarPlotterly], indirect=True)
def test_empty_tracks(plotter_class):
    plotter = plotter_class()
    plotter.plot_tracks(set(), [0, 2])


def test_figsize():
    plotter_figsize_default = Plotter()
    plotter_figsize_different = Plotter(figsize=(20, 15))
    assert plotter_figsize_default.fig.get_figwidth() == 10
    assert plotter_figsize_default.fig.get_figheight() == 6
    assert plotter_figsize_different.fig.get_figwidth() == 20
    assert plotter_figsize_different.fig.get_figheight() == 15


def test_equal_3daxis():
    plotter_default = Plotter(dimension=Dimension.THREE)
    plotter_xy_default = Plotter(dimension=Dimension.THREE)
    plotter_xy = Plotter(dimension=Dimension.THREE)
    plotter_xyz = Plotter(dimension=Dimension.THREE)
    truths = GroundTruthPath(states=[State(state_vector=[-1000, -20, -3]),
                                     State(state_vector=[1000, 20, 3])])
    plotter_default.plot_ground_truths(truths, mapping=[0, 1, 2])
    plotter_xy_default.plot_ground_truths(truths, mapping=[0, 1, 2])
    plotter_xy.plot_ground_truths(truths, mapping=[1, 1, 2])
    plotter_xyz.plot_ground_truths(truths, mapping=[0, 1, 2])
    plotter_xy_default.set_equal_3daxis()
    plotter_xy.set_equal_3daxis([0, 1])
    plotter_xyz.set_equal_3daxis([0, 1, 2])
    plotters = [plotter_default, plotter_xy_default, plotter_xy, plotter_xyz]
    lengths = [3, 2, 2, 1]
    for plotter, length in zip(plotters, lengths):
        min_xyz = [0, 0, 0]
        max_xyz = [0, 0, 0]
        for i in range(3):
            for line in plotter.ax.lines:
                min_xyz[i] = np.min([min_xyz[i], *line.get_data_3d()[i]])
                max_xyz[i] = np.max([max_xyz[i], *line.get_data_3d()[i]])
        assert len(set(min_xyz)) == length
        assert len(set(max_xyz)) == length


def test_equal_3daxis_2d():
    plotter = Plotter(dimension=Dimension.TWO)
    truths = GroundTruthPath(states=[State(state_vector=[-1000, -20, -3]),
                                     State(state_vector=[1000, 20, 3])])
    plotter.plot_ground_truths(truths, mapping=[0, 1])
    plotter.set_equal_3daxis()


def test_plot_density_empty_state_sequences():
    plotter = Plotter()
    with pytest.raises(ValueError):
        plotter.plot_density([], index=None)


def test_plot_density_equal_x_y():
    plotter = Plotter()
    start_time = datetime.now()
    transition_model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(0), ConstantVelocity(0)])
    truth = GroundTruthPath([GroundTruthState([0, 1, 0, 1], start_time)])
    for k in range(20):
        truth.append(GroundTruthState(
            transition_model.function(truth[k], noise=True,
                                      time_interval=timedelta(seconds=1)),
            timestamp=start_time + timedelta(seconds=k + 1)))
    with pytest.raises(ValueError):
        plotter.plot_density({truth}, index=None)


@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering anything")
def test_animation_plotter():
    animation_plotter = AnimationPlotter()
    animation_plotter.plot_ground_truths(truth, [0, 2])
    animation_plotter.plot_measurements(true_measurements, [0, 2])
    animation_plotter.run()

    animation_plotter_with_title = AnimationPlotter(title="Plot title")
    animation_plotter_with_title.plot_ground_truths(truth, [0, 2])
    animation_plotter_with_title.plot_tracks(track, [0, 2])
    animation_plotter_with_title.run()


def test_animated_plotterly():
    plotter = AnimatedPlotterly(timesteps)
    plotter.plot_ground_truths(truth, [0, 2])
    plotter.plot_measurements(true_measurements, [0, 2])
    plotter.plot_measurements(all_measurements, [0, 2])
    plotter.plot_obstacles(obstacle_list)
    plotter.plot_tracks(track, [0, 2], uncertainty=True, plot_history=True)


def test_animated_plotterly_empty():
    plotter = AnimatedPlotterly(timesteps)
    plotter.plot_ground_truths({}, [0, 2])
    plotter.plot_measurements({}, [0, 2])
    plotter.plot_tracks({}, [0, 2])
    plotter.plot_sensors({})


def test_animated_plotterly_sensor_plot():
    plotter = AnimatedPlotterly([start_time, start_time+timedelta(seconds=1)])
    plotter.plot_sensors(sensor2d)


def test_animated_plotterly_uneven_times():
    with pytest.warns(UserWarning, match="Timesteps are not equally spaced, so the passage of "
                                         "time is not linear"):
        AnimatedPlotterly([start_time,
                           start_time + timedelta(seconds=1),
                           start_time + timedelta(seconds=3)])


def test_plotterly_empty():
    plotter = Plotterly()
    plotter.plot_ground_truths(set(), [0, 2])
    plotter.plot_measurements(set(), [0, 2])
    plotter.plot_tracks(set(), [0, 2])
    plotter.plot_obstacles(set())
    with pytest.raises(TypeError):
        plotter.plot_tracks(set())
    with pytest.raises(ValueError):
        plotter.plot_tracks(set(), [])


def test_plotterly_1d():
    plotter1d = Plotterly(dimension=1)
    plotter1d.plot_ground_truths(truth, [0])
    plotter1d.plot_measurements(true_measurements, [0])
    plotter1d.plot_tracks(track, [0])

    # check that particle=True plots particles
    plotter1d.plot_tracks(track, [0], particle=True)
    assert "Tracks<br>(Particles)" in {data.legendgroup for data in plotter1d.fig.data}

    # check that uncertainty=True plots vertical error bars
    plotter1d.plot_tracks(track, [0], uncertainty=True)
    assert plotter1d.fig.data[-1].error_y is not None
    # Verify error_y array contains non-NaN values (at least at err_freq points)
    err_array = plotter1d.fig.data[-1].error_y.array
    assert np.any(~np.isnan(err_array))


def test_plotter_1d():
    plotter1d = Plotter(dimension=Dimension.ONE)
    assert plotter1d.ax.get_xlabel() == "Time"

    # check that ground truth is plotted against time
    truth_line = plotter1d.plot_ground_truths(truth, [0])[0]
    assert list(truth_line.get_xdata()) == [state.timestamp for state in truth]
    assert np.allclose(truth_line.get_ydata(),
                       [float(state.state_vector[0]) for state in truth])

    plotter1d.plot_measurements(all_measurements, [0])
    assert {'Measurements\n(Detections)', 'Measurements\n(Clutter)'} \
        <= set(plotter1d.legend_dict.keys())

    track_line = plotter1d.plot_tracks(track, [0])[0]
    assert list(track_line.get_xdata()) == [state.timestamp for state in track]
    assert np.allclose(track_line.get_ydata(), [float(state.mean[0]) for state in track])

    # check that particle=True plots particles
    plotter1d.plot_tracks(track, [0], particle=True)
    assert "Particles" in plotter1d.legend_dict

    # check that uncertainty=True plots vertical error bars every err_freq states
    artists = plotter1d.plot_tracks(track, [0], uncertainty=True, err_freq=2)
    assert "Uncertainty" in plotter1d.legend_dict
    error_bars = plotter1d.legend_dict["Uncertainty"].lines[2][0]
    segments = error_bars.get_segments()
    assert len(segments) == len(list(track)[::2])
    for segment, state in zip(segments, list(track)[::2]):
        assert np.isclose(segment[1, 1] - segment[0, 1], 2 * np.sqrt(state.covar[0, 0]))
    assert error_bars in artists

    with pytest.raises(NotImplementedError):
        plotter1d.plot_sensors(sensor2d)
    with pytest.raises(NotImplementedError):
        plotter1d.plot_obstacles(obstacle_list)


def test_plotterly_2d():
    plotter2d = Plotterly()
    plotter2d.plot_ground_truths(truth, [0, 2])
    plotter2d.plot_measurements(true_measurements, [0, 2])
    plotter2d.plot_tracks(track, [0, 2], uncertainty=True)
    plotter2d.plot_sensors(sensor2d)
    plotter2d.plot_obstacles(obstacle_list)
    plotter2d.plot_obstacles(obstacle_list[0])


def test_plotterly_3d():
    plotter3d = Plotterly(dimension=3)
    plotter3d.plot_ground_truths(truth, [0, 1, 2])
    plotter3d.plot_measurements(true_measurements, [0, 1, 2])
    plotter3d.plot_tracks(track, [0, 1, 2], uncertainty=True)

    with pytest.raises(NotImplementedError):
        plotter3d.plot_tracks(track, [0, 1, 2], particle=True)


@pytest.mark.parametrize("dim, mapping", [
    (1, [0, 1]),
    (1, [0, 1, 2]),
    (2, [0]),
    (2, [0, 1, 2]),
    (3, [0]),
    (3, [0, 1])])
def test_plotterly_wrong_dimension(dim, mapping):
    # ensure that plotter doesn't run for truth, measurements, and tracks
    # if dimension of those are not the same as the plotter's dimension
    plotter = Plotterly(dimension=dim)
    with pytest.raises(TypeError):
        plotter.plot_ground_truths(truth, mapping)

    with pytest.raises(TypeError):
        plotter.plot_measurements(true_measurements, mapping)

    with pytest.raises(TypeError):
        plotter.plot_tracks(track, mapping)


@pytest.mark.parametrize("labels", [
    None, ["Tracks"], ["Ground Truth", "Tracks"],
    ["Ground Truth", "Measurements", "Tracks"]])
def test_hide_plot(labels):
    plotter = Plotterly()
    plotter.plot_ground_truths(truth, [0, 1])
    plotter.plot_measurements(true_measurements, [0, 1])
    plotter.plot_tracks(track, [0, 1])

    plotter.hide_plot_traces(labels)

    hidden = 0
    showing = 0

    for fig_data in plotter.fig.data:
        if fig_data["visible"] == "legendonly":
            hidden += 1
        elif fig_data["visible"] is None:
            showing += 1

    if labels is None:
        assert hidden == 3
    else:
        assert hidden == len(labels)
    assert hidden + showing == 3


@pytest.mark.parametrize("labels", [
    None, ["Tracks"], ["Ground Truth", "Tracks"],
    ["Ground Truth", "Measurements", "Tracks"]])
def test_show_plot(labels):
    plotter = Plotterly()
    plotter.plot_ground_truths(truth, [0, 1])
    plotter.plot_measurements(true_measurements, [0, 1])
    plotter.plot_tracks(track, [0, 1])

    plotter.show_plot_traces(labels)

    showing = 0
    hidden = 0

    for fig_data in plotter.fig.data:
        if fig_data["visible"] == "legendonly":
            hidden += 1
        elif fig_data["visible"] is None:
            showing += 1

    if labels is None:
        assert showing == 3
    else:
        assert showing == len(labels)
    assert showing + hidden == 3


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter, Plotterly, AnimationPlotter, PolarPlotterly, AnimatedPlotterly,
     AnimatedPolarPlotterly], indirect=True)
@pytest.mark.parametrize(
    "_measurements",
    [true_measurements, clutter_measurements, all_measurements,
     all_measurements[0],  # Tests a single measurement outside of a Collection should still run
     [OrderedSet(measurements) for measurements in all_measurements],  # E.g. from sensors
     ])
def test_plotters_plot_measurements_2d(plotter_class, _measurements):
    plotter = plotter_class()
    plotter.plot_measurements(_measurements, [0, 2])


@pytest.mark.parametrize(
    "plotter_class",
    [Plotterly, AnimationPlotter, PolarPlotterly, AnimatedPlotterly,
     AnimatedPolarPlotterly], indirect=True)
@pytest.mark.parametrize(
    "_measurements, _show_clutter",
    [(list(), True), (list(), False), (clutter_measurement_set, False)])
def test_plotters_plot_measurements_empty_silent(plotter_class, _measurements, _show_clutter):
    plotter = plotter_class()
    plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)


@pytest.mark.parametrize(
    "_measurements, _show_clutter",
    [(list(), True), (list(), False), (clutter_measurement_set, False)])
def test_plotters_plot_measurements_empty_warn(_measurements, _show_clutter):
    plotter = Plotter()
    plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)


@pytest.mark.parametrize(
    "_measurements, _show_clutter, expected_plot_truths_length",
    [(true_measurements, True, len(true_measurements)),
     (true_measurements, False, len(true_measurements)),
     (all_measurements, False, len(true_measurements)),
     (clutter_measurements, False, None)])
def test_plotters_plot_measurements_count_no_clutter(_measurements, _show_clutter,
                                                     expected_plot_truths_length):
    plotter = Plotter()
    artist_list = plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)

    expected_number_of_artists = 0
    if expected_plot_truths_length is not None:
        expected_number_of_artists += 1
        expected_number_of_artists += 1  # there is a legend artist at the end
    assert len(artist_list) == expected_number_of_artists

    if expected_plot_truths_length is not None:
        truths_artist = artist_list[0]
        actual_plot_truths_length = len(truths_artist.get_offsets())
        assert actual_plot_truths_length == expected_plot_truths_length


@pytest.mark.parametrize(
    "_measurements, _show_clutter, expected_plot_truths_length, expected_plot_clutter_length",
    [(all_measurements, True, len(true_measurements), len(clutter_measurements)),
     (clutter_measurements, True, None, len(clutter_measurements))])
def test_plotters_plot_measurements_count_with_clutter(_measurements, _show_clutter,
                                                       expected_plot_truths_length,
                                                       expected_plot_clutter_length):
    plotter = Plotter()
    artist_list = plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)

    truths_expected = expected_plot_truths_length is not None
    clutter_expected = expected_plot_clutter_length is not None
    expected_number_of_artists = 0
    if truths_expected:
        expected_number_of_artists += 1
    if clutter_expected:
        expected_number_of_artists += 1
    if truths_expected or clutter_expected:
        expected_number_of_artists += 1  # there is a legend artist at the end
    assert len(artist_list) == expected_number_of_artists

    if truths_expected:
        # If truths are present in the plot, they are always the first artist
        actual_plot_truths_length = len(artist_list[0].get_offsets())
        assert actual_plot_truths_length == expected_plot_truths_length
    elif clutter_expected:
        # If no truths but clutter is present, clutter will be the first artist
        actual_plot_clutter_length = len(artist_list[0].get_offsets())
        assert actual_plot_clutter_length == expected_plot_clutter_length

    if truths_expected and clutter_expected:
        # If both are present, clutter will be the second artist (and we already checked truths)
        actual_plot_clutter_length = len(artist_list[1].get_offsets())
        assert actual_plot_clutter_length == expected_plot_clutter_length


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter, Plotterly, AnimationPlotter, PolarPlotterly, AnimatedPlotterly,
     AnimatedPolarPlotterly], indirect=True)
def test_plotters_plot_tracks(plotter_class):
    plotter = plotter_class()
    plotter.plot_tracks(track, [0, 2])


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter,
     Plotterly,
     pytest.param(AnimationPlotter, marks=pytest.mark.xfail(raises=NotImplementedError)),
     pytest.param(PolarPlotterly, marks=pytest.mark.xfail(raises=NotImplementedError)),
     AnimatedPlotterly,
     pytest.param(AnimatedPolarPlotterly, marks=pytest.mark.xfail(raises=NotImplementedError))],
    indirect=True
)
def test_plotters_plot_track_uncertainty(plotter_class):
    plotter = plotter_class()
    plotter.plot_tracks(track, [0, 2], uncertainty=True)


@pytest.mark.xfail(raises=NotImplementedError)
@pytest.mark.parametrize(
    "plotter_class",
    [AnimationPlotter,
     PolarPlotterly,
     AnimatedPolarPlotterly],
    indirect=True)
def test_plotters_plot_track_particle(plotter_class):
    plotter = plotter_class()
    plotter.plot_tracks(track, [0, 2], particle=True)


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter, Plotterly, AnimationPlotter, PolarPlotterly, AnimatedPlotterly,
     AnimatedPolarPlotterly], indirect=True)
def test_plotters_plot_truths(plotter_class):
    plotter = plotter_class()
    plotter.plot_ground_truths(truth, [0, 2])


@pytest.mark.parametrize(
    "plotter_class",
    [Plotter,
     Plotterly,
     pytest.param(AnimationPlotter, marks=pytest.mark.xfail(raises=NotImplementedError)),
     pytest.param(PolarPlotterly, marks=pytest.mark.xfail(raises=NotImplementedError)),
     AnimatedPlotterly,
     pytest.param(AnimatedPolarPlotterly, marks=pytest.mark.xfail(raises=NotImplementedError))],
    indirect=True
)
def test_plotters_plot_sensors(plotter_class):
    plotter = plotter_class()
    plotter.plot_sensors(sensor2d)


@pytest.mark.parametrize("plotter_class",
                         [Plotterly, PolarPlotterly, AnimatedPlotterly, PolarPlotterly],
                         indirect=True)
@pytest.mark.parametrize("_measurements, expected_labels",
                         [(true_measurements, {'Measurements'}),
                          (clutter_measurements, {'Measurements<br>(Clutter)'}),
                          (all_measurements, {'Measurements<br>(Detections)',
                                              'Measurements<br>(Clutter)'})
                          ])
def test_plotterlys_plot_measurements_label(plotter_class, _measurements, expected_labels):
    plotter = plotter_class()
    plotter.plot_measurements(_measurements, [0, 2])
    actual_labels = {fig_data.legendgroup for fig_data in plotter.fig.data}
    assert actual_labels == expected_labels


@pytest.mark.parametrize("plotter_class",
                         [Plotterly, PolarPlotterly, AnimatedPlotterly, PolarPlotterly],
                         indirect=True)
@pytest.mark.parametrize("_measurements, _show_clutter, expected_labels",
                         [(true_measurements, True, {'Measurements'}),
                          (true_measurements, False, {'Measurements'}),
                          (clutter_measurements, True, {'Measurements<br>(Clutter)'}),
                          (clutter_measurements, False, set()),
                          (all_measurements, True, {'Measurements<br>(Detections)',
                                                    'Measurements<br>(Clutter)'}),
                          (all_measurements, False, {'Measurements'})
                          ])
def test_plotterlys_plot_measurements_label_adjust_clutter(plotter_class, _measurements,
                                                           _show_clutter, expected_labels):
    plotter = plotter_class()
    plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)
    actual_labels = {fig_data.legendgroup for fig_data in plotter.fig.data}
    assert actual_labels == expected_labels


@pytest.mark.parametrize("_measurements, expected_labels",
                         [(true_measurements, {'Measurements'}),
                          (clutter_measurements, {'Measurements\n(Clutter)'}),
                          (all_measurements, {'Measurements\n(Detections)',
                                              'Measurements\n(Clutter)'})
                          ])
def test_plotter_plot_measurements_label(_measurements, expected_labels):
    plotter = Plotter()
    plotter.plot_measurements(_measurements, [0, 2])
    actual_labels = set(plotter.legend_dict.keys())
    assert actual_labels == expected_labels


@pytest.mark.parametrize("_measurements, _show_clutter, expected_labels",
                         [(true_measurements, True, {'Measurements'}),
                          (true_measurements, False, {'Measurements'}),
                          (clutter_measurements, True, {'Measurements\n(Clutter)'}),
                          (clutter_measurements, False, set()),
                          (all_measurements, True, {'Measurements\n(Detections)',
                                                    'Measurements\n(Clutter)'}),
                          (all_measurements, False, {'Measurements'})
                          ])
def test_plotter_plot_measurements_label_adjust_clutter(_measurements,
                                                        _show_clutter,
                                                        expected_labels):
    plotter = Plotter()
    plotter.plot_measurements(_measurements, [0, 2], show_clutter=_show_clutter)
    actual_labels = set(plotter.legend_dict.keys())
    assert actual_labels == expected_labels


test_merge_dicts_data = {
    "Empty dictionaries": (({}, {}), {}),
    "Single dictionary": (({"a": 1},), {"a": 1}),
    "Non-overlapping keys": (({"a": 1}, {"b": 2}), {"a": 1, "b": 2}),
    "Overlapping keys (non-dict values)": (({"a": 1}, {"b": 2}), {"a": 1, "b": 2}),
    "Nested dictionaries": (({"a": {"b": 1}}, {"a": {"c": 2}}), {"a": {"b": 1, "c": 2}}),
    "Deeply nested dictionaries": (({"a": {"b": {"c": 1}}}, {"a": {"b": {"d": 2}}}),
                                   {"a": {"b": {"c": 1, "d": 2}}}),
    "Overwriting a dict with a non-dict": (({"a": {"b": 1}}, {"a": 2}), {"a": 2}),
    "Merging three dictionaries": (({"a": 1}, {"b": 2}, {"c": 3}), {"a": 1, "b": 2, "c": 3}),
    "Complex nested merge scenario": (({"a": {"b": 1}}, {"a": {"c": {"d": 2}}}),
                                      {"a": {"b": 1, "c": {"d": 2}}}),
}


@pytest.mark.parametrize(
        "dicts, expected",
        test_merge_dicts_data.values(),
        ids=test_merge_dicts_data.keys())
def test_merge(dicts: tuple[dict], expected: dict):
    assert merge_dicts(*dicts) == expected


@pytest.fixture(scope="module", params=[
    Plotter(), Plotterly(), AnimationPlotter(), AnimatedPlotterly(timesteps=timesteps)])
def plotters(request):
    return request.param


@pytest.fixture(scope="module", params=[obstacle_list[0], obstacle_list])
def obstacles(request):
    return request.param


def test_obstacles(plotters, obstacles):
    if isinstance(plotters, AnimationPlotter):
        with pytest.raises(NotImplementedError):
            plotters.plot_obstacles(obstacles)
    else:
        plotters.plot_ground_truths(truth, [0, 1])
        plotters.plot_measurements(all_measurements, [0, 1])
        plotters.plot_tracks(track, [0, 1])
        plotters.plot_obstacles(obstacles)


def test_plotter_show(monkeypatch):
    """Plotter.show should forward to matplotlib.pyplot.show (#739)."""
    called = {}

    def fake_show(*args, **kwargs):
        called['args'] = args
        called['kwargs'] = kwargs
        return 'shown'

    monkeypatch.setattr('stonesoup.plotter.plt.show', fake_show)
    plotter = Plotter()
    assert plotter.show(block=False) == 'shown'
    assert called['kwargs'] == {'block': False}


def test_plotterly_show(monkeypatch):
    """Plotterly.show should forward to the underlying figure.show (#739)."""
    called = {}

    plotter = Plotterly()

    def fake_show(*args, **kwargs):
        called['args'] = args
        called['kwargs'] = kwargs
        return 'shown'

    monkeypatch.setattr(plotter.fig, 'show', fake_show)
    assert plotter.show(renderer='json') == 'shown'
    assert called['kwargs'] == {'renderer': 'json'}


@pytest.fixture
def metrics():
    return {
        generator_name: {'Metric': TimeRangeMetric(
            title='Metric', generator=None,
            value=[SingleTimeMetric(title='Metric', value=n*k, timestamp=timestamp, generator=None)
                   for k, timestamp in enumerate(timesteps)])}
        for n, generator_name in enumerate(('A', 'B', 'C'))}


@pytest.mark.parametrize("linestyle, expected", [
    (None, ['-', '-', '-']),  # default
    (':', [':', ':', ':']),
    ((0, (5, 5)), ['--', '--', '--']),  # tuple dash pattern (reported by matplotlib as '--')
    (['-', '--', ':'], ['-', '--', ':']),
])
def test_metric_plotter_linestyle(metrics, linestyle, expected):
    kwargs = {} if linestyle is None else {'linestyle': linestyle}
    plotter = MetricPlotter()
    plotter.plot_metrics(metrics, color=['red', 'green', 'blue'], **kwargs)
    axis = plotter.axes[0]
    assert [line.get_linestyle() for line in axis.lines] == expected
    assert [line.get_linestyle() for line in axis.get_legend().get_lines()] == expected
    assert [line.get_color() for line in axis.lines] == ['red', 'green', 'blue']
