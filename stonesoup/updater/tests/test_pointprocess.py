"""Test for updater.gaussianmixture module"""
import pytest
import numpy as np
from scipy.stats import multivariate_normal


from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.multihypothesis import MultipleHypothesis
from stonesoup.types.prediction import (
    GaussianMeasurementPrediction, TaggedWeightedGaussianStatePrediction)
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import (
    KalmanUpdater, ExtendedKalmanUpdater, UnscentedKalmanUpdater)
from stonesoup.updater.pointprocess import PHDUpdater, LCCUpdater


@pytest.mark.parametrize(
    "UpdaterClass",
    [
        # Standard Kalman
        KalmanUpdater,
        # Extended Kalman
        ExtendedKalmanUpdater,
        # Unscented Kalman
        UnscentedKalmanUpdater,
    ],
    ids=["standard", "extended", "unscented"]
    )
def test_phd_init(UpdaterClass, measurement_model, prediction, measurement):
    # Initialise a kalman updater
    underlying_updater = UpdaterClass(measurement_model=measurement_model)
    phd_updater = PHDUpdater(updater=underlying_updater)
    assert isinstance(phd_updater.updater, UpdaterClass)


@pytest.mark.parametrize(
    "UpdaterClass",
    [
        # Standard Kalman
        KalmanUpdater,
        # Extended Kalman
        ExtendedKalmanUpdater,
        # Unscented Kalman
        UnscentedKalmanUpdater,
    ],
    ids=["standard", "extended", "unscented"]
    )
def test_phd_single_component_update(UpdaterClass, measurement_model,
                                     prediction, measurement):
    eval_measurement_prediction = GaussianMeasurementPrediction(
        measurement_model.matrix()@prediction.mean,
        measurement_model.matrix()@prediction.covar@measurement_model.matrix().T
        + measurement_model.covar(),
        cross_covar=prediction.covar@measurement_model.matrix().T)
    kalman_gain = eval_measurement_prediction.cross_covar@np.linalg.inv(
        eval_measurement_prediction.covar)
    eval_posterior = GaussianState(
        prediction.mean
        + kalman_gain@(measurement.state_vector
                       - eval_measurement_prediction.mean),
        prediction.covar
        - kalman_gain@eval_measurement_prediction.covar@kalman_gain.T)

    underlying_updater = UpdaterClass(measurement_model=measurement_model)
    measurement_prediction = underlying_updater.predict_measurement(prediction)

    phd_updater = PHDUpdater(updater=underlying_updater, prob_detection=0.9)
    hypotheses = [MultipleHypothesis([SingleHypothesis(
                                    prediction=prediction,
                                    measurement=measurement)]),
                  MultipleHypothesis([SingleHypothesis(
                                    prediction=prediction,
                                    measurement=None)])]

    updated_mixture = phd_updater.update(hypotheses)
    # One for updated component, one for missed detection
    assert len(updated_mixture) == 2
    # Check updated component
    updated_component = updated_mixture[0]
    assert np.allclose(updated_component.mean, eval_posterior.mean, 0, atol=1.e-14)
    assert np.allclose(updated_component.covar, eval_posterior.covar, 0, atol=1.e-14)
    assert updated_component.timestamp == measurement.timestamp
    prob_detection = 0.9
    prob_survival = 1
    q = multivariate_normal.pdf(
                    measurement.state_vector.flatten(),
                    mean=measurement_prediction.mean.flatten(),
                    cov=measurement_prediction.covar
                )
    clutter_density = 1e-26
    new_weight = (prob_detection*prediction.weight*q*prob_survival) / \
        ((prob_detection*prediction.weight*q*prob_survival)+clutter_density)
    assert updated_component.weight == new_weight
    # Check miss detected component
    miss_detected_component = updated_mixture[1]
    assert np.allclose(miss_detected_component.mean, prediction.mean, 0, atol=1.e-14)
    assert np.allclose(miss_detected_component.covar, prediction.covar, 0, atol=1.e-14)
    assert miss_detected_component.timestamp == prediction.timestamp
    l1 = 1
    assert miss_detected_component.weight == prediction.weight * (1-prob_detection)*l1


@pytest.mark.parametrize(
    "UpdaterClass",
    [
        # Standard Kalman
        KalmanUpdater,
        # Extended Kalman
        ExtendedKalmanUpdater,
        # Unscented Kalman
        UnscentedKalmanUpdater,
    ],
    ids=["standard", "extended", "unscented"]
    )
def test_lcc_single_component_update(UpdaterClass, measurement_model,
                                     prediction, measurement):
    eval_measurement_prediction = GaussianMeasurementPrediction(
        measurement_model.matrix()@prediction.mean,
        measurement_model.matrix()@prediction.covar@measurement_model.matrix().T
        + measurement_model.covar(),
        cross_covar=prediction.covar@measurement_model.matrix().T)
    kalman_gain = eval_measurement_prediction.cross_covar@np.linalg.inv(
        eval_measurement_prediction.covar)
    eval_posterior = GaussianState(
        prediction.mean
        + kalman_gain@(measurement.state_vector
                       - eval_measurement_prediction.mean),
        prediction.covar
        - kalman_gain@eval_measurement_prediction.covar@kalman_gain.T)

    underlying_updater = UpdaterClass(measurement_model=measurement_model)
    measurement_prediction = underlying_updater.predict_measurement(prediction)

    phd_updater = LCCUpdater(updater=underlying_updater, prob_detection=0.9)
    hypotheses = [MultipleHypothesis([SingleHypothesis(
                                    prediction=prediction,
                                    measurement=measurement)]),
                  MultipleHypothesis([SingleHypothesis(
                                    prediction=prediction,
                                    measurement=None)])]

    updated_mixture = phd_updater.update(hypotheses)
    # One for updated component, one for missed detection
    assert len(updated_mixture) == 2
    # Check updated component
    updated_component = updated_mixture[0]
    assert np.allclose(updated_component.mean, eval_posterior.mean, 0, atol=1.e-14)
    assert np.allclose(updated_component.covar, eval_posterior.covar, 0, atol=1.e-14)
    assert updated_component.timestamp == measurement.timestamp
    prob_detection = 0.9
    prob_survival = 1
    q = multivariate_normal.pdf(
                    measurement.state_vector.flatten(),
                    mean=measurement_prediction.mean.flatten(),
                    cov=measurement_prediction.covar
                )
    clutter_density = 1e-26
    new_weight = (prob_detection*prediction.weight*q*prob_survival) / \
        ((prob_detection*prediction.weight*q*prob_survival)+clutter_density)
    assert updated_component.weight == new_weight
    # Check miss detected component
    miss_detected_component = updated_mixture[1]
    assert np.allclose(miss_detected_component.mean, prediction.mean, 0, atol=1.e-14)
    assert np.allclose(miss_detected_component.covar, prediction.covar, 0, atol=1.e-14)
    assert miss_detected_component.timestamp == prediction.timestamp
    l1 = 1
    assert miss_detected_component.weight == prediction.weight*(1-prob_detection)*l1


@pytest.mark.parametrize("scale", [1, 10])
def test_lcc_second_order_cumulant(scale, timestamp):
    """Test LCC second-order cumulant matches paper and is invariant to measurement units"""
    prob_survival = 0.95
    measurement_model = LinearGaussian(
        ndim_state=2, mapping=[0], noise_covar=np.array([[0.04]]) * scale**2)
    predictions = [
        TaggedWeightedGaussianStatePrediction(
            np.array([[mean], [0.7]]) * scale,
            np.array([[4.1123, 0.0013], [0.0013, 0.0365]]) * scale**2,
            weight=weight, tag=tag, timestamp=timestamp)
        for tag, (mean, weight) in [(1, (-6.45, 0.8)), (2, (-5.9, 0.6)), ('birth', (-6, 0.2))]]
    measurements = [
        Detection(np.array([[value]]) * scale, timestamp=timestamp,
                  measurement_model=measurement_model)
        for value in (-6.23, -5.5)]
    hypotheses = [
        MultipleHypothesis([SingleHypothesis(prediction, measurement)
                            for prediction in predictions])
        for measurement in measurements]
    hypotheses.append(MultipleHypothesis([SingleHypothesis(prediction, None)
                                          for prediction in predictions]))

    prob_detection = 0.9
    clutter_spatial_density = 0.05 / scale
    mean_false_alarms = 1.5
    var_false_alarms = 3
    lcc_updater = LCCUpdater(
        updater=KalmanUpdater(measurement_model), prob_detection=prob_detection,
        clutter_spatial_density=clutter_spatial_density,
        mean_number_of_false_alarms=mean_false_alarms,
        variance_of_false_alarms=var_false_alarms, prob_survival=prob_survival)
    lcc_updater.update(hypotheses)

    # Survival probability only applies to existing (not birth) components
    weights = [prediction.weight * (1 if prediction.tag == 'birth' else prob_survival)
               for prediction in predictions]

    # Expected value from Clark & De Melo (2018), Eqs. (33)-(36)
    c1 = sum(weights)
    alpha = (c1 + mean_false_alarms)**2 / (var_false_alarms - mean_false_alarms)
    l2 = (alpha + len(measurements)) \
        / (alpha + prob_detection*c1 + mean_false_alarms)**2
    mu_zs = [
        sum(prob_detection * weight * multivariate_normal.pdf(
                measurement.state_vector.ravel(),
                mean=(measurement_model.matrix() @ prediction.state_vector).ravel(),
                cov=measurement_model.matrix() @ prediction.covar
                @ measurement_model.matrix().T + measurement_model.covar())
            for prediction, weight in zip(predictions, weights))
        for measurement in measurements]
    expected_c2 = ((1 - prob_detection)*c1)**2 * l2 \
        - sum((mu_z / (mu_z + clutter_spatial_density))**2 for mu_z in mu_zs)

    assert float(lcc_updater.second_order_cumulant) == pytest.approx(expected_c2)
    # Updated cardinality variance (c2 + c1) must be non-negative
    c1_updated = (1 - prob_detection)*c1*(alpha + len(measurements)) \
        / (alpha + prob_detection*c1 + mean_false_alarms) \
        + sum(mu_z / (mu_z + clutter_spatial_density) for mu_z in mu_zs)
    assert float(lcc_updater.second_order_cumulant) + c1_updated >= 0
