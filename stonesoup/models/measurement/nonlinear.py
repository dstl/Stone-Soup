from abc import ABC, abstractmethod
import copy
from collections.abc import Sequence
from typing import Union

from math import sqrt
import numpy as np
from scipy.linalg import inv, pinv
from scipy.stats import multivariate_normal

from ...base import Property, clearable_cached_property
from ...types.numeric import Probability

from ...functions import block_diag, cart2pol, pol2cart, \
    cart2sphere, sphere2cart, cart2angles, \
    build_rotation_matrix, cart2az_el_rg, az_el_rg2cart
from ...types.array import StateVector, CovarianceMatrix, StateVectors
from ...types.angle import Bearing, Elevation, Azimuth
from ..base import LinearModel, GaussianModel, ReversibleModel
from .base import MeasurementModel


# Analytic Jacobian helpers. These take Python floats, so that a singularity (e.g. a target at
# the sensor position) raises :class:`ZeroDivisionError`, rather than giving infinite or NaN
# values, letting the caller fall back to a finite difference approximation.

def _polar_jacobian(x, y):
    """Jacobian of bearing :math:`\\phi` and range :math:`r` (rows) with respect to Cartesian
    :math:`x, y` (columns), as per :func:`~.cart2pol`."""
    rho2 = x*x + y*y
    rho = sqrt(rho2)
    return np.array([[-y/rho2, x/rho2],
                     [x/rho, y/rho]])


def _spherical_jacobian(x, y, z):
    """Jacobian of elevation :math:`\\theta`, bearing :math:`\\phi` and range :math:`r` (rows)
    with respect to Cartesian :math:`x, y, z` (columns), as per :func:`~.cart2sphere`."""
    rxy2 = x*x + y*y
    rxy = sqrt(rxy2)
    r2 = rxy2 + z*z
    r = sqrt(r2)
    rxy_r2 = rxy * r2
    return np.array([[-x*z/rxy_r2, -y*z/rxy_r2, rxy/r2],
                     [-y/rxy2, x/rxy2, 0.],
                     [x/r, y/r, z/r]])


def _range_rate_jacobian(pos, vel):
    """Jacobian of range rate :math:`\\dot{r}=\\mathbf{p}\\cdot\\mathbf{v}/\\|\\mathbf{p}\\|`
    with respect to relative position :math:`\\mathbf{p}` and velocity :math:`\\mathbf{v}`, as
    a tuple of two 1D arrays. The range rate is invariant to rotation, so these can be in
    either the world or sensor frame."""
    inv_r = 1 / sqrt(float(pos @ pos))  # Python float division, so raises if zero
    unit = pos * inv_r
    return (vel - float(unit @ vel)*unit) * inv_r, unit


class CombinedReversibleGaussianMeasurementModel(ReversibleModel, GaussianModel, MeasurementModel):
    r"""Combine multiple models into a single model by stacking them.

    The assumption is that all models are Gaussian, and must be combination of
    :class:`~.LinearModel` and :class:`~.NonLinearModel` models. They must all
    expect the same dimension state vector (i.e. have the same
    :attr:`~.MeasurementModel.ndim_state`), using model mapping as appropriate.

    This also implements the :meth:`inverse_function`, but will raise a
    :exc:`NotImplementedError` if any model isn't either a
    :class:`~.LinearModel` or :class:`~.ReversibleModel`.
    """
    model_list: Sequence[GaussianModel] = Property(doc="List of Measurement Models.")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        for model in self.model_list:
            if model.ndim_state != self.ndim_state:
                raise ValueError("Models must all have the same `ndim_state`")

    @property
    def ndim_state(self) -> int:
        """Number of state dimensions"""
        return self.model_list[0].ndim_state

    @property
    def ndim_meas(self) -> int:
        return sum(model.ndim_meas for model in self.model_list)

    @property
    def mapping(self):
        return [x for model in self.model_list for x in model.mapping]

    def function(self, state, *args, **kwargs) -> StateVector:
        state_vectors = [model.function(state, *args, **kwargs) for model in self.model_list]
        return np.vstack(state_vectors).view(type(state_vectors[0]))

    def jacobian(self, state, **kwargs):
        return np.vstack([model.jacobian(state, **kwargs) for model in self.model_list])

    @staticmethod
    def _linear_inverse_function(model, state, **kwargs):
        model_matrix = model.matrix(**kwargs)
        inv_model_matrix = pinv(model_matrix)

        return inv_model_matrix @ state.state_vector

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        state = copy.copy(detection)
        ndim_count = 0
        state_vector = np.zeros((self.ndim_state, detection.state_vector.shape[1]))
        for model in self.model_list:
            state.state_vector = detection.state_vector[ndim_count:model.ndim_meas + ndim_count, :]
            if isinstance(model, ReversibleModel):
                state_vector += model.inverse_function(state, **kwargs)
            elif isinstance(model, LinearModel):
                state_vector += self._linear_inverse_function(model, state, **kwargs)
            else:
                raise NotImplementedError(
                    "Model {!r} not reversible".format(type(model)))
            ndim_count += model.ndim_meas

        return StateVectors(state_vector)

    def covar(self, **kwargs) -> CovarianceMatrix:
        return block_diag(
            *(model.covar(**kwargs) for model in self.model_list)
        ).view(CovarianceMatrix)

    def rvs(self, num_samples=1, random_state=None, default_random_state=None,
            **kwargs) -> Union[StateVector, StateVectors]:
        # Unseeded sub-models inherit this model's random state (or that inherited by it)
        _, random_kwargs = self._get_random_kwargs(random_state, default_random_state)
        rvs_vectors = np.vstack([model.rvs(num_samples, **random_kwargs, **kwargs)
                                 for model in self.model_list])
        if num_samples == 1:
            return rvs_vectors.view(StateVector)
        else:
            return rvs_vectors.view(StateVectors)


class NonLinearGaussianMeasurement(MeasurementModel, GaussianModel, ABC):
    r"""This class combines the MeasurementModel, NonLinearModel and \
    GaussianModel classes. It is not meant to be instantiated directly \
    but subclasses should be derived from this class.
    """
    noise_covar: CovarianceMatrix = Property(doc="Noise covariance")
    rotation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array of angles (rad), specifying the clockwise rotation "
            "around each Cartesian axis in the order :math:`x,y,z`. "
            "The rotation angles are positive if the rotation is in the "
            "counter-clockwise direction when viewed by an observer looking "
            "along the respective rotation axis, towards the origin.")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if not isinstance(self.noise_covar, CovarianceMatrix):
            self.noise_covar = CovarianceMatrix(self.noise_covar)

    def covar(self, **kwargs) -> CovarianceMatrix:
        """Returns the measurement model noise covariance matrix.

        Returns
        -------
        :class:`~.CovarianceMatrix` of shape\
        (:py:attr:`~ndim_meas`, :py:attr:`~ndim_meas`)
            The measurement noise covariance.
        """

        return self.noise_covar

    @clearable_cached_property('rotation_offset')
    def rotation_matrix(self) -> np.ndarray:
        """3D axis rotation matrix"""
        return build_rotation_matrix(self.rotation_offset)


class _AngleNonLinearGaussianMeasurement(NonLinearGaussianMeasurement):
    @abstractmethod
    def _function(self, state, noise=False, **kwargs):
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def _typed_vector():
        raise NotImplementedError

    def function(self, state, noise=False, **kwargs) -> Union[StateVector, StateVectors]:
        return self._typed_vector() + self._function(state, noise, **kwargs)

    def rvs(self, num_samples=1, **kwargs) -> Union[StateVector, StateVectors]:
        return self._typed_vector() + super().rvs(num_samples, **kwargs)

    def jacobian(self, state, **kwargs):
        """Model jacobian matrix :math:`H_{jac}`

        This is calculated analytically, except where the model function isn't differentiable
        (e.g. a target at the sensor position, where bearing is undefined), where a finite
        difference approximation is used instead.

        Parameters
        ----------
        state : :class:`~.State`
            An input state

        Returns
        -------
        :class:`numpy.ndarray` of shape (:py:attr:`~ndim_meas`, \
        :py:attr:`~ndim_state`)
            The model jacobian matrix evaluated around the given state vector.

        Note
        ----
        The analytic Jacobian is calculated by the private method ``_jacobian()``. Subclasses
        which change the model function (e.g. overriding :meth:`function`) should also override
        ``_jacobian()``, either to calculate their own analytic Jacobian, or to raise
        :class:`NotImplementedError` to use a finite difference approximation instead.
        """
        try:
            return self._jacobian(state, **kwargs)
        except (NotImplementedError, ZeroDivisionError):
            return super().jacobian(state, **kwargs)

    def _jacobian(self, state, **kwargs):
        # Analytic Jacobian, taking the same arguments and returning the same as `jacobian`.
        # Raise ZeroDivisionError where undefined (e.g. at a singularity), or
        # NotImplementedError if there is no analytic Jacobian, to fall back to a finite
        # difference approximation.
        raise NotImplementedError

    def _offset_position(self, state, ndim=3):
        """Position of target relative to sensor in world frame, as a 1D float array"""
        mapping = self.mapping[:ndim]
        return (np.asarray(state.state_vector, dtype=np.float64)[mapping, 0]
                - np.asarray(self.translation_offset, dtype=np.float64)[:ndim, 0])

    def _offset_velocity(self, state):
        """Velocity of target relative to sensor in world frame, as a 1D float array"""
        return (np.asarray(state.state_vector, dtype=np.float64)[self.velocity_mapping, 0]
                - np.asarray(self.velocity, dtype=np.float64)[:, 0])

    def logpdf(self, state1, state2, **kwargs) -> Union[float, np.ndarray]:
        covar = self.covar(**kwargs)

        # If model has None-type covariance or contains None, it does not represent a Gaussian
        if covar is None or None in covar:
            raise ValueError("Cannot generate pdf from None-type covariance")

        # Calculate difference before to handle custom types (mean defaults to zero)
        # This is required as log pdf converts arrays to floats
        vector = state1.state_vector.astype(np.float64) - self._function(state2, **kwargs)
        for dim, val in enumerate(self._typed_vector().ravel()):
            mod_angle = getattr(type(val), 'mod_angle_difference', None)
            if mod_angle is not None:
                vector[dim, :] = mod_angle(vector[dim, :])

        likelihood = np.atleast_1d(multivariate_normal.logpdf(vector.T, cov=covar))

        if len(likelihood) == 1:
            likelihood = likelihood[0]

        return likelihood


class CartesianToElevationBearingRange(_AngleNonLinearGaussianMeasurement, ReversibleModel):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`), elevation (:math:`\theta`) and range (:math:`r`), with \
    Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \theta \\
                \phi \\
                r
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                asin(\mathcal{z}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\theta}^2 & 0 & 0 \\
            0 & \sigma_{\phi}^2 & 0 \\
            0 & 0 & \sigma_{r}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    The current implementation of this class assumes a 3D Cartesian plane.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the Cartesian origin offset in terms of :math:`x,y,z` "
            "coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 3

    def _function(self, state, noise=False, **kwargs) -> StateVector:
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Convert to Spherical
        rho, phi, theta = cart2sphere(xyz_rot[0, :], xyz_rot[1, :], xyz_rot[2, :])

        return StateVectors([theta, phi, rho]) + noise

    def _jacobian(self, state, **kwargs):
        x, y, z = (self.rotation_matrix @ self._offset_position(state)).tolist()
        jac = np.zeros((3, self.ndim_state))
        jac[:, self.mapping] = _spherical_jacobian(x, y, z) @ self.rotation_matrix
        return jac

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        # Cast to float to drop the angle types, which don't survive the conversion below
        state_vector = detection.state_vector.astype(np.float64)
        theta, phi, rho = state_vector[0, :], state_vector[1, :], state_vector[2, :]
        xyz = np.array(sphere2cart(rho, phi, theta))

        inv_rotation_matrix = inv(self.rotation_matrix)
        xyz = inv_rotation_matrix @ xyz

        res = np.zeros((self.ndim_state, state_vector.shape[1]))
        res[self.mapping, :] = xyz + self.translation_offset

        return StateVectors(res)

    @staticmethod
    def _typed_vector():
        return np.array([[Elevation(0.)], [Bearing(0.)], [0.]])


class CartesianToBearingRange(_AngleNonLinearGaussianMeasurement, ReversibleModel):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`) and range (:math:`r`), with Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \phi \\
                r
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\phi}^2 & 0 \\
            0 & \sigma_{r}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 2 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`) and second (i.e. \
    :py:attr:`mapping[1]`) elements contain the state index of the \
    :math:`x` and :math:`y` coordinates, respectively.

    Note
    ----
    The current implementation of this class assumes a 2D Cartesian plane.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default=None,
        doc="A 2x1 array specifying the origin offset in terms of :math:`x,y` coordinates.")

    def __init__(self, *args, **kwargs):
        """
        Ensure that the translation offset is initiated
        """
        super().__init__(*args, **kwargs)
        # Set values to defaults if not provided
        if self.translation_offset is None:
            self.translation_offset = StateVector([0.] * len(self.mapping))

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 2

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        if not ((self.rotation_offset[0] == 0)
                and (self.rotation_offset[1] == 0)):
            raise RuntimeError(
                "Measurement model assumes 2D space. \
                Rotation in 3D space is unsupported at this time.")

        # Cast to float to drop the angle types, which don't survive the conversion below
        state_vector = detection.state_vector.astype(np.float64)
        x, y = pol2cart(state_vector[1, :], state_vector[0, :])

        xyz = np.array([x, y, np.zeros(state_vector.shape[1])])
        inv_rotation_matrix = inv(self.rotation_matrix)
        xyz = inv_rotation_matrix @ xyz
        xy = xyz[0:2]

        res = np.zeros((self.ndim_state, state_vector.shape[1]))
        res[self.mapping[:2], :] = xy + self.translation_offset[:2, :]

        return StateVectors(res)

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = np.array([state.state_vector[self.mapping[0], :] - self.translation_offset[0, 0],
                        state.state_vector[self.mapping[1], :] - self.translation_offset[1, 0],
                        [0] * state.state_vector.shape[1]
                        ])

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Covert to polar
        rho, phi = cart2pol(*xyz_rot[:2, :])
        return StateVectors([phi, rho]) + noise

    def _jacobian(self, state, **kwargs):
        # Target z is taken as zero, so only the x-y block of the rotation applies
        rotation = self.rotation_matrix[:2, :2]
        x, y = (rotation @ self._offset_position(state, 2)).tolist()
        jac = np.zeros((2, self.ndim_state))
        jac[:, self.mapping[:2]] = _polar_jacobian(x, y) @ rotation
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Bearing(0)], [0.]])


class Cartesian3DToBearingRange(_AngleNonLinearGaussianMeasurement):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`) and slant range (:math:`r`) of a target in 3D space, with \
    Gaussian noise in each dimension.

    This is suited to 2D radars, which measure range to a target in 3D, but provide no \
    elevation measurement. Unlike :class:`~.CartesianToBearingRange`, the range is the full 3D \
    (slant) range, so the target height contributes to the measured range.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \phi \\
                r
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\phi}^2 & 0 \\
            0 & \sigma_{r}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    This model isn't reversible, as the elevation of the target isn't observed.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the Cartesian origin offset in terms of :math:`x,y,z` "
            "coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 2

    def _function(self, state, noise=False, **kwargs) -> StateVector:
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Convert to Spherical, dropping elevation
        rho, phi, _ = cart2sphere(xyz_rot[0, :], xyz_rot[1, :], xyz_rot[2, :])

        return StateVectors([phi, rho]) + noise

    def _jacobian(self, state, **kwargs):
        x, y, z = (self.rotation_matrix @ self._offset_position(state)).tolist()
        jac = np.zeros((2, self.ndim_state))
        jac[:, self.mapping] = _spherical_jacobian(x, y, z)[1:, :] @ self.rotation_matrix
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Bearing(0.)], [0.]])


class CartesianToElevationBearing(_AngleNonLinearGaussianMeasurement):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`) and elevation (:math:`\theta`) and with \
    Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \theta \\
                \phi
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                asin(\mathcal{z}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                atan2(\mathcal{y},\mathcal{x}) \\
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\theta}^2 & 0 \\
            0 & \sigma_{\phi}^2\\
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements  \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    The current implementation of this class assumes a 3D Cartesian plane.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the origin offset in terms of :math:`x,y,z` coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 2

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Convert to Angles
        phi, theta = cart2angles(xyz_rot[0, :], xyz_rot[1, :], xyz_rot[2, :])

        return StateVectors([theta, phi]) + noise

    def _jacobian(self, state, **kwargs):
        x, y, z = (self.rotation_matrix @ self._offset_position(state)).tolist()
        jac = np.zeros((2, self.ndim_state))
        jac[:, self.mapping] = _spherical_jacobian(x, y, z)[:2, :] @ self.rotation_matrix
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Elevation(0.)], [Bearing(0.)]])


class Cartesian2DToBearing(_AngleNonLinearGaussianMeasurement):
    r"""This is a class implementation of a time-invariant measurement model, where measurements \
    are assumed to be received in the form of bearing (:math:`\phi`) with Gaussian noise.

    The model is described by the following equations:

    .. math::

      \phi_t = h(\vec{x}_t, v_t)

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,v_t) = atan2(\mathcal{y},\mathcal{x}) + v_t

    * :math:`v_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      v_t \sim \mathcal{N}(0,\sigma_{\phi}^2)

    The :py:attr:`mapping` property of the model is a 2 element vector, whose first \
    (i.e. :py:attr:`mapping[0]`) and second (i.e. :py:attr:`mapping[1]`) elements contain the \
    state index of the :math:`x` and :math:`y` coordinates, respectively.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.]]),
        doc="A 2x1 array specifying the origin offset in terms of :math:`x,y` coordinates.")

    @property
    def ndim_meas(self):
        """ndim_meas getter method

            Returns
            -------
            :class:`int`
                The number of measurement dimensions
            """
        return 1

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = np.array([state.state_vector[self.mapping[0], :] - self.translation_offset[0, 0],
                        state.state_vector[self.mapping[1], :] - self.translation_offset[1, 0],
                        [0] * state.state_vector.shape[1]
                        ])

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Covert to polar
        _, phi = cart2pol(*xyz_rot[:2, :])

        return StateVectors([phi]) + noise

    def _jacobian(self, state, **kwargs):
        # Target z is taken as zero, so only the x-y block of the rotation applies
        rotation = self.rotation_matrix[:2, :2]
        x, y = (rotation @ self._offset_position(state, 2)).tolist()
        rho2 = x*x + y*y
        jac = np.zeros((1, self.ndim_state))
        jac[:, self.mapping[:2]] = np.array([[-y/rho2, x/rho2]]) @ rotation
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Bearing(0.)]])


class CartesianToBearingRangeRate(_AngleNonLinearGaussianMeasurement):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`), range (:math:`r`) and range-rate (:math:`\dot{r}`),
    with Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \phi \\
                r \\
                \dot{r}
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2} \\
                (x\dot{x} + y\dot{y})/\sqrt{x^2 + y^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance
      :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\phi}^2 & 0 & 0\\
            0 & \sigma_{r}^2 & 0 \\
            0 & 0 & \sigma_{\dot{r}}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    This class implementation assuming at 3D cartesian space, it therefore \
    expects a 6D state space.
    """

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the origin offset in terms of :math:`x,y` coordinates.")
    velocity_mapping: tuple[int, int, int] = Property(
        default=(1, 3, 5),
        doc="Mapping to the targets velocity within its state space")
    velocity: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the sensor velocity in terms of :math:`x,y,z` coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 3

    def _function(self, state, noise=False, **kwargs):

        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset in position to enable range and angles to be determined
        xy_pos = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates based upon the sensor_velocity
        xy_rot = self.rotation_matrix @ xy_pos

        # Convert to Spherical
        rho, phi, _ = cart2sphere(xy_rot[0, :], xy_rot[1, :], xy_rot[2, :])

        # Determine the net velocity component in the engagement
        xy_vel = state.state_vector[self.velocity_mapping, :] - self.velocity

        # Use polar to calculate range rate
        rr = np.einsum('ij,ij->j', xy_pos, xy_vel) / np.linalg.norm(xy_pos, axis=0)

        return StateVectors([phi, rho, rr]) + noise

    def _jacobian(self, state, **kwargs):
        pos = self._offset_position(state)
        x, y, z = (self.rotation_matrix @ pos).tolist()
        jac = np.zeros((3, self.ndim_state))
        jac[:2, self.mapping] = _spherical_jacobian(x, y, z)[1:, :] @ self.rotation_matrix
        jac[2, self.mapping], jac[2, self.velocity_mapping] = _range_rate_jacobian(
            pos, self._offset_velocity(state))
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Bearing(0)], [0.], [0.]])


class CartesianToBearingRangeRate2D(_AngleNonLinearGaussianMeasurement):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of bearing \
    (:math:`\phi`), range (:math:`r`) and range-rate (:math:`\dot{r}`),
    with Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \phi \\
                r \\
                \dot{r}
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2} \\
                (x\dot{x} + y\dot{y})/\sqrt{x^2 + y^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance
      :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\phi}^2 & 0 & 0\\
            0 & \sigma_{r}^2 & 0 \\
            0 & 0 & \sigma_{\dot{r}}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 2 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`) and second (i.e. \
    :py:attr:`mapping[1]`) elements \
    contain the state index of the :math:`x` and :math:`y`  \
    coordinates, respectively.

    Note
    ----
    This class implementation assuming a 2D cartesian space, it therefore \
    expects a 4D state space.
    """

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.]]),
        doc="A 2x1 array specifying the origin offset in terms of :math:`x,y` coordinates.")
    velocity_mapping: tuple[int, int] = Property(
        default=(1, 3),
        doc="Mapping to the targets velocity within its state space")
    velocity: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.]]),
        doc="A 2x1 array specifying the sensor velocity in terms of :math:`x,y` coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 3

    def _function(self, state, noise=False, **kwargs) -> StateVector:
        r"""Model function :math:`h(\vec{x}_t,\vec{v}_t)`

        Parameters
        ----------
        state: :class:`~.State`
            An input state
        noise: :class:`numpy.ndarray` or bool
            An externally generated random process noise sample (the default is
            `False`, in which case no noise will be added
            if 'True', the output of :meth:`~.Model.rvs` is added)

        Returns
        -------
        :class:`numpy.ndarray` of shape (:py:attr:`~ndim_state`, 1)
            The model function evaluated given the provided time interval.

        """

        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset in position to enable range and angles to be determined
        xy_pos = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates based upon the sensor_velocity
        xy_rot = self.rotation_matrix[:len(self.mapping), :len(self.mapping)] @ xy_pos

        # Convert to Polar
        rho, phi = cart2pol(xy_rot[0, :], xy_rot[1, :])

        # Determine the net velocity component in the engagement
        xy_vel = state.state_vector[self.velocity_mapping, :] - self.velocity

        # Use polar to calculate range rate
        rr = np.einsum('ij,ij->j', xy_pos, xy_vel) / np.linalg.norm(xy_pos, axis=0)

        return StateVectors([phi, rho, rr]) + noise

    def _jacobian(self, state, **kwargs):
        rotation = self.rotation_matrix[:2, :2]
        pos = self._offset_position(state, 2)
        x, y = (rotation @ pos).tolist()
        jac = np.zeros((3, self.ndim_state))
        jac[:2, self.mapping] = _polar_jacobian(x, y) @ rotation
        jac[2, self.mapping], jac[2, self.velocity_mapping] = _range_rate_jacobian(
            pos, self._offset_velocity(state))
        return jac

    @staticmethod
    def _typed_vector():
        return np.array([[Bearing(0.)], [0.], [0.]])


class CartesianToElevationBearingRangeRate(_AngleNonLinearGaussianMeasurement, ReversibleModel):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of elevation \
    (:math:`\theta`),  bearing (:math:`\phi`), range (:math:`r`) and
    range-rate (:math:`\dot{r}`), with Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \theta \\
                \phi \\
                r \\
                \dot{r}
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                asin(\mathcal{z}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2} \\
                (x\dot{x} + y\dot{y} + z\dot{z})/\sqrt{x^2 + y^2 + z^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\theta}^2 & 0 & 0 & 0\\
            0 & \sigma_{\phi}^2 & 0 & 0\\
            0 & 0 & \sigma_{r}^2 & 0\\
            0 & 0 & 0 & \sigma_{\dot{r}}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    This class implementation assuming at 3D cartesian space, it therefore \
    expects a 6D or 9D state space.
    """

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the origin offset in terms of :math:`x,y,z` coordinates.")
    velocity_mapping: tuple[int, int, int] = Property(
        default=(1, 3, 5),
        doc="Mapping to the targets velocity within its state space")
    velocity: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the sensor velocity in terms of :math:`x,y,z` coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 4

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset in position to enable range and angles to be determined
        xyz_pos = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates based upon the sensor_velocity
        xyz_rot = self.rotation_matrix @ xyz_pos

        # Convert to Spherical
        rho, phi, theta = cart2sphere(xyz_rot[0, :], xyz_rot[1, :], xyz_rot[2, :])

        # Determine the net velocity component in the engagement
        xyz_vel = state.state_vector[self.velocity_mapping, :] - self.velocity

        # Use polar to calculate range rate
        rr = np.einsum('ij,ij->j', xyz_pos, xyz_vel) / np.linalg.norm(xyz_pos, axis=0)

        return StateVectors([theta,
                             phi,
                             rho,
                             rr]) + noise

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        # Cast to float to drop the angle types, which don't survive the conversion below
        state_vector = detection.state_vector.astype(np.float64)
        theta, phi, rho, rho_rate = (state_vector[0, :], state_vector[1, :],
                                     state_vector[2, :], state_vector[3, :])

        xyz = np.array(sphere2cart(rho, phi, theta))
        # because only rho_rate is known, only the components in
        # x,y and z of the range rate can be found.
        xyz_rate = np.array(sphere2cart(rho_rate, phi, theta))

        inv_rotation_matrix = inv(self.rotation_matrix)

        out_vector = np.zeros((self.ndim_state, state_vector.shape[1]))
        out_vector[self.mapping, :] = inv_rotation_matrix @ xyz + self.translation_offset
        out_vector[self.velocity_mapping, :] = inv_rotation_matrix @ xyz_rate + self.velocity

        return StateVectors(out_vector)

    @staticmethod
    def _typed_vector():
        return np.array([[Elevation(0)], [Bearing(0)], [0.], [0.]])

    def _jacobian(self, state, **kwargs):
        pos = self._offset_position(state)
        x, y, z = (self.rotation_matrix @ pos).tolist()
        jac = np.zeros((4, self.ndim_state))
        jac[:3, self.mapping] = _spherical_jacobian(x, y, z) @ self.rotation_matrix
        jac[3, self.mapping], jac[3, self.velocity_mapping] = _range_rate_jacobian(
            pos, self._offset_velocity(state))
        return jac


class CartesianToElevationRateBearingRateRangeRate(_AngleNonLinearGaussianMeasurement,
                                                   ReversibleModel):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of elevation \
    (:math:`\theta`),  bearing (:math:`\phi`), range (:math:`r`) and
    elevation-rate (:math:`\dot{\theta}`), bearing-rate (:math:`\dot{\phi}`), and
    range-rate (:math:`\dot{r}`), with Gaussian noise in each dimension.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \theta \\
                \phi \\
                r \\
                \dot{\theta} \\
                \dot{\phi} \\
                \dot{r}
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                asin(\mathcal{z}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                atan2(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2} \\
                (\dot{y}\mathcal{x} - \dot{x}\mathcal{y}) / (\mathcal{x}^2 + \mathcal{y}^2)  \\
                (\dot{y}\sqrt{\mathcal{x}^2 + \mathcal{y}^2} - (\mathcal{xy}\cdot\dot{x}\dot{y}/
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2})\mathcal{z}}) / \sqrt{\mathcal{x}^2 +
                \mathcal{y}^2 +\mathcal{z}^2}) \\
                (x\dot{x} + y\dot{y} + z\dot{z})/\sqrt{x^2 + y^2 + z^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\theta}^2 & 0 & 0 & 0 & 0 & 0\\
            0 & \sigma_{\phi}^2 & 0 & 0 & 0 & 0\\
            0 & 0 & \sigma_{r}^2 & 0& 0 & 0\\
            0 & 0 & 0 & \sigma_{\dot{\theta}}^2 & 0 & 0\\
            0 & 0 & 0 & 0 & \sigma_{\dot{\phi}}^2 & 0\\
            0 & 0 & 0 & 0 & 0 & \sigma_{\dot{r}}^2\\
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    This class implementation assumes a 3D cartesian space, it therefore \
    expects a 6D state space.
    """

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the origin offset in terms of :math:`x,y,z` coordinates.")
    velocity_mapping: tuple[int, int, int] = Property(
        default=(1, 3, 5),
        doc="Mapping to the targets velocity within its state space")
    velocity: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the sensor velocity in terms of :math:`x,y,z` coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 6

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset in position to enable range and angles to be determined
        xyz_pos = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates based upon the sensor_velocity
        xyz_pos_rot = self.rotation_matrix @ xyz_pos

        # Determine the net velocity component in the engagement
        xyz_vel = state.state_vector[self.velocity_mapping, :] - self.velocity

        # Rotate velocity into sensor frame
        xyz_vel_rot = self.rotation_matrix @ xyz_vel

        pos = xyz_pos_rot
        vel = xyz_vel_rot

        r, azi, el = cart2sphere(pos[0, :], pos[1, :], pos[2, :])
        r2 = r ** 2  # Squared norm of pos
        rxy = np.linalg.norm(pos[:2], axis=0)  # norm
        rxy2 = rxy ** 2  # squared norm

        # Column-wise dot products, so multiple states are handled independently
        rDot = np.einsum('ij,ij->j', pos, vel) / r  # Radial velocity (dot product)
        rxyDot = np.einsum('ij,ij->j', pos[:2], vel[:2]) / rxy  # rxy dot
        azimuthDot = (vel[1] * pos[0] - vel[0] * pos[1]) / rxy2  # Azimuth rate of change
        elevationDot = (vel[2] * rxy - rxyDot * pos[2]) / r2  # Elevation rate of change

        return StateVectors([el,
                             azi,
                             r,
                             elevationDot,
                             azimuthDot,
                             rDot]) + noise

    def _jacobian(self, state, **kwargs):
        # Work in the sensor frame, as the angle rates aren't invariant to rotation
        pos = self.rotation_matrix @ self._offset_position(state)
        vel = self.rotation_matrix @ self._offset_velocity(state)
        x, y, z = pos.tolist()
        vx, vy, vz = vel.tolist()

        rxy2 = x*x + y*y
        rxy = sqrt(rxy2)
        r2 = rxy2 + z*z
        rxy_dot = (x*vx + y*vy) / rxy
        el_dot = (vz*rxy - z*rxy_dot) / r2
        az_dot = (vy*x - vx*y) / rxy2

        jac_pos = np.zeros((6, 3))
        jac_vel = np.zeros((6, 3))
        jac_pos[:3, :] = _spherical_jacobian(x, y, z)

        # Elevation rate: (vz*rxy - z*rxy_dot)/r^2, with numerator derivatives d_num
        d_rxy_dot_dx = (vx - rxy_dot*x/rxy) / rxy
        d_rxy_dot_dy = (vy - rxy_dot*y/rxy) / rxy
        d_num = (vz*x/rxy - z*d_rxy_dot_dx, vz*y/rxy - z*d_rxy_dot_dy, -rxy_dot)
        jac_pos[3, :] = [(d_num[0] - 2*x*el_dot) / r2,
                         (d_num[1] - 2*y*el_dot) / r2,
                         (d_num[2] - 2*z*el_dot) / r2]
        jac_vel[3, :] = [-z*x/(rxy*r2), -z*y/(rxy*r2), rxy/r2]

        # Azimuth rate: (vy*x - vx*y)/rxy^2
        jac_pos[4, :] = [(vy - 2*x*az_dot) / rxy2, (-vx - 2*y*az_dot) / rxy2, 0.]
        jac_vel[4, :] = [-y/rxy2, x/rxy2, 0.]

        # Range rate
        jac_pos[5, :], jac_vel[5, :] = _range_rate_jacobian(pos, vel)

        jac = np.zeros((6, self.ndim_state))
        jac[:, self.mapping] = jac_pos @ self.rotation_matrix
        jac[:, self.velocity_mapping] = jac_vel @ self.rotation_matrix
        return jac

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        # Theta: elevation
        # Phi: azimuth
        # Rho: range
        # Cast to float to drop the angle types, which don't survive the conversion below
        state_vector = detection.state_vector.astype(np.float64)
        theta, phi, rho, theta_rate, phi_rate, rho_rate = (
            state_vector[0, :], state_vector[1, :], state_vector[2, :],
            state_vector[3, :], state_vector[4, :], state_vector[5, :])

        xyz = np.array(sphere2cart(rho, phi, theta))

        x_rate = (rho_rate * np.cos(theta) * np.cos(phi) -
                  rho * theta_rate * np.sin(theta) * np.cos(phi) -
                  rho * phi_rate * np.cos(theta) * np.sin(phi))

        y_rate = (rho_rate * np.cos(theta) * np.sin(phi) -
                  rho * theta_rate * np.sin(theta) * np.sin(phi) +
                  rho * phi_rate * np.cos(theta) * np.cos(phi))

        z_rate = rho_rate * np.sin(theta) + rho * theta_rate * np.cos(theta)

        xyz_rate = np.array([x_rate, y_rate, z_rate])

        inv_rotation_matrix = inv(self.rotation_matrix)

        out_vector = np.zeros((self.ndim_state, state_vector.shape[1]))
        out_vector[self.mapping, :] = inv_rotation_matrix @ xyz + self.translation_offset
        out_vector[self.velocity_mapping, :] = inv_rotation_matrix @ xyz_rate + self.velocity

        return StateVectors(out_vector)

    @staticmethod
    def _typed_vector():
        return np.array([[Elevation(0)], [Bearing(0)], [0.], [0.], [0.], [0.]])


class RangeRangeRateBinning(CartesianToElevationBearingRangeRate):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be in the form of elevation \
    (:math:`\theta`),  bearing (:math:`\phi`), range (:math:`r`) and
    range-rate (:math:`\dot{r}`), with Gaussian noise in each dimension and the
    range and range-rate are binned based on the
    range resolution and range-rate resolution respectively.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \theta \\
                \phi \\
                r \\
                \dot{r}
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                \textrm{asin}(\mathcal{z}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                \textrm{atan2}(\mathcal{y},\mathcal{x}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2} \\
                (x\dot{x} + y\dot{y} + z\dot{z})/\sqrt{x^2 + y^2 + z^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\theta}^2 & 0 & 0 & 0\\
            0 & \sigma_{\phi}^2 & 0 & 0\\
            0 & 0 & \sigma_{r}^2 & 0\\
            0 & 0 & 0 & \sigma_{\dot{r}}^2
            \end{bmatrix}

    The covariances for radar are determined by different factors. The angle error
    is affected by the radar beam width. Range error is affected by the SNR and pulse bandwidth.
    The error for the range rate is dependent on the dwell time.
    The range and range rate are binned to the centre of the cell using

    .. math::

        x = \textrm{floor}(x/\Delta x)*\Delta x + \frac{\Delta x}{2}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    The :py:attr:`velocity_mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`velocity_mapping[0]`), second (i.e. \
    :py:attr:`velocity_mapping[1]`) and third (i.e. :py:attr:`velocity_mapping[2]`) elements \
    contain the state index of the :math:`\dot{x}`, :math:`\dot{y}` and :math:`\dot{z}`  \
    coordinates, respectively.

    Note
    ----
    This class implementation assumes a 3D cartesian space, it therefore \
    expects a 6D state space.
    """

    range_res: float = Property(doc="Size of the range bins in m")
    range_rate_res: float = Property(doc="Size of the velocity bins in m/s")

    @property
    def ndim_meas(self):
        return 4

    def function(self, state, noise=False, **kwargs):
        r"""Model function :math:`h(\vec{x}_t,\vec{v}_t)`

        Parameters
        ----------
        state: :class:`~.StateVector`
            An input state vector for the target

        noise: :class:`numpy.ndarray` or bool
            An externally generated random process noise sample (the default is
            ``False``, in which case no noise will be added and no binning takes place
            if ``True``, the output of :attr:`~.Model.rvs` is added and the
            range and range rate are binned)

        Returns
        -------
        :class:`numpy.ndarray` of shape (:py:attr:`~ndim_state`, 1)
            The model function evaluated given the provided time interval.

        """

        out = super().function(state, noise, **kwargs)

        if isinstance(noise, bool) or noise is None:
            if noise:
                out[2] = np.floor(out[2] / self.range_res) * self.range_res + self.range_res / 2
                out[3] = np.floor(out[3] / self.range_rate_res) * \
                    self.range_rate_res + self.range_rate_res / 2

        return out

    @classmethod
    def _gaussian_integral(cls, a, b, mean, cov):
        # this function is the cumulative probability ranging from a to b for a normal distribution
        return (multivariate_normal.cdf(a, mean=mean, cov=cov)
                - multivariate_normal.cdf(b, mean=mean, cov=cov))

    @classmethod
    def _binned_pdf(cls, measured_value, mean, bin_size, cov):
        # this function finds the probability density of the bin the measured_value is in
        a = np.floor(measured_value / bin_size) * bin_size + bin_size
        b = np.floor(measured_value / bin_size) * bin_size
        return cls._gaussian_integral(a, b, mean, cov) / bin_size

    def pdf(self, state1, state2, **kwargs):
        r"""Model pdf/likelihood evaluation function

        Evaluates the pdf/likelihood of ``state1``, given the state
        ``state2`` which is passed to :meth:`function()`.

        For the first 2 dimensions, this can be written as:

        .. math::

            p = p(y_t | x_t) = \mathcal{N}(y_t; x_t, Q)

        where :math:`y_t` = ``state_vector1``, :math:`x_t` = ``state_vector2``,
         :math:`Q` = :attr:`covar` and :math:`\mathcal{N}` is a normal distribution

        The probability for the binned dimensions, the last 2, can be written as:

        .. math::

            p = P(a \leq \mathcal{N} \leq b)

        In this equation a and b are the edges of the bin.

        Parameters
        ----------
        state1 : :class:`~.State`
        state2 : :class:`~.State`

        Returns
        -------
        : :class:`~.Probability`
            The likelihood of ``state1``, given ``state2``
        """

        # state1 is in measurement space
        # state2 is in state_space
        if (((state1.state_vector[2, 0] - self.range_res / 2) / self.range_res).is_integer()
                and ((state1.state_vector[3, 0] - self.range_rate_res / 2) /
                     self.range_rate_res).is_integer()):
            mean_vector = self.function(state2, noise=False, **kwargs)
            # pdf for the angles
            az_el_pdf = multivariate_normal.pdf(
                state1.state_vector[:2, 0],
                mean=mean_vector[:2, 0],
                cov=self.covar()[:2, :2])

            # pdf for the binned range and velocity
            range_pdf = self._binned_pdf(
                state1.state_vector[2, 0],
                mean_vector[2, 0],
                self.range_res,
                self.covar()[2, 2])
            velocity_pdf = self._binned_pdf(
                state1.state_vector[3, 0],
                mean_vector[3, 0],
                self.range_rate_res,
                self.covar()[3, 3])
            return Probability(range_pdf * velocity_pdf * az_el_pdf)
        else:
            return Probability(0)

    def logpdf(self, *args, **kwargs):
        # As pdf replaced, need to go to first non GaussianModel parent
        return super(ReversibleModel, self).logpdf(*args, **kwargs)


class CartesianToAzimuthElevationRange(_AngleNonLinearGaussianMeasurement, ReversibleModel):
    r"""This is a class implementation of a time-invariant measurement model, \
    where measurements are assumed to be received in the form of azimuth \
    (:math:`\phi`), elevation (:math:`\theta`), and range (:math:`r`), with \
    Gaussian noise in each dimension.
    For this model, the Azimuth is defined as the angle of the measurement from \
    the YZ plan to the YX plane and the Elevation is the angle from the XY plan \
    to the XZ plane. The z axis is the direction the radar is pointing (broadside) \
    and is only defined in the positive z. The x axis is generally the direction of travel \
    for an airborne radar and the y axis is orthogonal to both the x and z.
    Measurements are only correctly defined for +z (measurements must be in front \
    of the sensor.

    The model is described by the following equations:

    .. math::

      \vec{y}_t = h(\vec{x}_t, \vec{v}_t)

    where:

    * :math:`\vec{y}_t` is a measurement vector of the form:

    .. math::

      \vec{y}_t = \begin{bmatrix}
                \phi \\
                \theta \\
                r
            \end{bmatrix}

    * :math:`h` is a non-linear model function of the form:

    .. math::

      h(\vec{x}_t,\vec{v}_t) = \begin{bmatrix}
                asin(\mathcal{x}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                asin(\mathcal{y}/\sqrt{\mathcal{x}^2 + \mathcal{y}^2 +\mathcal{z}^2}) \\
                \sqrt{\mathcal{x}^2 + \mathcal{y}^2 + \mathcal{z}^2}
                \end{bmatrix} + \vec{v}_t

    * :math:`\vec{v}_t` is Gaussian distributed with covariance :math:`R`, i.e.:

    .. math::

      \vec{v}_t \sim \mathcal{N}(0,R)

    .. math::

      R = \begin{bmatrix}
            \sigma_{\phi}^2 & 0 & 0 \\
            0 & \sigma_{\theta}^2 & 0 \\
            0 & 0 & \sigma_{r}^2
            \end{bmatrix}

    The :py:attr:`mapping` property of the model is a 3 element vector, \
    whose first (i.e. :py:attr:`mapping[0]`), second (i.e. \
    :py:attr:`mapping[1]`) and third (i.e. :py:attr:`mapping[2]`) elements \
    contain the state index of the :math:`x`, :math:`y` and :math:`z`  \
    coordinates, respectively.

    Note
    ----
    The current implementation of this class assumes a 3D Cartesian plane.

    """  # noqa:E501

    translation_offset: StateVector = Property(
        default_factory=lambda: StateVector([[0.], [0.], [0.]]),
        doc="A 3x1 array specifying the Cartesian origin offset in terms of :math:`x,y,z` "
            "coordinates.")

    @property
    def ndim_meas(self) -> int:
        """ndim_meas getter method

        Returns
        -------
        :class:`int`
            The number of measurement dimensions
        """

        return 3

    def _function(self, state, noise=False, **kwargs):
        if isinstance(noise, bool) or noise is None:
            if noise:
                noise = self.rvs(num_samples=state.state_vector.shape[1], **kwargs)
            else:
                noise = 0

        # Account for origin offset
        xyz = state.state_vector[self.mapping, :] - self.translation_offset

        # Rotate coordinates
        xyz_rot = self.rotation_matrix @ xyz

        # Convert to measurement space
        phi, theta, rho = cart2az_el_rg(xyz_rot[0, :], xyz_rot[1, :], xyz_rot[2, :])

        return StateVectors([phi, theta, rho]) + noise

    def _jacobian(self, state, **kwargs):
        x, y, z = (self.rotation_matrix @ self._offset_position(state)).tolist()
        x2, y2, z2 = x*x, y*y, z*z
        r2 = x2 + y2 + z2
        r = sqrt(r2)
        # Derivatives of asin(x/r) and asin(y/r), singular along the x and y axes respectively
        r2_ryz = r2 * sqrt(y2 + z2)
        r2_rxz = r2 * sqrt(x2 + z2)
        jac = np.zeros((3, self.ndim_state))
        jac[:, self.mapping] = np.array([
            [(y2 + z2)/r2_ryz, -x*y/r2_ryz, -x*z/r2_ryz],
            [-x*y/r2_rxz, (x2 + z2)/r2_rxz, -y*z/r2_rxz],
            [x/r, y/r, z/r]]) @ self.rotation_matrix
        return jac

    def inverse_function(self, detection, **kwargs) -> Union[StateVector, StateVectors]:
        # Cast to float to drop the angle types, which don't survive the conversion below
        state_vector = detection.state_vector.astype(np.float64)
        phi, theta, rho = state_vector[0, :], state_vector[1, :], state_vector[2, :]

        # convert to cartesian
        xyz = np.array(az_el_rg2cart(phi, theta, rho))

        inv_rotation_matrix = inv(self.rotation_matrix)
        xyz = inv_rotation_matrix @ xyz

        res = np.zeros((self.ndim_state, state_vector.shape[1]))
        res[self.mapping, :] = xyz + self.translation_offset

        return StateVectors(res)

    @staticmethod
    def _typed_vector():
        return np.array([[Azimuth(0.)], [Elevation(0.)], [0.]])
