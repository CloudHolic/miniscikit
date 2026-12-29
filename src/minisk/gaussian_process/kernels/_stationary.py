"""Kernels of the distance between samples."""

import math
from abc import abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_floats, as_pair, as_real
from minisk._distances.minkowski import SquaredEuclidean
from minisk.gaussian_process.kernels._hyperparameter import DEFAULT_BOUNDS, Bounds, Hyperparameter
from minisk.gaussian_process.kernels._kernel import (
	DifferentiableKernel,
	NormalizedKernelMixin,
	StationaryKernelMixin,
	stack_free,
)
from minisk.gaussian_process.kernels._matern_curve import matern_curve


class DistanceKernel(StationaryKernelMixin, NormalizedKernelMixin, DifferentiableKernel):
	"""A kernel of the distance between samples."""

	def __init__(
		self,
		length_scale: float | ArrayLike = 1.0,
		length_scale_bounds: Bounds = DEFAULT_BOUNDS,
	) -> None:
		self.length_scale = length_scale
		self.length_scale_bounds = length_scale_bounds

	@property
	def hyperparameter_length_scale(self) -> Hyperparameter:
		"""Bounds of the length scale."""
		return Hyperparameter(
			"length_scale", "numeric", self.length_scale_bounds, np.size(self.length_scale)
		)


class ScaledKernel(DistanceKernel):
	"""A kernel that may have a length scale for each feature."""

	@property
	def anisotropic(self) -> bool:
		"""Whether each feature has its own length scale."""
		return np.size(self.length_scale) > 1

	@abstractmethod
	def _curve(self, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Kernels at the squared distances, and their falls per unit of the log distance."""

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		a, b = as_pair(x, y)
		scales = self._scales(a.shape[1])

		return self._curve(_squares(a / scales, b / scales))[0]

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		samples = as_pair(x, None)[0]
		scaled = samples / self._scales(samples.shape[1])
		squares = _squares(scaled, scaled)
		values, falls = self._curve(squares)
		if self.hyperparameter_length_scale.fixed or not self.anisotropic:
			return values, stack_free([(self.hyperparameter_length_scale, falls)], len(values))

		# Each feature takes the share of the fall that it has in the squared distance.
		shares = (scaled[:, np.newaxis] - scaled) ** 2
		falls = np.divide(falls, squares, out=np.zeros_like(falls), where=squares > 0)

		return values, shares * falls[..., np.newaxis]

	def _scales(self, n_features: int) -> np.ndarray:
		scales = np.atleast_1d(as_floats(self.length_scale)).astype(np.float64)
		if scales.shape not in {(1,), (n_features,)}:
			raise ValueError(
				f"length_scale must be a number or have {n_features} values, "
				f"got shape {scales.shape}"
			)
		if not (np.isfinite(scales) & (scales > 0)).all():
			raise ValueError(f"length_scale must be finite and positive, got {self.length_scale}")

		return scales

	def _scale_text(self) -> str:
		scales = [f"{scale:.3g}" for scale in np.ravel(self.length_scale)]

		return f"length_scale={f'[{", ".join(scales)}]' if self.anisotropic else scales[0]}"


class RBF(ScaledKernel):
	"""Covariance of very smooth functions."""

	def __repr__(self) -> str:
		return f"{type(self).__name__}({self._scale_text()})"

	def _curve(self, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		values = np.exp(-0.5 * squares)

		return values, values * squares


class Matern(ScaledKernel):
	"""Covariance of functions whose smoothness is ``nu``."""

	def __init__(
		self,
		length_scale: float | ArrayLike = 1.0,
		length_scale_bounds: Bounds = DEFAULT_BOUNDS,
		nu: float = 1.5,
	) -> None:
		super().__init__(length_scale, length_scale_bounds)
		self.nu = nu

	def __repr__(self) -> str:
		return f"{type(self).__name__}({self._scale_text()}, nu={self.nu:.3g})"

	def _curve(self, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		nu = as_real("nu", self.nu, low=0, open_low=True, allow_infinity=True)
		if nu == math.inf:
			values = np.exp(-0.5 * squares)
			return values, values * squares

		x = np.sqrt(2 * nu * squares)
		if nu == 0.5:
			values = np.exp(-x)
			return values, values * x
		if nu == 1.5:
			decays = np.exp(-x)
			return (1 + x) * decays, x**2 * decays
		if nu == 2.5:
			decays = np.exp(-x)
			return (1 + x + x**2 / 3) * decays, x**2 * (1 + x) / 3 * decays

		return matern_curve(nu, x)


class RationalQuadratic(DistanceKernel):
	"""Mixture of Gaussian covariances whose length scales vary around one."""

	def __init__(
		self,
		length_scale: float = 1.0,
		alpha: float = 1.0,
		length_scale_bounds: Bounds = DEFAULT_BOUNDS,
		alpha_bounds: Bounds = DEFAULT_BOUNDS,
	) -> None:
		super().__init__(length_scale, length_scale_bounds)
		self.alpha = alpha
		self.alpha_bounds = alpha_bounds

	@property
	def hyperparameter_alpha(self) -> Hyperparameter:
		"""Bounds of the parameter that narrows the mixture as it grows."""
		return Hyperparameter("alpha", "numeric", self.alpha_bounds)

	def __repr__(self) -> str:
		return (
			f"{type(self).__name__}(alpha={self.alpha:.3g}, length_scale={self.length_scale:.3g})"
		)

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return self._bases(*as_pair(x, y)) ** -self.alpha

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		bases = self._bases(*as_pair(x, None))
		values = bases**-self.alpha
		slopes = self.alpha * values * (1 - 1 / bases)
		derivatives = [
			(self.hyperparameter_alpha, slopes - self.alpha * values * np.log(bases)),
			(self.hyperparameter_length_scale, 2 * slopes),
		]

		return values, stack_free(derivatives, len(values))

	def _bases(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		scale = as_real("length_scale", self.length_scale, low=0, open_low=True)
		alpha = as_real("alpha", self.alpha, low=0, open_low=True)

		return 1 + _squares(a, b) / (2 * alpha * scale**2)


class ExpSineSquared(DistanceKernel):
	"""Covariance of functions that repeat themselves."""

	def __init__(
		self,
		length_scale: float = 1.0,
		periodicity: float = 1.0,
		length_scale_bounds: Bounds = DEFAULT_BOUNDS,
		periodicity_bounds: Bounds = DEFAULT_BOUNDS,
	) -> None:
		super().__init__(length_scale, length_scale_bounds)
		self.periodicity = periodicity
		self.periodicity_bounds = periodicity_bounds

	@property
	def hyperparameter_periodicity(self) -> Hyperparameter:
		"""Bounds of the distance after which the functions repeat."""
		return Hyperparameter("periodicity", "numeric", self.periodicity_bounds)

	def __repr__(self) -> str:
		return (
			f"{type(self).__name__}(length_scale={self.length_scale:.3g}, "
			f"periodicity={self.periodicity:.3g})"
		)

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		waves = np.sin(self._angles(*as_pair(x, y))) / self._scale()

		return np.exp(-2 * waves**2)

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		angles, scale = self._angles(*as_pair(x, None)), self._scale()
		waves = np.sin(angles) / scale
		values = np.exp(-2 * waves**2)
		derivatives = [
			(self.hyperparameter_length_scale, 4 * waves**2 * values),
			(self.hyperparameter_periodicity, 4 * angles * np.cos(angles) / scale * waves * values),
		]

		return values, stack_free(derivatives, len(values))

	def _angles(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		periodicity = as_real("periodicity", self.periodicity, low=0, open_low=True)

		return np.pi / periodicity * np.sqrt(_squares(a, b))

	def _scale(self) -> float:
		return as_real("length_scale", self.length_scale, low=0, open_low=True)


def _squares(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	"""Squared distances from the differences, which are 0 between equal samples."""
	return SquaredEuclidean().table(
		a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
	)
