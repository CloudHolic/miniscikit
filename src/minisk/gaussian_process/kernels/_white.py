"""Kernel of independent noise."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_real
from minisk.gaussian_process.kernels._hyperparameter import DEFAULT_BOUNDS, Bounds, Hyperparameter
from minisk.gaussian_process.kernels._kernel import (
	DifferentiableKernel,
	GenericKernelMixin,
	StationaryKernelMixin,
	stack_free,
)


class WhiteKernel(StationaryKernelMixin, GenericKernelMixin, DifferentiableKernel):
	"""Noise that each sample has on its own."""

	def __init__(
		self, noise_level: float = 1.0, noise_level_bounds: Bounds = DEFAULT_BOUNDS
	) -> None:
		self.noise_level = noise_level
		self.noise_level_bounds = noise_level_bounds

	@property
	def hyperparameter_noise_level(self) -> Hyperparameter:
		"""Bounds of the variance of the noise."""
		return Hyperparameter("noise_level", "numeric", self.noise_level_bounds)

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return np.full(len(np.asarray(x)), self._level())

	def __repr__(self) -> str:
		return f"{type(self).__name__}(noise_level={self.noise_level:.3g})"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		n_rows = len(np.asarray(x))
		if y is None:
			return self._level() * np.eye(n_rows)

		return np.zeros((n_rows, len(np.asarray(y))))

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		values = self._values(x, None)

		return values, stack_free([(self.hyperparameter_noise_level, values)], len(values))

	def _level(self) -> float:
		return as_real("noise_level", self.noise_level, low=0)
