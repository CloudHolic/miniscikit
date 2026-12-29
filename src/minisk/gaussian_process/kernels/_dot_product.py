"""Kernel of linear functions."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_pair, as_real
from minisk.gaussian_process.kernels._hyperparameter import DEFAULT_BOUNDS, Bounds, Hyperparameter
from minisk.gaussian_process.kernels._kernel import DifferentiableKernel, stack_free


class DotProduct(DifferentiableKernel):
	"""Product of the samples plus the variance of a common offset."""

	def __init__(self, sigma_0: float = 1.0, sigma_0_bounds: Bounds = DEFAULT_BOUNDS) -> None:
		self.sigma_0 = sigma_0
		self.sigma_0_bounds = sigma_0_bounds

	@property
	def hyperparameter_sigma_0(self) -> Hyperparameter:
		"""Bounds of the standard deviation of the offset."""
		return Hyperparameter("sigma_0", "numeric", self.sigma_0_bounds)

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		samples = as_matrix(x).astype(np.float64, copy=False)

		return np.vecdot(samples, samples) + self._offset_variance()

	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""
		return False

	def __repr__(self) -> str:
		return f"{type(self).__name__}(sigma_0={self.sigma_0:.3g})"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		a, b = as_pair(x, y)
		# The products of float32 values are too coarse for a Cholesky decomposition.
		return a.astype(np.float64) @ b.astype(np.float64).T + self._offset_variance()

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		values = self._values(x, None)
		slopes = np.full_like(values, 2 * self._offset_variance())

		return values, stack_free([(self.hyperparameter_sigma_0, slopes)], len(values))

	def _offset_variance(self) -> float:
		return as_real("sigma_0", self.sigma_0, low=0) ** 2
