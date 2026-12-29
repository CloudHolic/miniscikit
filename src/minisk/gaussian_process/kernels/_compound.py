"""Several kernels evaluated side by side."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.gaussian_process.kernels._kernel import DifferentiableKernel, Kernel, as_theta


class CompoundKernel(DifferentiableKernel):
	"""Kernels whose values lie next to each other along a last axis."""

	def __init__(self, kernels: list[Kernel]) -> None:
		self.kernels = kernels

	@property
	def theta(self) -> np.ndarray:
		"""Logarithms of the values that fitting may change, one kernel after another."""
		return np.concatenate([kernel.theta for kernel in self.kernels])

	@theta.setter
	def theta(self, theta: ArrayLike) -> None:
		sizes = [kernel.n_dims for kernel in self.kernels]
		values = as_theta(theta, sum(sizes))
		for kernel, part in zip(self.kernels, np.split(values, np.cumsum(sizes)[:-1]), strict=True):
			kernel.theta = part

	@property
	def bounds(self) -> np.ndarray:
		"""Logarithms of the bounds on ``theta``."""
		return np.concatenate([kernel.bounds for kernel in self.kernels])

	@property
	def requires_vector_input(self) -> bool:
		"""Whether the samples must be vectors of numbers."""
		return any(kernel.requires_vector_input for kernel in self.kernels)

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernels of each sample with itself."""
		return np.stack([kernel.diag(x) for kernel in self.kernels], axis=1)

	def is_stationary(self) -> bool:
		"""Whether every kernel depends only on the difference of the samples."""
		return all(kernel.is_stationary() for kernel in self.kernels)

	def __eq__(self, other: object) -> bool:
		return isinstance(other, CompoundKernel) and self.kernels == other.kernels

	__hash__ = None

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return np.stack([kernel(x, y) for kernel in self.kernels], axis=2)

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		values, gradients = zip(
			*(kernel(x, eval_gradient=True) for kernel in self.kernels), strict=True
		)

		return np.stack(values, axis=2), np.stack(gradients, axis=3)
