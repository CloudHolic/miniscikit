"""Kernels of the pairwise metrics."""

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_real
from minisk.gaussian_process.kernels._hyperparameter import DEFAULT_BOUNDS, Bounds, Hyperparameter
from minisk.gaussian_process.kernels._kernel import DifferentiableKernel, stack_free
from minisk.metrics.pairwise import pairwise_kernels

_STEP = 1e-5


class PairwiseKernel(DifferentiableKernel):
	"""A kernel of the pairwise metrics, whose ``gamma`` fitting may change."""

	def __init__(
		self,
		gamma: float = 1.0,
		gamma_bounds: Bounds = DEFAULT_BOUNDS,
		metric: str | Callable[..., Any] = "linear",
		pairwise_kernels_kwargs: Mapping[str, Any] | None = None,
	) -> None:
		self.gamma = gamma
		self.gamma_bounds = gamma_bounds
		self.metric = metric
		self.pairwise_kernels_kwargs = pairwise_kernels_kwargs

	@property
	def hyperparameter_gamma(self) -> Hyperparameter:
		"""Bounds of the parameter ``gamma`` of the metric."""
		return Hyperparameter("gamma", "numeric", self.gamma_bounds)

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return np.array([self._values(sample[np.newaxis], None)[0, 0] for sample in _doubles(x)])

	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""
		return self.metric == "rbf"

	def __repr__(self) -> str:
		return f"{type(self).__name__}(gamma={self.gamma}, metric={self.metric})"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return self._kernels(_doubles(x), None if y is None else _doubles(y), 1.0)

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		samples = _doubles(x)
		values = self._kernels(samples, None, 1.0)
		if self.hyperparameter_gamma.fixed:
			return values, stack_free([], len(values))

		# The metric may be a function, whose derivative is unknown.
		above = self._kernels(samples, None, math.exp(_STEP))
		below = self._kernels(samples, None, math.exp(-_STEP))
		slopes = (above - below) / (2 * _STEP)

		return values, stack_free([(self.hyperparameter_gamma, slopes)], len(values))

	def _kernels(self, x: np.ndarray, y: np.ndarray | None, factor: float) -> np.ndarray:
		gamma = as_real("gamma", self.gamma, low=0, open_low=True)

		return pairwise_kernels(
			x,
			y,
			metric=self.metric,
			filter_params=True,
			gamma=gamma * factor,
			**(self.pairwise_kernels_kwargs or {}),
		)


def _doubles(x: ArrayLike) -> np.ndarray:
	return as_matrix(x).astype(np.float64, copy=False)
