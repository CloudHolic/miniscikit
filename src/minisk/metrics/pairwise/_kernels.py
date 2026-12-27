"""Kernels between every pair of samples."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._kernels.formulas import gaussian, polynomial
from minisk.metrics.pairwise._distances import euclidean_distances
from minisk.metrics.pairwise._inputs import as_pair


def linear_kernel(
	x: ArrayLike, y: ArrayLike | None = None, dense_output: bool = True
) -> np.ndarray:
	"""The linear kernel ``x @ y``."""
	x, y = as_pair(x, y)
	return x @ y.T


def polynomial_kernel(
	x: ArrayLike,
	y: ArrayLike | None = None,
	degree: float = 3,
	gamma: float | None = None,
	coef0: float = 1,
) -> np.ndarray:
	"""The polynomial kernel ``(gamma * x @ y + coef0) ** degree``."""
	if degree < 1:
		raise ValueError(f"degree must be at least 1, got {degree}")

	x, y = as_pair(x, y)
	return polynomial(x @ y.T, gamma=_resolve_gamma(gamma, x.shape[1]), coef0=coef0, degree=degree)


def rbf_kernel(x: ArrayLike, y: ArrayLike | None = None, gamma: float | None = None) -> np.ndarray:
	"""The Gaussian kernel ``exp(-gamma * ||x - y||^2)``."""
	x, y = as_pair(x, y)
	return gaussian(
		euclidean_distances(x, y, squared=True), gamma=_resolve_gamma(gamma, x.shape[1])
	)


def _resolve_gamma(gamma: float | None, n_features: int) -> float:
	if gamma is None:
		return 1 / n_features
	if gamma < 0:
		raise ValueError(f"gamma must be non-negative, got {gamma}")

	return gamma
