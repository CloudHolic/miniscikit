"""Kernels between every pair of samples."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.metrics.pairwise._distances import euclidean_distances
from minisk.metrics.pairwise._inputs import as_pair


def linear_kernel(
	X: ArrayLike, Y: ArrayLike | None = None, dense_output: bool = True
) -> np.ndarray:
	"""The linear kernel ``x @ y``."""
	X, Y = as_pair(X, Y)
	return X @ Y.T


def polynomial_kernel(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	degree: float = 3,
	gamma: float | None = None,
	coef0: float = 1,
) -> np.ndarray:
	"""The polynomial kernel ``(gamma * x @ y + coef0) ** degree``."""
	if degree < 1:
		raise ValueError(f"degree must be at least 1, got {degree}")

	X, Y = as_pair(X, Y)

	# In-place operations keep float32 even if a parameter is a float64 scalar.
	kernel = X @ Y.T
	kernel *= _resolve_gamma(gamma, X.shape[1])
	kernel += coef0
	kernel **= degree

	return kernel


def rbf_kernel(X: ArrayLike, Y: ArrayLike | None = None, gamma: float | None = None) -> np.ndarray:
	"""The Gaussian kernel ``exp(-gamma * ||x - y||^2)``."""
	X, Y = as_pair(X, Y)
	kernel = euclidean_distances(X, Y, squared=True)
	kernel *= -_resolve_gamma(gamma, X.shape[1])

	return np.exp(kernel, out=kernel)


def _resolve_gamma(gamma: float | None, n_features: int) -> float:
	if gamma is None:
		return 1 / n_features
	if gamma < 0:
		raise ValueError(f"gamma must be non-negative, got {gamma}")

	return gamma
