"""Kernels and distances between every pair of samples."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_vector


def linear_kernel(
	X: ArrayLike, Y: ArrayLike | None = None, dense_output: bool = True
) -> np.ndarray:
	"""Compute the linear kernel ``x @ y``.

	``dense_output`` only matters for sparse inputs, so it has no effect here.
	"""
	X, Y = _as_pair(X, Y)
	return X @ Y.T


def polynomial_kernel(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	degree: float = 3,
	gamma: float | None = None,
	coef0: float = 1,
) -> np.ndarray:
	"""Compute the polynomial kernel ``(gamma * x @ y + coef0) ** degree``.

	``gamma`` defaults to ``1 / n_features``.
	"""
	if degree < 1:
		raise ValueError(f"degree must be at least 1, got {degree}")

	X, Y = _as_pair(X, Y)

	# In-place operations keep float32 even if a parameter is a float64 scalar.
	kernel = X @ Y.T
	kernel *= _resolve_gamma(gamma, X.shape[1])
	kernel += coef0
	kernel **= degree

	return kernel


def rbf_kernel(X: ArrayLike, Y: ArrayLike | None = None, gamma: float | None = None) -> np.ndarray:
	"""Compute the Gaussian kernel ``exp(-gamma * ||x - y||^2)``.

	``gamma`` defaults to ``1 / n_features``.
	"""
	X, Y = _as_pair(X, Y)
	kernel = euclidean_distances(X, Y, squared=True)
	kernel *= -_resolve_gamma(gamma, X.shape[1])

	return np.exp(kernel, out=kernel)


def euclidean_distances(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	*,
	Y_norm_squared: ArrayLike | None = None,
	squared: bool = False,
	X_norm_squared: ArrayLike | None = None,
) -> np.ndarray:
	"""Compute the Euclidean distances, using ``||x||^2 - 2 * x @ y + ||y||^2``.

	Precomputed squared norms are ignored if they are float32. If ``Y`` is missing or is ``X``,
	``Y_norm_squared`` is ignored as well.
	"""
	X, Y = _as_pair(X, Y)
	same = Y is X
	dtype = X.dtype

	# The subtraction cancels most digits of close points, which float32 cannot afford.
	X = X.astype(np.float64, copy=False)
	Y = Y.astype(np.float64, copy=False)

	x_norms = _squared_norms(X, X_norm_squared)
	y_norms = x_norms if same else _squared_norms(Y, Y_norm_squared)

	distances = x_norms[:, np.newaxis] - 2 * (X @ Y.T) + y_norms
	np.maximum(distances, 0, out=distances)

	if same:
		np.fill_diagonal(distances, 0)
	if not squared:
		np.sqrt(distances, out=distances)

	return distances.astype(dtype, copy=False)


def _as_pair(first: ArrayLike, second: ArrayLike | None) -> tuple[np.ndarray, np.ndarray]:
	"""Convert both inputs to one dtype, returning the first twice if the second adds nothing."""
	a = as_matrix(first)
	if second is None or second is first:
		return a, a

	b = as_matrix(second)
	if a.shape[1] != b.shape[1]:
		raise ValueError(f"X has {a.shape[1]} features, but Y has {b.shape[1]}")

	dtype = np.result_type(a, b)
	return a.astype(dtype, copy=False), b.astype(dtype, copy=False)


def _resolve_gamma(gamma: float | None, n_features: int) -> float:
	if gamma is None:
		return 1 / n_features
	if gamma < 0:
		raise ValueError(f"gamma must be non-negative, got {gamma}")

	return gamma


def _squared_norms(points: np.ndarray, precomputed: ArrayLike | None) -> np.ndarray:
	if precomputed is not None:
		given = np.asarray(precomputed)
		n_points = len(points)

		if given.shape not in {(n_points,), (n_points, 1), (1, n_points)}:
			raise ValueError(f"Expected {n_points} squared norms, got {given.shape}")

		norms = as_vector(given.ravel(), n_points)
		if given.dtype != np.float32:
			return norms

	return np.einsum("ij,ij->i", points, points)
