"""Functions that stay accurate where exponentials overflow or underflow."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_floats, as_matrix, as_vector


def sigmoid(x: ArrayLike) -> np.ndarray:
	"""The sigmoid ``1 / (1 + exp(-x))`` of each value."""
	return np.exp(-np.logaddexp(0, -as_floats(x)))


def logit(probability: np.ndarray) -> np.ndarray:
	"""The logarithm ``log(p / (1 - p))`` of each value."""
	return np.log(probability) - np.log1p(-probability)


def softmax(x: ArrayLike, axis: int | tuple[int, ...] | None = None) -> np.ndarray:
	"""The shares ``exp(x) / sum(exp(x))``, where the sum is over ``axis``."""
	values = as_floats(x)

	return np.exp(values - logsumexp(values, axis=axis, keepdims=True))


def logsumexp(
	x: ArrayLike, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
) -> np.ndarray:
	"""The logarithm ``log(sum(exp(x)))``, where the sum is over ``axis``."""
	values = as_floats(x)
	peak = values.max(axis=axis, keepdims=True)
	shift = np.where(np.isfinite(peak), peak, 0)

	with np.errstate(divide="ignore"):
		result = shift + np.log(np.exp(values - shift).sum(axis=axis, keepdims=True))

	return result if keepdims else result.squeeze(axis=axis)[()]


def log_gaussian(x: ArrayLike, mean: ArrayLike, cov: ArrayLike) -> np.ndarray:
	"""Log density of each sample under a multivariate Gaussian."""
	samples, covariance = as_matrix(x), as_matrix(cov)
	n_features = samples.shape[1]

	if covariance.shape != (n_features, n_features):
		raise ValueError(f"cov has shape {covariance.shape} for {n_features} features")

	factor = np.linalg.cholesky(covariance)
	whitened = np.linalg.solve(factor, (samples - as_vector(mean, n_features)).T)
	log_determinant = 2 * np.log(np.diag(factor)).sum()

	return -0.5 * (n_features * np.log(2 * np.pi) + log_determinant + (whitened**2).sum(axis=0))
