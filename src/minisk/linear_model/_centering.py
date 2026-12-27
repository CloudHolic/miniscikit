"""Removal of the means and of the sample weights from a least squares problem."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Centered:
	"""Samples and target columns whose unweighted fit without an intercept gives the slopes."""

	x: np.ndarray
	y: np.ndarray
	x_mean: np.ndarray
	y_mean: np.ndarray

	def intercepts(self, coefficients: np.ndarray) -> np.ndarray:
		"""Intercept of each target from its row of coefficients."""
		return self.y_mean - coefficients @ self.x_mean


def centered(
	x: np.ndarray, y: np.ndarray, weights: np.ndarray | None, *, fit_intercept: bool
) -> Centered:
	"""Samples and targets around their weighted means, which overwrite both arrays."""
	x_mean, y_mean = np.zeros(x.shape[1], x.dtype), np.zeros(y.shape[1], x.dtype)
	if fit_intercept:
		x_mean = np.average(x, axis=0, weights=weights).astype(x.dtype)
		y_mean = np.average(y, axis=0, weights=weights).astype(x.dtype)
		x -= x_mean
		y -= y_mean

	if weights is not None:
		roots = np.sqrt(weights)[:, np.newaxis].astype(x.dtype)
		x *= roots
		y *= roots

	return Centered(x, y, x_mean, y_mean)
