"""Stochastic average gradient descent."""

from collections.abc import Callable

import numpy as np

from minisk._optimize.minimum import Minimum

type RowDerivative = Callable[[int, np.ndarray], np.ndarray | float]


def averaged_gradient(
	x: np.ndarray,
	derivative: RowDerivative,
	start: np.ndarray,
	*,
	curvatures: np.ndarray | float,
	l1: float = 0.0,
	l2: float,
	fit_intercept: bool = False,
	unbiased: bool,
	tol: float,
	max_iter: int,
	rng: np.random.Generator,
) -> Minimum:
	"""Minimum of a penalized mean loss, given its derivative by the raw values of each row."""
	n_samples, n_features = x.shape
	penalized = np.ones(len(start), x.dtype)
	if fit_intercept:
		x = np.column_stack([x, np.ones(n_samples, x.dtype)])
		penalized[-1] = 0
	penalized = penalized.reshape(-1, *[1] * (start.ndim - 1))

	coefficients = start
	total = np.zeros_like(start)
	derivatives = np.zeros((n_samples, *start.shape[1:]), x.dtype)
	seen = np.zeros(n_samples, bool)
	n_seen = 0

	step = _step_size(x, curvatures, l2, unbiased=unbiased)
	shrinkage = 1 - step * l2 * penalized
	threshold = step * l1 * penalized

	for n_iter in range(1, max_iter + 1):
		before = coefficients
		for i in rng.integers(n_samples, size=n_samples).tolist():
			if not seen[i]:
				seen[i] = True
				n_seen += 1

			row = x[i]
			new = derivative(i, row @ coefficients)
			change = np.multiply.outer(row, new - derivatives[i])
			derivatives[i] = new

			if unbiased:
				coefficients = shrinkage * coefficients - step * (change + total / n_seen)
				total += change
			else:
				total += change
				coefficients = shrinkage * coefficients - step / n_seen * total
			if l1 > 0:
				coefficients = np.sign(coefficients) * np.maximum(
					np.abs(coefficients) - threshold, 0
				)

		slopes, previous = coefficients[:n_features], before[:n_features]
		if np.abs(slopes - previous).max() <= tol * np.abs(slopes).max():
			return Minimum(coefficients, n_iter, True)

	return Minimum(coefficients, max_iter, False)


def _step_size(
	x: np.ndarray, curvatures: np.ndarray | float, l2: float, *, unbiased: bool
) -> float:
	steepest = float((curvatures * (x**2).sum(axis=1)).max()) + l2
	if steepest == 0:
		return 1.0
	if not unbiased:
		return 1 / steepest

	return 1 / (2 * steepest + min(2 * len(x) * l2, steepest))
