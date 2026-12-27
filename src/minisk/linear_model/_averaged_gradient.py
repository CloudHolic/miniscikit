"""Stochastic average gradient descent."""

from collections.abc import Callable

import numpy as np

from minisk._optimize.minimum import Minimum

type RowDerivative = Callable[[int, np.ndarray], np.ndarray | float]


def averaged_gradient(
	X: np.ndarray,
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
	n_samples, n_features = X.shape
	penalized = np.ones(len(start), X.dtype)
	if fit_intercept:
		X = np.column_stack([X, np.ones(n_samples, X.dtype)])
		penalized[-1] = 0
	penalized = penalized.reshape(-1, *[1] * (start.ndim - 1))

	x = start
	total = np.zeros_like(start)
	derivatives = np.zeros((n_samples, *start.shape[1:]), X.dtype)
	seen = np.zeros(n_samples, bool)
	n_seen = 0

	step = _step_size(X, curvatures, l2, unbiased=unbiased)
	shrinkage = 1 - step * l2 * penalized
	threshold = step * l1 * penalized

	for n_iter in range(1, max_iter + 1):
		before = x
		for i in rng.integers(n_samples, size=n_samples).tolist():
			if not seen[i]:
				seen[i] = True
				n_seen += 1

			row = X[i]
			new = derivative(i, row @ x)
			change = np.multiply.outer(row, new - derivatives[i])
			derivatives[i] = new

			if unbiased:
				x = shrinkage * x - step * (change + total / n_seen)
				total += change
			else:
				total += change
				x = shrinkage * x - step / n_seen * total
			if l1 > 0:
				x = np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

		slopes, previous = x[:n_features], before[:n_features]
		if np.abs(slopes - previous).max() <= tol * np.abs(slopes).max():
			return Minimum(x, n_iter, True)

	return Minimum(x, max_iter, False)


def _step_size(
	X: np.ndarray, curvatures: np.ndarray | float, l2: float, *, unbiased: bool
) -> float:
	steepest = float((curvatures * (X**2).sum(axis=1)).max()) + l2
	if steepest == 0:
		return 1.0
	if not unbiased:
		return 1 / steepest

	return 1 / (2 * steepest + min(2 * len(X) * l2, steepest))
