"""Dual problems of the support vector machines."""

import numpy as np

from minisk.svm._sequential_optimization import Problem


def classification(positive: np.ndarray, bounds: np.ndarray) -> Problem:
	"""Separate the positive samples from the others, with a bound on each sample's effect."""
	return Problem(
		linear=np.where(positive, -1.0, 1.0),
		lower=np.where(positive, 0, -bounds),
		upper=np.where(positive, bounds, 0),
		start=np.zeros(len(bounds)),
		samples=np.arange(len(bounds)),
		groups=np.zeros(len(bounds), dtype=np.intp),
	)


def nu_classification(positive: np.ndarray, bounds: np.ndarray, nu: float) -> Problem:
	"""Separate the positive samples from the others, using the share ``nu`` of all bounds."""
	total = nu * bounds.sum() / 2
	smaller = min(bounds[positive].sum(), bounds[~positive].sum())
	if total > smaller * (1 + 8 * np.finfo(np.float64).eps):
		raise ValueError(
			f"nu={nu} is infeasible, it needs more weight than the smaller of two classes has"
		)

	start = np.empty(len(bounds))
	start[positive] = _filled(bounds[positive], total)
	start[~positive] = -_filled(bounds[~positive], total)

	return Problem(
		linear=np.zeros(len(bounds)),
		lower=np.where(positive, 0, -bounds),
		upper=np.where(positive, bounds, 0),
		start=start,
		samples=np.arange(len(bounds)),
		groups=np.where(positive, 0, 1),
	)


def regression(targets: np.ndarray, bounds: np.ndarray, epsilon: float) -> Problem:
	"""Follow the targets up to ``epsilon``, by raising or lowering the curve at each sample."""
	zeros = np.zeros(len(bounds))

	return Problem(
		linear=np.concatenate([epsilon - targets, -epsilon - targets]),
		lower=np.concatenate([zeros, -bounds]),
		upper=np.concatenate([bounds, zeros]),
		start=np.zeros(2 * len(bounds)),
		samples=np.tile(np.arange(len(bounds)), 2),
		groups=np.zeros(2 * len(bounds), dtype=np.intp),
	)


def nu_regression(targets: np.ndarray, bounds: np.ndarray, nu: float) -> Problem:
	"""Follow the targets up to the width at which ``nu`` of all bounds are used."""
	zeros = np.zeros(len(bounds))
	start = _filled(bounds, nu * bounds.sum() / 2)

	return Problem(
		linear=np.tile(-targets, 2),
		lower=np.concatenate([zeros, -bounds]),
		upper=np.concatenate([bounds, zeros]),
		start=np.concatenate([start, -start]),
		samples=np.tile(np.arange(len(bounds)), 2),
		groups=np.repeat([0, 1], len(bounds)),
	)


def one_class(bounds: np.ndarray, nu: float) -> Problem:
	"""Separate the samples from the origin, using the share ``nu`` of all bounds."""
	return Problem(
		linear=np.zeros(len(bounds)),
		lower=np.zeros(len(bounds)),
		upper=bounds,
		start=_filled(bounds, nu * bounds.sum()),
		samples=np.arange(len(bounds)),
		groups=np.zeros(len(bounds), dtype=np.intp),
	)


def _filled(bounds: np.ndarray, total: float) -> np.ndarray:
	before = np.cumsum(bounds) - bounds

	return np.clip(total - before, 0, bounds)
