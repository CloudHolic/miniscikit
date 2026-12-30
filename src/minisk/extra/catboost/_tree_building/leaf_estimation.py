"""Values of the leaves of a grown tree, or of the rows in them, found step by step."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from minisk._core.columns import group_sums
from minisk._ranking.pairs import WeightedPairs
from minisk.extra.catboost._objectives.objective import Objective
from minisk.extra.catboost._target_rows import TargetRows, pairs_of
from minisk.extra.catboost._tree_building.monotone import Isotonic
from minisk.extra.catboost._tree_building.pair_matrices import between_leaves, joint_values

TINY = 1e-20


@dataclass(frozen=True)
class LeafRule:
	"""How the values of the leaves are found."""

	method: str
	steps: int
	backtracks: bool
	isotonic: Isotonic
	# Whether steps are made monotone alone, and not along with the values before them.
	fits_steps: bool
	# Deviation of the noise added to a step from a unit of weight.
	noise: float
	# Regularization multiplied by the average weight of all the rows, which sizes the noise.
	noise_l2: float
	# Whether the average of the values over the rows is taken off after all the steps.
	centers: bool
	# Regularization of values that are found together from the pairs, None if each is by itself.
	joint_l2: float | None


@dataclass(frozen=True)
class LeafSamples:
	"""Samples whose leaves are to be given values, with their current raw scores."""

	targets: TargetRows
	raw: np.ndarray
	leaves: np.ndarray
	n_leaves: int
	# Already multiplied by the average weight of the samples, for all of them or for each.
	l2: float | np.ndarray

	def sums(self, statistics: np.ndarray) -> np.ndarray:
		"""Sums of the ``statistics`` in each leaf."""
		return leaf_sums(statistics, self.leaves, self.n_leaves)


class _Slopes(NamedTuple):
	"""Gradients with what their sums are divided by, where the first axis is of rows or leaves."""

	gradients: np.ndarray
	curvatures: np.ndarray


def leaf_sums(statistics: np.ndarray, leaves: np.ndarray, n_leaves: int) -> np.ndarray:
	"""Sums over the samples in each leaf, where the first axis is of the samples."""
	columns = statistics.reshape(len(statistics), -1)

	return group_sums(leaves, columns, n_leaves).reshape(n_leaves, *statistics.shape[1:])


def estimate(
	objective: Objective, samples: LeafSamples, rule: LeafRule, rng: np.random.Generator
) -> np.ndarray:
	"""Value of each leaf and output, before the learning rate."""
	targets, leaves = samples.targets, samples.leaves

	def step(values: np.ndarray) -> np.ndarray:
		raw = samples.raw + values[leaves]
		if rule.method == "Exact":
			return objective.exact_leaves(targets, raw, leaves, samples.n_leaves)

		drawn = objective.drawn(targets, samples.raw, rng)
		slopes = _leaf_slopes(_row_slopes(objective, drawn, raw, rule), samples, rule, rng)
		if rule.joint_l2 is not None:
			pairs = pairs_of(drawn)
			return _joint_step(pairs, slopes.gradients, samples, rule.joint_l2)

		change, scales = _solved(slopes, samples.l2, rule)
		if rule.isotonic.is_trivial or rule.fits_steps:
			return rule.isotonic.fit(change, scales)

		return rule.isotonic.fit(values + change, scales) - values

	def total(values: np.ndarray) -> float:
		return objective.total(targets, samples.raw + values[leaves])

	values = _descended(np.zeros((samples.n_leaves, samples.raw.shape[1])), step, total, rule)

	return _centered(values, samples, rule) if rule.centers else values


def row_values(
	objective: Objective,
	body: LeafSamples,
	tail: LeafSamples,
	rule: LeafRule,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Value of each row, where one of the ``tail`` sees the ``body`` and the tail up to it."""
	n_body = len(body.targets)

	def step(values: np.ndarray) -> np.ndarray:
		drawn = objective.drawn(tail.targets, tail.raw, rng)
		slopes = _row_slopes(objective, drawn, tail.raw + values[n_body:], rule)
		raw = body.raw + values[:n_body]
		if rule.method == "Exact":
			found = objective.exact_leaves(body.targets, raw, body.leaves, body.n_leaves)
			# What the body was solved for has no sums that the tail could go on with.
			before = _Slopes(*(np.zeros((body.n_leaves, *part.shape[1:])) for part in slopes))
		else:
			own = _row_slopes(objective, objective.drawn(body.targets, body.raw, rng), raw, rule)
			before = _leaf_slopes(own, body, rule, rng)
			found = _solved(before, body.l2, rule)[0]

		running = _Slopes(
			*(
				start[tail.leaves] + _running_sums(part, tail.leaves)
				for start, part in zip(before, slopes, strict=True)
			)
		)

		return np.concatenate([found[body.leaves], _solved(running, tail.l2, rule)[0]])

	def total(values: np.ndarray) -> float:
		return objective.total(body.targets, body.raw + values[:n_body])

	return _descended(
		np.zeros((n_body + len(tail.targets), objective.n_outputs)), step, total, rule
	)


def _joint_step(
	pairs: WeightedPairs, gradients: np.ndarray, samples: LeafSamples, l2: float
) -> np.ndarray:
	"""Step of all the leaves at once, where empty ones stay."""
	weights = between_leaves(pairs, samples.leaves, samples.n_leaves)
	step = joint_values(weights, gradients[:, 0], l2)
	step[np.bincount(samples.leaves, minlength=samples.n_leaves) == 0] = 0

	return step[:, np.newaxis]


def _descended(
	values: np.ndarray,
	step: Callable[[np.ndarray], np.ndarray],
	total: Callable[[np.ndarray], float],
	rule: LeafRule,
) -> np.ndarray:
	"""The ``values`` after all the steps, each found from the values before it."""
	if rule.steps == 1 or not rule.backtracks:
		for _ in range(rule.steps):
			values = values + step(values)
		return values

	# Each try counts as a step, and one that does not lower the loss is halved.
	change, share = step(values), 1.0
	lowest = total(values)
	for index in range(rule.steps):
		tried = values + share * change
		loss = total(tried)
		if loss < lowest:
			values, lowest, share = tried, loss, 1.0
			if index < rule.steps - 1:
				change = step(values)
		else:
			share /= 2

	return values


def _centered(values: np.ndarray, samples: LeafSamples, rule: LeafRule) -> np.ndarray:
	"""The ``values`` less their weighted average, apart from those of empty leaves."""
	average = samples.targets.weights @ values[samples.leaves] / samples.targets.weights.sum()
	# An empty leaf must move along with the others to stay in its place among them.
	moved = np.bincount(samples.leaves, minlength=samples.n_leaves) > 0
	moved |= not rule.isotonic.is_trivial

	return np.where(moved[:, np.newaxis], values - average, values)


def _row_slopes(
	objective: Objective, targets: TargetRows, raw: np.ndarray, rule: LeafRule
) -> _Slopes:
	"""Slopes of each row, whose divisors stand for the curvatures in the gradient method."""
	if rule.method == "Newton":
		return _Slopes(*objective.derivatives(targets, raw))

	gradients = objective.gradients(targets, raw)

	return _Slopes(
		gradients, np.broadcast_to(objective.divisors(targets)[:, np.newaxis], gradients.shape)
	)


def _leaf_slopes(
	slopes: _Slopes, samples: LeafSamples, rule: LeafRule, rng: np.random.Generator
) -> _Slopes:
	"""Sums of the ``slopes`` in each leaf, with the noise of langevin boosting."""
	gradients, curvatures = (samples.sums(values) for values in slopes)
	if rule.noise and rule.method == "Gradient":
		deviations = rule.noise * np.sqrt(curvatures + rule.noise_l2)
		noise = rng.normal(size=gradients.shape) * deviations
		gradients += np.where(curvatures > 0, noise, 0.0)

	return _Slopes(gradients, curvatures)


def _solved(
	slopes: _Slopes, l2: float | np.ndarray, rule: LeafRule
) -> tuple[np.ndarray, np.ndarray]:
	"""Steps that the summed ``slopes`` lead to, with what the gradients were divided by."""
	gradients, curvatures = slopes
	# Second derivatives for several outputs are regularized in single precision.
	if rule.method == "Newton" and gradients.shape[1] > 1:
		l2 = np.float64(np.float32(l2))
	if curvatures.ndim == 3:
		return _newton(gradients, curvatures, float(l2))

	scales = curvatures + l2
	scales = np.where(scales == 0, TINY, scales)

	return gradients / scales, scales


def _newton(
	gradients: np.ndarray, curvatures: np.ndarray, l2: float
) -> tuple[np.ndarray, np.ndarray]:
	"""Newton steps with every second derivative, of the least size if there are several."""
	matrices = curvatures + l2 * np.eye(curvatures.shape[1])
	columns = gradients[:, :, np.newaxis]
	step = np.linalg.solve(matrices, columns) if l2 else np.linalg.pinv(matrices) @ columns

	return step[:, :, 0], np.diagonal(matrices, axis1=1, axis2=2)


def _running_sums(statistics: np.ndarray, leaves: np.ndarray) -> np.ndarray:
	"""Sum for each row over the rows of its leaf up to itself."""
	order = np.argsort(leaves, kind="stable")
	grouped = statistics[order]
	sums = np.cumsum(grouped, axis=0)
	starts = np.searchsorted(leaves[order], leaves[order])
	running = np.empty(sums.shape)
	running[order] = sums - sums[starts] + grouped[starts]

	return running
