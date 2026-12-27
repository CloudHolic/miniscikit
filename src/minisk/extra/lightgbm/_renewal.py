"""New values for the leaves of a grown tree, such as percentiles of the residuals."""

import numpy as np

from minisk._boosting.leaf_values import renew_leaves
from minisk._trees.structure import Tree
from minisk.extra.lightgbm._second_order import LGBMSecondOrder


def percentile(values: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
	"""The ``alpha`` quantile of ``values``, interpolated linearly or by the ``weights``."""
	# LightGBM keeps the level in single precision.
	alpha = float(np.float32(alpha))
	if weights is None:
		return float(np.quantile(values, alpha))

	order = np.argsort(values, kind="stable")
	ordered, ordered_weights = values[order], weights[order]
	cumulative = np.cumsum(ordered_weights)
	target = alpha * cumulative[-1]
	n_values = len(values)
	position = int(np.searchsorted(cumulative, target, side="right"))
	if position >= n_values - 1:
		return float(ordered[-1])
	if position == 0:
		return float(ordered[0])

	low, high = ordered[position - 1], ordered[position]
	weight = ordered_weights[position]

	if weight < 1:
		return float(low)

	return float(low + (target - cumulative[position - 1]) / weight * (high - low))


def with_percentiles(
	tree: Tree,
	samples: np.ndarray,
	rows: np.ndarray,
	residuals: np.ndarray,
	alpha: float,
	weights: np.ndarray | None,
	directions: np.ndarray,
) -> Tree:
	"""``tree`` with the ``alpha`` quantile of the ``residuals`` in each leaf."""

	def value(members: np.ndarray) -> float:
		found = None if weights is None else weights[members]
		return percentile(residuals[members], alpha, found)

	return renew_leaves(tree, samples, rows, value, directions)


def with_raw_values(
	tree: Tree,
	samples: np.ndarray,
	rows: np.ndarray,
	gradients: np.ndarray,
	hessians: np.ndarray,
	second_order: LGBMSecondOrder,
	directions: np.ndarray,
) -> Tree:
	"""``tree`` with the values of its leaves from the gradients before they were rounded."""

	def value(members: np.ndarray) -> float:
		sums = np.array([hessians[members].sum(), gradients[members].sum()])
		return float(second_order.raw_value(sums))

	return renew_leaves(tree, samples, rows, value, directions)
