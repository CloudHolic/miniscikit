"""Measure of samples by the absolute deviation of their targets from the weighted median."""

import numpy as np

from minisk._trees.growth import NodeSummary
from minisk._trees.measures import children_by_centers, scores_by_centers
from minisk._trees.monotonic import Bounds


class AbsoluteMeasure:
	"""Measure whose side of a set of samples is its weight, deviation and first median."""

	width = 3

	def __init__(self, targets: np.ndarray, weights: np.ndarray) -> None:
		self.targets = targets
		self.weights = weights

	def root(self) -> Bounds:
		"""Condition of the root."""
		return Bounds()

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node holding ``rows``."""
		weights = self.weights[rows][:, np.newaxis]
		found = [_member_medians(column, weights) for column in self.targets[rows].T]
		deviation = np.mean([deviation for deviation, _ in found])
		medians = np.concatenate([median for _, median in found])
		value = np.clip(medians, bounds.lower, bounds.upper)[:, np.newaxis]
		total = float(weights.sum())

		return NodeSummary(value, float(deviation) / total, -float(deviation), total, len(rows))

	def sides(self, rows: np.ndarray, members: np.ndarray) -> np.ndarray:
		"""Side of the ``rows`` in each column of the boolean ``members``, one row per column."""
		weights = self.weights[rows][:, np.newaxis] * members
		found = [_member_medians(column, weights) for column in self.targets[rows].T]
		deviations = np.mean([deviation for deviation, _ in found], axis=0)

		return np.column_stack([weights.sum(axis=0), deviations, found[0][1]])

	def boundaries(
		self, rows: np.ndarray, order: np.ndarray, missing: np.ndarray
	) -> list[tuple[np.ndarray, np.ndarray]]:
		"""Sides of each boundary, with NaN sent right, sent left, and right alone."""
		n_rows, n_columns = order.shape
		n_missing = missing.sum(axis=0)
		n_present = n_rows - n_missing
		ahead, behind = self._prefixes(rows, order), self._prefixes(rows, order[::-1])
		columns = np.arange(n_columns)
		alone = (
			ahead[n_present - 1, columns][np.newaxis],
			behind[n_missing - 1, columns][np.newaxis],
		)

		if not missing.any():
			# Without missing values the boundaries that send them left are never allowed.
			return [(ahead[:-1], behind[::-1][1:])] * 2 + [alone]

		# Missing values first, then the others in order; and the others reversed, then missing.
		positions = np.arange(n_rows)[:, np.newaxis]
		missing_first = np.take_along_axis(order, (positions + n_present) % n_rows, axis=0)
		reversed_present = np.where(positions < n_present, n_present - 1 - positions, positions)
		present_last = np.take_along_axis(order, reversed_present, axis=0)

		lead = self._prefixes(rows, missing_first)
		trail = self._prefixes(rows, present_last)
		boundaries = positions[:-1]
		with_missing = np.minimum(n_missing + boundaries, n_rows - 1)
		without = np.maximum(n_present - 2 - boundaries, 0)

		return [
			(ahead[:-1], behind[::-1][1:]),
			(lead[with_missing, columns], trail[without, columns]),
			alone,
		]

	def weight(self, sides: np.ndarray) -> np.ndarray:
		"""Total weight of each side."""
		return sides[..., 0]

	def score(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each side, so that a split gains the children's scores less the parent's."""
		return -sides[..., 1]

	def center(self, sides: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Prediction of the first target for each side."""
		return sides[..., 2]

	def pair_scores(
		self,
		left: np.ndarray,
		right: np.ndarray,
		n_left: np.ndarray,
		n_right: np.ndarray,
		directions: np.ndarray,
		bounds: Bounds,
	) -> np.ndarray:
		"""Scores of both sides of each pair, -inf where the pair breaks its feature's direction."""
		return scores_by_centers(self, left, right, directions, bounds)

	def children(
		self,
		rows: np.ndarray,
		left: np.ndarray,
		n_left: int,
		n_right: int,
		direction: int,
		bounds: Bounds,
	) -> tuple[Bounds, Bounds]:
		"""Conditions of the rows on each side of a split on a feature with a ``direction``."""
		return children_by_centers(self, rows, left, direction, bounds)

	def _prefixes(self, rows: np.ndarray, sequences: np.ndarray) -> np.ndarray:
		"""Sides of the first 1, 2, ... rows of each column of ``rows[sequences]``."""
		weights = self.weights[rows]
		totals = np.cumsum(weights[sequences], axis=0)
		found = [
			_prefix_medians(column, weights, sequences, totals) for column in self.targets[rows].T
		]
		deviations = np.mean([deviation for deviation, _ in found], axis=0)

		return np.stack([totals, deviations, found[0][1]], axis=-1)


def _member_medians(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Absolute deviation and median of the ``values`` weighted by each column of ``weights``."""
	order = np.argsort(values, kind="stable")
	cumulative = np.cumsum(weights[order], axis=0)
	half = cumulative[-1] / 2
	lower = values[order][np.argmax(cumulative >= half, axis=0)]
	upper = values[order][np.argmax(cumulative > half, axis=0)]
	deviations = (weights * np.abs(values[:, np.newaxis] - lower)).sum(axis=0)

	return deviations, (lower + upper) / 2


def _prefix_medians(
	values: np.ndarray, weights: np.ndarray, sequences: np.ndarray, totals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Absolute deviation and median of the first 1, 2, ... ``values[sequences]``."""
	ranked = np.argsort(values, kind="stable")
	ranks = np.empty(len(values), dtype=np.intp)
	ranks[ranked] = np.arange(len(values))

	# Measuring from a middle value keeps the terms of the deviation small.
	offset = values[ranked[len(values) // 2]]
	sorted_values, sorted_weights = values[ranked] - offset, weights[ranked]
	sequence_ranks = ranks[sequences]
	in_order = weights[sequences]
	weighted = in_order * sorted_values[sequence_ranks]

	lower, below, weighted_below = _ranks_reaching(
		sequence_ranks, in_order, weighted, totals / 2, strict=False
	)
	upper, _, _ = _ranks_reaching(sequence_ranks, in_order, weighted, totals / 2, strict=True)

	median = sorted_values[lower]
	up_to = below + sorted_weights[lower]
	weighted_up_to = weighted_below + sorted_weights[lower] * median
	deviations = median * (2 * up_to - totals) + np.cumsum(weighted, axis=0) - 2 * weighted_up_to

	return deviations, (median + sorted_values[upper]) / 2 + offset


def _ranks_reaching(
	ranks: np.ndarray,
	weights: np.ndarray,
	weighted: np.ndarray,
	halves: np.ndarray,
	*,
	strict: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Lowest rank reaching ``halves`` in each prefix, and the weight and weighted sum below it."""
	n_rows, n_columns = ranks.shape
	positions = np.arange(n_rows)[:, np.newaxis]
	columns = np.arange(n_columns)
	found = np.zeros(ranks.shape, dtype=np.intp)
	below, weighted_below = np.zeros(ranks.shape), np.zeros(ranks.shape)

	# Each level halves the range of ranks, counting the weight in the lower half by sorting the
	# samples on their column, the lower half they fall in and their position.
	for level in reversed(range((n_rows - 1).bit_length())):
		n_groups = ((n_rows - 1) >> level) + 1
		keys = ((columns * n_groups + (ranks >> level)) * n_rows + positions).ravel()
		order = np.argsort(keys)
		keys = keys[order]
		weight_sums = np.concatenate([[0], np.cumsum(weights.ravel()[order])])
		weighted_sums = np.concatenate([[0], np.cumsum(weighted.ravel()[order])])

		starts = (columns * n_groups + (found >> level)) * n_rows
		start = np.searchsorted(keys, starts.ravel())
		end = np.searchsorted(keys, (starts + positions + 1).ravel())
		inside = (weight_sums[end] - weight_sums[start]).reshape(ranks.shape)
		weighted_inside = (weighted_sums[end] - weighted_sums[start]).reshape(ranks.shape)

		reaching = below + inside
		passed = (reaching <= halves) if strict else (reaching < halves)
		below += np.where(passed, inside, 0)
		weighted_below += np.where(passed, weighted_inside, 0)
		found += np.where(passed, 1 << level, 0)

	return found, below, weighted_below
