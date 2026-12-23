"""Second-order expansion of a loss, and the measure of samples by its sums."""

import numpy as np

from minisk._trees.monotonic import Bounds, Limit
from minisk._trees.sums import SumMeasure


class SecondOrder:
	"""Second-order expansion of a loss from the gradients and Hessians of its samples."""

	def __init__(
		self, n_outputs: int, reg_lambda: float, reg_alpha: float, max_delta_step: float
	) -> None:
		self.n_outputs = n_outputs
		self.reg_lambda = reg_lambda
		self.reg_alpha = reg_alpha
		self.max_delta_step = max_delta_step

	def statistics(self, gradients: np.ndarray, hessians: np.ndarray) -> np.ndarray:
		"""Total Hessian of each sample followed by its gradients and Hessians."""
		return np.column_stack([hessians.sum(axis=1), gradients, hessians])

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each node under ``bounds``; a split gains its children's less its parent's."""
		return self.score_with(sums, self._weights(sums, bounds))

	def score_with(self, sums: np.ndarray, weights: np.ndarray) -> np.ndarray:
		"""Score of each node with the given weights for its outputs."""
		gradients, hessians = self._parts(sums)
		terms = (
			2 * gradients * weights
			+ (hessians + self.reg_lambda) * weights**2
			+ 2 * self.reg_alpha * np.abs(weights)
		)

		return -terms.sum(axis=-1)

	def pair_weights(
		self, left: np.ndarray, right: np.ndarray, directions: np.ndarray, bounds: Bounds
	) -> tuple[np.ndarray, np.ndarray]:
		"""Weights of both sides of each pair, shared by the outputs that break the direction."""
		weights_left, weights_right = self._weights(left, bounds), self._weights(right, bounds)
		broken = (weights_left - weights_right) * directions[:, np.newaxis] > 0
		shared = self._weights(left + right, bounds, n_nodes=2)

		return np.where(broken, shared, weights_left), np.where(broken, shared, weights_right)

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		"""Score of each node per unit of Hessian, negated."""
		totals = sums[..., 0]
		scores = self.score(sums, Bounds())

		return np.divide(-scores, totals, out=np.zeros_like(scores), where=totals > 0)

	def value(self, sums: np.ndarray) -> np.ndarray:
		"""Weight of one node for each output, one row per output."""
		return self._weights(sums, Bounds())[:, np.newaxis]

	def mean(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Weight of the first output of each node under ``bounds``."""
		return self._weights(sums, bounds)[..., 0]

	def clip(self, value: np.ndarray, lower: Limit, upper: Limit) -> np.ndarray:
		"""Weights ``value`` of one node, one row per output, kept within the limits."""
		return np.clip(value, np.reshape(lower, (-1, 1)), np.reshape(upper, (-1, 1)))

	def _parts(self, sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		k = self.n_outputs

		return sums[..., 1 : 1 + k], sums[..., 1 + k :]

	def _weights(self, sums: np.ndarray, bounds: Bounds, n_nodes: int = 1) -> np.ndarray:
		"""Best weights of each node, or of ``n_nodes`` nodes that share them, under ``bounds``."""
		gradients, hessians = self._parts(sums)
		alpha, curvature = n_nodes * self.reg_alpha, hessians + n_nodes * self.reg_lambda
		shrunk = np.sign(gradients) * np.maximum(np.abs(gradients) - alpha, 0)

		# A node without Hessian has no curvature to step along, so its weight stays 0.
		weights = np.divide(-shrunk, curvature, out=np.zeros_like(shrunk), where=hessians > 0)
		if self.max_delta_step > 0:
			weights = np.clip(weights, -self.max_delta_step, self.max_delta_step)

		return np.clip(weights, bounds.lower, bounds.upper)


class SecondOrderMeasure(SumMeasure):
	"""Measure by the sums of gradients and Hessians, sharing weights that break a direction."""

	def __init__(self, gradients: np.ndarray, hessians: np.ndarray, objective: SecondOrder) -> None:
		super().__init__(objective.statistics(gradients, hessians), objective)
		self.second_order = objective

	def pair_scores(
		self,
		left: np.ndarray,
		right: np.ndarray,
		n_left: np.ndarray,
		n_right: np.ndarray,
		directions: np.ndarray,
		bounds: Bounds,
	) -> np.ndarray:
		"""Scores of both sides of each pair, with the outputs that break the direction tied."""
		weights_left, weights_right = self.second_order.pair_weights(
			left, right, directions, bounds
		)

		return self.second_order.score_with(left, weights_left) + self.second_order.score_with(
			right, weights_right
		)

	def children(
		self,
		rows: np.ndarray,
		left: np.ndarray,
		n_left: int,
		n_right: int,
		direction: int,
		bounds: Bounds,
	) -> tuple[Bounds, Bounds]:
		"""Conditions of the two sides of a split, meeting halfway between their weights."""
		if direction == 0:
			return bounds, bounds

		sides = self.sides(rows, np.column_stack([left, ~left]))
		weights_left, weights_right = self.second_order.pair_weights(
			sides[:1], sides[1:], np.array([direction]), bounds
		)

		return bounds.children(direction, weights_left[0], weights_right[0])
