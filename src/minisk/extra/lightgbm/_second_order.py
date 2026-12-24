"""Second-order expansion of the loss, with smoothing toward the parent and its node condition."""

from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np

from minisk._trees.growth import NodeSummary
from minisk._trees.monotonic import Bounds, Candidates, Limit
from minisk._trees.sums import SumMeasure

EPSILON = float(np.float32(1e-15))


@dataclass(frozen=True)
class NodeCondition(Bounds):
	"""Range of a node's value, the value once known, and what differs for the children."""

	value: float | None = None
	extra_l2: float = 0.0
	sides: tuple[Bounds, Bounds] | None = field(default=None, compare=False)

	def at(self, candidates: Candidates) -> Self:
		"""Condition of these candidate splits, with the ranges of their own sides."""
		if self.sides is None:
			return self

		left, right = (
			Bounds(np.asarray(side.lower)[candidates], np.asarray(side.upper)[candidates])
			for side in self.sides
		)

		return replace(self, sides=(left, right))


class LGBMSecondOrder:
	"""Expansion of the loss in the sums of Hessians and gradients, kept as ``[h, g]``."""

	def __init__(
		self, reg_lambda: float, reg_alpha: float, max_delta_step: float, path_smooth: float
	) -> None:
		self.reg_lambda = reg_lambda
		self.reg_alpha = reg_alpha
		self.max_delta_step = max_delta_step
		self.path_smooth = path_smooth

	def raw_value(self, sums: np.ndarray, extra_l2: float = 0.0) -> np.ndarray:
		"""Best value of each node on its own, before smoothing and the range."""
		# LightGBM keeps the denominator off 0 with a margin of single-precision 1e-15.
		curvature = sums[..., 0] + self.reg_lambda + extra_l2 + EPSILON
		values = -self._shrunk(sums[..., 1]) / curvature
		if self.max_delta_step > 0:
			values = np.clip(values, -self.max_delta_step, self.max_delta_step)

		return values

	def smoothed(self, values: Limit, counts: Limit, parent: Limit) -> np.ndarray:
		"""Values of nodes with ``counts`` samples pulled toward their ``parent``'s value."""
		values = np.asarray(values, dtype=np.float64)
		if self.path_smooth == 0:
			return values

		shares = np.asarray(counts, dtype=np.float64) / self.path_smooth

		return values * shares / (shares + 1) + np.asarray(parent) / (shares + 1)

	def score_with(self, sums: np.ndarray, values: np.ndarray, extra_l2: float = 0.0) -> np.ndarray:
		"""Score of each node with the given values; a split gains its children's less its own."""
		curvature = sums[..., 0] + self.reg_lambda + extra_l2

		return -(2 * self._shrunk(sums[..., 1]) * values + curvature * values**2)

	def score(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Score of each node with its own value within ``bounds``."""
		return self.score_with(sums, self.mean(sums, bounds))

	def impurity(self, sums: np.ndarray) -> np.ndarray:
		"""Impurity of each node, which this expansion does not have."""
		return np.zeros(np.shape(sums)[:-1])

	def value(self, sums: np.ndarray) -> np.ndarray:
		"""Value of one node, one row per output."""
		return np.reshape(self.raw_value(sums), (1, 1))

	def mean(self, sums: np.ndarray, bounds: Bounds) -> np.ndarray:
		"""Value of each node on its own within ``bounds``."""
		return np.clip(self.raw_value(sums), bounds.lower, bounds.upper)

	def clip(self, value: np.ndarray, lower: Limit, upper: Limit) -> np.ndarray:
		"""Value ``value`` of one node kept within the limits."""
		return np.clip(value, lower, upper)

	def _shrunk(self, gradients: np.ndarray) -> np.ndarray:
		return np.sign(gradients) * np.maximum(np.abs(gradients) - self.reg_alpha, 0)


class LGBMMeasure(SumMeasure):
	"""Measure whose children take smoothed values within the range of their node condition."""

	objective: LGBMSecondOrder

	def __init__(
		self, gradients: np.ndarray, hessians: np.ndarray, second_order: LGBMSecondOrder
	) -> None:
		super().__init__(np.column_stack([hessians, gradients]), second_order)
		self.objective = second_order

	def root(self) -> NodeCondition:
		"""Condition of the root."""
		return NodeCondition()

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Summary of the node, whose score smooths its own best value toward its value."""
		second_order = self.objective
		sums = self.statistics[rows].sum(axis=0)
		raw = second_order.raw_value(sums)
		value = float(_value_of(bounds, raw))
		score = second_order.score_with(sums, second_order.smoothed(raw, len(rows), value))

		return NodeSummary(np.array([[value]]), 0.0, float(score), float(sums[0]), len(rows))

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
		condition = _as_condition(bounds)
		parent = _value_of(condition, self.objective.raw_value(left + right))
		range_left, range_right = condition.sides or (condition, condition)
		values_left = self._child_values(left, n_left, parent, condition.extra_l2, range_left)
		values_right = self._child_values(right, n_right, parent, condition.extra_l2, range_right)
		scores = self.objective.score_with(
			left, values_left, condition.extra_l2
		) + self.objective.score_with(right, values_right, condition.extra_l2)

		return np.where((values_left - values_right) * directions > 0, -np.inf, scores)

	def children(
		self,
		rows: np.ndarray,
		left: np.ndarray,
		n_left: int,
		n_right: int,
		direction: int,
		bounds: Bounds,
	) -> tuple[NodeCondition, NodeCondition]:
		"""Conditions of the two sides of a split: the values of the children, in its range."""
		condition = _as_condition(bounds)
		sides = self.sides(rows, np.column_stack([left, ~left]))
		parent = _value_of(condition, self.objective.raw_value(sides.sum(axis=0)))
		ranges = condition.sides or (condition, condition)
		value_left, value_right = (
			float(self._child_values(side, count, parent, condition.extra_l2, limits))
			for side, count, limits in zip(sides, (n_left, n_right), ranges, strict=True)
		)

		return (
			NodeCondition(condition.lower, condition.upper, value_left),
			NodeCondition(condition.lower, condition.upper, value_right),
		)

	def _child_values(
		self, sums: np.ndarray, counts: Limit, parent: Limit, extra_l2: float, limits: Bounds
	) -> np.ndarray:
		raw = self.objective.raw_value(sums, extra_l2)
		smoothed = self.objective.smoothed(raw, counts, parent)

		return np.clip(smoothed, limits.lower, limits.upper)


def _as_condition(bounds: Bounds) -> NodeCondition:
	return (
		bounds if isinstance(bounds, NodeCondition) else NodeCondition(bounds.lower, bounds.upper)
	)


def _value_of(bounds: Bounds, raw: np.ndarray) -> np.ndarray:
	"""Value of the node under ``bounds``, its own best value at the root."""
	value = bounds.value if isinstance(bounds, NodeCondition) else None

	return raw if value is None else np.full(np.shape(raw), value)
