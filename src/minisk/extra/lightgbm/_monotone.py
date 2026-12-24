"""Ranges of the leaf values of a tree that keep it monotonic, by each of the three methods."""

from dataclasses import dataclass, replace

import numpy as np

from minisk._trees.growth import NodeContext, Split
from minisk._trees.monotonic import Bounds
from minisk.extra.lightgbm._second_order import EPSILON, NodeCondition


def penalty_factor(depth: int, penalty: float) -> float:
	"""Factor of the gain of a split on a monotonic feature at ``depth`` under ``penalty``."""
	if penalty == 0:
		return 1.0
	if penalty >= depth + 1:
		return EPSILON
	if penalty <= 1:
		return 1 - penalty / 2**depth

	return 1 - 2 ** (penalty - 1 - depth)


@dataclass(frozen=True)
class _Region:
	"""Values of the features that reach a node: ``(low, high]`` and the categories that do."""

	low: np.ndarray
	high: np.ndarray
	categories: dict[int, np.ndarray]

	def sides(self, split: Split) -> tuple[_Region, _Region]:
		feature = split.feature
		if split.categories is not None:
			shared = self.categories.get(feature, np.ones(len(split.categories), dtype=bool))
			left = self.categories | {feature: shared & split.categories}
			right = self.categories | {feature: shared & ~split.categories}

			return replace(self, categories=left), replace(self, categories=right)

		high, low = self.high.copy(), self.low.copy()
		high[feature] = min(high[feature], split.threshold)
		low[feature] = max(low[feature], split.threshold)

		return replace(self, high=high), replace(self, low=low)

	def parted(self, other: _Region) -> np.ndarray:
		"""Whether a threshold on each feature parts the two regions."""
		return (self.high <= other.low) | (other.high <= self.low)

	def shares_categories(self, other: _Region) -> bool:
		"""Whether some category of every feature reaches both regions."""
		return all(
			(mask & other.categories[feature]).any()
			for feature, mask in self.categories.items()
			if feature in other.categories
		)


class MonotoneRanges:
	"""Ranges of the values of the leaves of one tree, kept as its leaves are split."""

	def __init__(self, directions: np.ndarray, method: str, thresholds: list[np.ndarray]) -> None:
		n_features = len(directions)
		self.directions = directions
		self.constrained = np.flatnonzero(directions)
		self.method = method
		self.thresholds = np.full((n_features, max(map(len, thresholds))), np.inf)
		for row, values in zip(self.thresholds, thresholds, strict=True):
			row[: len(values)] = values
		self.regions = {0: _Region(np.full(n_features, -np.inf), np.full(n_features, np.inf), {})}
		self.values: dict[int, float] = {}
		self.bounds: dict[int, NodeCondition] = {0: NodeCondition()}

	def after_split(
		self, parent: int, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, NodeCondition]:
		"""New conditions of the leaves, by number, after ``parent`` is split into ``children``."""
		left, right = (child.index for child in children)
		region = self.regions.pop(parent)
		self.regions[left], self.regions[right] = region.sides(split)
		del self.bounds[parent]
		self.values.pop(parent, None)
		for child, bounds in zip((left, right), split.bounds, strict=True):
			assert isinstance(bounds, NodeCondition)
			self.bounds[child] = bounds
			self.values[child] = float(children[0 if child == left else 1].summary.value[0, 0])

		if not len(self.constrained):
			return {left: self.bounds[left], right: self.bounds[right]}

		before = dict(self.bounds)
		direction = int(self.directions[split.feature])
		if self.method == "advanced":
			# Only the leaves in order with the parent can be in order with a child.
			for leaf in self.bounds:
				if leaf in (left, right) or self._order(region, self.regions[leaf]):
					self.bounds[leaf] = self._recomputed(leaf)
		else:
			self._narrow_children(left, right, direction)
			if self.method == "intermediate":
				for child in (left, right):
					self._narrow_others(child)

		changed = [
			leaf for leaf, bounds in self.bounds.items() if not _same_ranges(bounds, before[leaf])
		]
		for leaf in changed:
			if leaf not in (left, right):
				# LightGBM smooths the children of a leaf searched again toward its own best
				# value, as at the root.
				self.bounds[leaf] = replace(self.bounds[leaf], value=None)

		return {leaf: self.bounds[leaf] for leaf in dict.fromkeys([left, right, *changed])}

	def _narrow_children(self, left: int, right: int, direction: int) -> None:
		if direction == 0:
			return

		low, high = self.bounds[left], self.bounds[right]
		value_left, value_right = self.values[left], self.values[right]
		if self.method == "basic":
			middle = (value_left + value_right) / 2
			below, above = (left, right) if direction > 0 else (right, left)
			self.bounds[below] = replace(self.bounds[below], upper=middle)
			self.bounds[above] = replace(self.bounds[above], lower=middle)
		elif direction > 0:
			self.bounds[left] = replace(low, upper=min(low.upper, value_right))
			self.bounds[right] = replace(high, lower=max(high.lower, value_left))
		else:
			self.bounds[left] = replace(low, lower=max(low.lower, value_right))
			self.bounds[right] = replace(high, upper=min(high.upper, value_left))

	def _narrow_others(self, child: int) -> None:
		value = self.values[child]
		for leaf, bounds in self.bounds.items():
			order = self._order(self.regions[child], self.regions[leaf])
			if order > 0:
				self.bounds[leaf] = replace(bounds, lower=max(bounds.lower, value))
			elif order < 0:
				self.bounds[leaf] = replace(bounds, upper=min(bounds.upper, value))

	def _recomputed(self, leaf: int) -> NodeCondition:
		"""Range of ``leaf`` and of both sides of its candidates among the leaves there are."""
		region = self.regions[leaf]
		lower, upper = -np.inf, np.inf
		lowers = np.full((2, *self.thresholds.shape), -np.inf)
		uppers = np.full((2, *self.thresholds.shape), np.inf)
		for other, value in self.values.items():
			neighbor = self.regions[other]
			order = self._order(neighbor, region)
			if order == 0:
				continue

			# A boundary can part a side from the neighbor, which then no longer limits it.
			met = np.stack(
				[
					neighbor.low[:, np.newaxis] < self.thresholds,
					neighbor.high[:, np.newaxis] > self.thresholds,
				]
			)
			met[:, region.parted(neighbor)] = True
			if order > 0:
				lower = max(lower, value)
				lowers[met] = np.maximum(lowers[met], value)
			else:
				upper = min(upper, value)
				uppers[met] = np.minimum(uppers[met], value)

		left, right = (Bounds(low, high) for low, high in zip(lowers, uppers, strict=True))

		return replace(self.bounds[leaf], lower=lower, upper=upper, sides=(left, right))

	def _order(self, first: _Region, second: _Region) -> int:
		"""1 if ``second`` may not predict less than ``first``, -1 if not more, else 0."""
		parted = first.parted(second)
		if np.count_nonzero(parted) != 1 or not first.shares_categories(second):
			return 0

		feature = int(np.argmax(parted))
		side = 1 if first.high[feature] <= second.low[feature] else -1

		return side * int(self.directions[feature])


def _same_ranges(first: NodeCondition, second: NodeCondition) -> bool:
	if first.sides is None or second.sides is None:
		return first == second and first.sides is second.sides

	return first == second and all(
		np.array_equal(a.lower, b.lower) and np.array_equal(a.upper, b.upper)
		for a, b in zip(first.sides, second.sides, strict=True)
	)
