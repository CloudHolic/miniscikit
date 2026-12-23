"""Features that each node of a tree may split on."""

import numpy as np

from minisk._trees.growth import NodeContext


class FeatureSampler:
	"""Features drawn for a tree, then for each depth and each node, within the constraints."""

	def __init__(
		self,
		n_features: int,
		fractions: tuple[float, float, float],
		weights: np.ndarray | None,
		groups: list[frozenset[int]] | None,
		rng: np.random.Generator,
	) -> None:
		self.fractions = fractions
		self.weights = weights
		self.groups = groups
		self.levels: dict[int, np.ndarray] = {}
		self.tree = self._draw(np.arange(n_features), fractions[0], rng)

	def features(self, node: NodeContext, rng: np.random.Generator) -> np.ndarray:
		"""Features drawn for ``node`` that the constraints allow after the features above it."""
		if node.depth not in self.levels:
			self.levels[node.depth] = self._draw(self.tree, self.fractions[1], rng)
		drawn = self._draw(self.levels[node.depth], self.fractions[2], rng)

		if self.groups is None:
			return drawn

		allowed = set().union(*(group for group in self.groups if node.path <= group))

		return drawn[np.isin(drawn, list(allowed))]

	def _draw(self, features: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
		"""Sorted features drawn without replacement, in proportion to their weights if any."""
		if fraction == 1:
			return features

		count = max(1, int(np.float32(fraction) * np.float32(len(features))))
		if self.weights is None:
			return np.sort(rng.choice(features, count, replace=False))

		# Exponential races draw one feature after another in proportion to the weights; features
		# without weight lose every race, in random order among themselves.
		weights = self.weights[features]
		races = np.where(
			weights > 0, rng.exponential(size=len(features)) / np.maximum(weights, 1e-300), np.inf
		)
		order = np.lexsort((rng.random(len(features)), races))

		return np.sort(features[order[:count]])
