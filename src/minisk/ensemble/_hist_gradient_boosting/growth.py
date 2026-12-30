"""Rules of the growth: the leaf with the largest gain first, on the features allowed there."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from minisk._trees.growth import Choice, FeatureBests, GrowthRules, NodeContext, first_best
from minisk._trees.interactions import allowed_features


@dataclass
class HistGrowthRules(GrowthRules):
	"""Growth that splits the leaf with the largest gain until ``max_leaves``."""

	max_leaves: int | None
	max_depth: int | None
	max_features: float
	interactions: list[frozenset[int]] | None

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return self.max_depth is None or node.depth < self.max_depth

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, drawn among those allowed there."""
		allowed = allowed_features(self.interactions, node.path, np.arange(len(varying)))
		if self.max_features == 1:
			return allowed

		count = ceil(self.max_features * len(allowed))

		return np.sort(rng.choice(allowed, count, replace=False))

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature with the largest gain, if it is positive."""
		choice = first_best(node, bests)

		return choice if choice.gain > 0 else Choice(None, 0.0)
