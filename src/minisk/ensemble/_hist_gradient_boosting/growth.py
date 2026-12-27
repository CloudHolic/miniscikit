"""Rules of the growth: the leaf with the largest gain first, on the features allowed there."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from minisk._trees.growth import Choice, FeatureBests, NodeContext, NodeSummary, Split, first_best
from minisk._trees.monotonic import Bounds


@dataclass(frozen=True)
class HistGrowthRules:
	"""Growth that splits the leaf with the largest gain until ``max_leaves``."""

	max_leaves: int | None
	max_depth: int | None
	max_features: float
	interactions: list[frozenset[int]] | None

	@property
	def depth_first(self) -> bool:
		"""Whether the nodes are numbered depth first rather than in the order they were made."""
		return False

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return self.max_depth is None or node.depth < self.max_depth

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, drawn among those allowed there."""
		allowed = np.arange(len(varying))
		if self.interactions is not None:
			sets = [features for features in self.interactions if node.path <= features]
			allowed = np.array(sorted(frozenset().union(*sets)), dtype=np.intp)
		if self.max_features == 1:
			return allowed

		count = ceil(self.max_features * len(allowed))

		return np.sort(rng.choice(allowed, count, replace=False))

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature with the largest gain, if it is positive."""
		choice = first_best(node, bests)

		return choice if choice.gain > 0 else Choice(None, 0.0)

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return True

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return -gain, 0

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""New conditions of the open leaves, by number, to search again after a split."""
		return {}
