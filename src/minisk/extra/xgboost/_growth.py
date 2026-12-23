"""Rules of the growth: which nodes split, in what order, and when a split is worth it."""

from dataclasses import dataclass

import numpy as np

from minisk._trees.growth import NodeContext, NodeSummary
from minisk.extra.xgboost._features import FeatureSampler

MIN_GAIN = 1e-6


@dataclass(frozen=True)
class XGBGrowthRules:
	"""Growth level by level or largest gain first, with the gain held to ``gamma``."""

	max_depth: int
	leaf_limit: int
	lossguide: bool
	gamma: float
	sampler: FeatureSampler

	@property
	def max_leaves(self) -> int | None:
		"""Number of leaves at which the growth stops."""
		return self.leaf_limit or None

	@property
	def depth_first(self) -> bool:
		"""Whether the nodes are numbered depth first rather than in the order they were made."""
		return False

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return self.max_depth == 0 or node.depth < self.max_depth

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, in the order that settles ties."""
		return self.sampler.features(node, rng)

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return gain > MIN_GAIN and gain >= self.gamma

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> float:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return -gain if self.lossguide else 0.0
