"""Rules of the growth: which nodes split, in what order, and when a split is worth it."""

from dataclasses import dataclass

import numpy as np

from minisk._trees.growth import Choice, FeatureBests, NodeContext, NodeSummary, Split, first_best
from minisk._trees.monotonic import Bounds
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
		return node.summary.count >= 2 and (self.max_depth == 0 or node.depth < self.max_depth)

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, in the order that settles ties."""
		return self.sampler.features(node, rng)

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature to split ``node`` on among its best splits."""
		return first_best(node, bests)

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return gain > MIN_GAIN and gain >= self.gamma

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the lowest first and the earliest node on ties."""
		return (-gain if self.lossguide else 0.0), 0

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""New conditions of the open leaves, by number, to search again after a split."""
		return {}
