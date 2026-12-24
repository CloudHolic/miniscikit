"""Rules of the growth: the leaf with the largest gain first, numbered as the leaves appear."""

import numpy as np

from minisk._trees.growth import Choice, FeatureBests, NodeContext, NodeSummary, Split
from minisk._trees.monotonic import Bounds
from minisk._trees.structure import Tree
from minisk.extra.lightgbm._constraints import SplitConstraints
from minisk.extra.lightgbm._features import drawn
from minisk.extra.lightgbm._monotone import MonotoneRanges, penalty_factor


class LGBMGrowthRules:
	"""Growth of one tree, which numbers its leaves and keeps the features left out below."""

	def __init__(
		self,
		features: np.ndarray,
		constraints: SplitConstraints,
		*,
		num_leaves: int,
		max_depth: int,
		min_gain: float,
		node_fraction: float,
	) -> None:
		self.allowed = features
		self.constraints = constraints
		self.node_fraction = node_fraction
		self.num_leaves = num_leaves
		self.max_depth = max_depth
		self.min_gain = min_gain
		self.leaf_indices = {0: 0}
		self.n_leaves = 1
		self.ranges = MonotoneRanges(
			constraints.directions, constraints.method, constraints.thresholds
		)
		# A leaf searched again keeps the features drawn for it.
		self.node_features: dict[int, np.ndarray] = {}
		self.bonuses: dict[int, list[int]] = {}

	@property
	def max_leaves(self) -> int | None:
		"""Number of leaves at which the growth stops."""
		return self.num_leaves

	@property
	def depth_first(self) -> bool:
		"""Whether the nodes are numbered depth first rather than in the order they were made."""
		return False

	def may_split(self, node: NodeContext) -> bool:
		"""Whether a split of ``node`` is searched for."""
		return node.summary.count >= 2 and (self.max_depth <= 0 or node.depth < self.max_depth)

	def features(
		self, node: NodeContext, varying: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		"""Features to search for a split of ``node``, drawn for each node among those allowed."""
		if node.index not in self.node_features:
			allowed = self.allowed
			interactions = self.constraints.interactions
			if interactions is not None:
				shared = frozenset().union(*(group for group in interactions if node.path <= group))
				allowed = allowed[np.isin(allowed, list(shared))]
			self.node_features[node.index] = drawn(allowed, self.node_fraction, rng)

		return self.node_features[node.index]

	def choose(self, node: NodeContext, rows: np.ndarray, bests: FeatureBests) -> Choice:
		"""Feature whose gain, adjusted for its costs, exceeds ``min_gain`` the most."""
		constraints = self.constraints
		features = bests.features
		gains = bests.scores - node.summary.score
		valid = gains > self.min_gain
		invalid = frozenset(features[~valid].tolist())

		adjusted = np.full(len(features), -np.inf)
		adjusted[valid] = constraints.gain_factors[features[valid]] * (gains[valid] - self.min_gain)
		costs = constraints.costs
		decisions = adjusted if costs is None else adjusted - costs.of(rows, features)
		if constraints.monotone_penalty > 0:
			monotone = valid & (constraints.directions[features] != 0)
			decisions[monotone] *= penalty_factor(node.depth, constraints.monotone_penalty)
		if costs is not None:
			for feature in self.bonuses.get(node.index, []):
				# Once a feature is used for the first time, LightGBM adds its coupled cost to
				# its gain in the leaves searched before, and drops its other penalties there.
				used = features == feature
				decisions[used] = adjusted[used] + costs.bonus(feature)

		column = int(np.argmax(decisions))
		if not decisions[column] > 0:
			return Choice(None, 0.0, invalid)

		return Choice(column, float(decisions[column]) + self.min_gain, invalid)

	def accepts(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> bool:
		"""Whether ``node`` is split into children with these summaries."""
		return True

	def priority(
		self, node: NodeContext, left: NodeSummary, right: NodeSummary, gain: float
	) -> tuple[float, int]:
		"""Key of the split of ``node``, the largest gain first and then the lowest leaf."""
		return -gain, self.leaf_indices[node.index]

	def after_split(
		self, parent: NodeContext, split: Split, children: tuple[NodeContext, NodeContext]
	) -> dict[int, Bounds]:
		"""Leaves to search again with their new ranges, after numbering the children."""
		left, right = children
		self.leaf_indices[left.index] = self.leaf_indices[parent.index]
		self.leaf_indices[right.index] = self.n_leaves
		self.n_leaves += 1

		changed: dict[int, Bounds] = dict(self.ranges.after_split(parent.index, split, children))
		for leaf in changed:
			self.bonuses.pop(leaf, None)

		costs = self.constraints.costs
		rows = np.concatenate([split.left, split.right])
		if costs is not None and costs.record(split.feature, rows):
			for leaf, bounds in self.ranges.bounds.items():
				if leaf not in changed:
					self.bonuses.setdefault(leaf, []).append(split.feature)
					changed[leaf] = bounds

		return changed

	def leaf_table(self, tree: Tree) -> np.ndarray:
		"""Leaf number of each node of the grown ``tree``, -1 for a node that was split."""
		table = np.full(tree.node_count, -1, dtype=np.int32)
		leaves = np.flatnonzero(tree.children_left == -1)
		table[leaves] = [self.leaf_indices[node] for node in leaves.tolist()]

		return table
