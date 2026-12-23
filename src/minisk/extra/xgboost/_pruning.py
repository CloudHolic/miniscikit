"""Pruning of the splits that gain less than ``gamma``, from the leaves up."""

import numpy as np

from minisk._trees.pruning import collapse
from minisk._trees.structure import Tree


def prune_by_gain(tree: Tree, gains: np.ndarray, gamma: float) -> tuple[Tree, np.ndarray]:
	"""Tree with the splits that gain less than ``gamma`` cut back to leaves, and its gains."""
	left, right = tree.children_left, tree.children_right
	leaf = left == -1
	pruned = np.zeros(tree.node_count, dtype=bool)

	# Children come after their parents, so going backwards prunes from the leaves up.
	for node in range(tree.node_count - 1, -1, -1):
		if leaf[node]:
			continue

		children_leaves = (leaf | pruned)[[left[node], right[node]]].all()
		if children_leaves and gains[node] < gamma:
			pruned[node] = True

	if not pruned.any():
		return tree, gains

	collapsed, kept = collapse(tree, pruned, depth_first=False)

	return collapsed, np.where(pruned[kept], 0.0, gains[kept])
