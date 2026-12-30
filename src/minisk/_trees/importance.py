"""Contribution of each feature to the splits of a tree."""

import numpy as np

from minisk._trees.structure import Tree


def impurity_decreases(tree: Tree, n_features: int) -> np.ndarray:
	"""Decrease of the mean impurity of the samples from the splits on each feature."""
	if tree.impurity is None or tree.weighted_n_node_samples is None:
		raise ValueError("The tree needs impurity and weighted_n_node_samples")

	weighted = tree.weighted_n_node_samples * tree.impurity
	split = tree.children_left != -1
	left, right = tree.children_left[split], tree.children_right[split]
	decreases = weighted[split] - weighted[left] - weighted[right]
	totals = np.bincount(tree.feature[split], decreases, minlength=n_features)

	return totals / tree.weighted_n_node_samples[0]


def normalized(totals: np.ndarray) -> np.ndarray:
	"""Shares of the ``totals`` in their sum, or zeros without any."""
	total = totals.sum()

	return totals / total if total > 0 else totals
