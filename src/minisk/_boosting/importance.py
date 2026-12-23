"""Totals over the splits of trees for each feature."""

import numpy as np

from minisk._trees.structure import Tree


def split_totals(
	trees: list[Tree], gains: list[np.ndarray], n_features: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Number of splits, total gain and total cover of each feature."""
	counts = np.zeros(n_features, dtype=np.int64)
	total_gains, total_covers = np.zeros(n_features), np.zeros(n_features)

	for tree, tree_gains in zip(trees, gains, strict=True):
		split = tree.children_left != -1
		features = tree.feature[split]
		covers = tree.weighted_n_node_samples

		counts += np.bincount(features, minlength=n_features)
		total_gains += np.bincount(features, tree_gains[split], minlength=n_features)
		if covers is not None:
			total_covers += np.bincount(features, covers[split], minlength=n_features)

	return counts, total_gains, total_covers
