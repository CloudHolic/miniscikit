"""Importance of the features from the splits of the trees."""

import numpy as np

from minisk._trees.structure import Tree


def importances(
	trees: list[Tree], gains: list[np.ndarray], n_features: int, importance_type: str
) -> np.ndarray:
	"""Importance of each feature of one kind, normalized to sum to 1, as float32."""
	counts, total_gains, total_covers = (
		np.zeros(n_features),
		np.zeros(n_features),
		np.zeros(n_features),
	)
	for tree, tree_gains in zip(trees, gains, strict=True):
		split = tree.children_left != -1
		features = tree.feature[split]
		covers = tree.weighted_n_node_samples
		counts += np.bincount(features, minlength=n_features)
		total_gains += np.bincount(features, tree_gains[split], minlength=n_features)
		if covers is not None:
			total_covers += np.bincount(features, covers[split], minlength=n_features)

	used = counts > 0
	values = {
		"weight": counts,
		"total_gain": total_gains,
		"total_cover": total_covers,
		"gain": np.divide(total_gains, counts, out=np.zeros(n_features), where=used),
		"cover": np.divide(total_covers, counts, out=np.zeros(n_features), where=used),
	}[importance_type]
	total = values.sum()

	return (values / total if total > 0 else values).astype(np.float32)
