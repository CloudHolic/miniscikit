"""Importance of the features from the splits of the trees."""

import numpy as np

from minisk._boosting.importance import split_totals
from minisk._trees.importance import normalized
from minisk._trees.structure import Tree


def importances(
	trees: list[Tree], gains: list[np.ndarray], n_features: int, importance_type: str
) -> np.ndarray:
	"""Importance of each feature of one kind, normalized to sum to 1, as float32."""
	counts, total_gains, total_covers = split_totals(trees, gains, n_features)

	used = counts > 0
	values = {
		"weight": counts.astype(np.float64),
		"total_gain": total_gains,
		"total_cover": total_covers,
		"gain": np.divide(total_gains, counts, out=np.zeros(n_features), where=used),
		"cover": np.divide(total_covers, counts, out=np.zeros(n_features), where=used),
	}[importance_type]

	return normalized(values).astype(np.float32)
