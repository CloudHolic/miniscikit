"""Combination of the graph of the samples with what their targets say."""

import numpy as np

from minisk.extra.umap._graph import Edges, aligned, symmetrized

UNLABELED = -1
# Exponents by which weights fall between classes and next to samples without a label.
CLASS_GAP = 2.5
UNKNOWN_GAP = 1.0
# Largest weight for a pair of samples whose targets are not neighbors.
MAX_UNLIKE = 1e-4


def with_labels(edges: Edges, labels: np.ndarray, weight: float) -> Edges:
	"""Edges weakened between classes, the more the closer ``weight`` is to 1."""
	first, second = labels[edges.rows], labels[edges.columns]
	unknown = (first == UNLABELED) | (second == UNLABELED)
	gap = np.exp(-CLASS_GAP / (1 - weight)) if weight < 1 else 0.0
	factors = np.where(unknown, np.exp(-UNKNOWN_GAP), np.where(first == second, 1.0, gap))

	return _balanced(edges.reweighted(edges.weights * factors))


def with_targets(edges: Edges, targets: Edges, weight: float) -> Edges:
	"""Edges multiplied by those between targets, whose part grows with ``weight``."""
	both, given, wanted = aligned(edges, targets)
	given = np.where(given > 0, given, edges.weights.min(initial=1) / 2)
	unlike = min(targets.weights.min(initial=1) / 2, MAX_UNLIKE)
	wanted = np.where(wanted > 0, wanted, unlike)

	if weight < 0.5:
		return _balanced(both.reweighted(given * wanted ** (weight / (1 - weight))))

	return _balanced(both.reweighted(given ** ((1 - weight) / weight) * wanted))


def _balanced(edges: Edges) -> Edges:
	"""Edges in both directions after the strongest from each sample is given weight 1."""
	strongest = np.zeros(edges.n_columns)
	np.maximum.at(strongest, edges.rows, edges.weights)

	return symmetrized(edges.reweighted(edges.weights / strongest[edges.rows]))
