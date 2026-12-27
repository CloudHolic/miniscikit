"""Clusters of the samples with enough others around them."""

import numpy as np

from minisk._neighbors.pairs import NeighborPairs


def core_samples(
	pairs: NeighborPairs, weights: np.ndarray | None, n_samples: int, min_samples: int
) -> np.ndarray:
	"""Whether the neighbors of each sample weigh at least ``min_samples``."""
	found = None if weights is None else weights[pairs.neighbors]

	return np.bincount(pairs.samples, found, minlength=n_samples) >= min_samples


def density_labels(pairs: NeighborPairs, core: np.ndarray) -> np.ndarray:
	"""Cluster of each sample, numbered by their first core samples, or -1 for noise."""
	from_core, to_core = core[pairs.samples], core[pairs.neighbors]
	linked = from_core & to_core
	roots = _first_linked(pairs.samples[linked], pairs.neighbors[linked], len(core))

	n_samples = len(core)
	labels = np.full(n_samples, n_samples)
	labels[core] = np.unique(roots[core], return_inverse=True)[1]

	# A sample at the border of several clusters joins the first of them.
	border = from_core & ~to_core
	np.minimum.at(labels, pairs.neighbors[border], labels[pairs.samples[border]])
	labels[labels == n_samples] = -1

	return labels


def _first_linked(a: np.ndarray, b: np.ndarray, n_samples: int) -> np.ndarray:
	"""First of all the samples that each one is linked to, directly or through others."""
	roots = np.arange(n_samples)

	while True:
		first, second = roots[a], roots[b]
		apart = first != second
		if not apart.any():
			return roots

		a, b, first, second = a[apart], b[apart], first[apart], second[apart]
		np.minimum.at(roots, np.maximum(first, second), np.minimum(first, second))
		while (roots[roots] != roots).any():
			roots = roots[roots]
