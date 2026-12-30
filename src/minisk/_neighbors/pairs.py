"""Pairs of samples that are neighbors."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from minisk._core.blocks import row_blocks
from minisk._distances.metric import Metric


@dataclass(frozen=True)
class NeighborPairs:
	"""Each sample with each of its neighbors, itself included, in the order of both."""

	samples: np.ndarray
	neighbors: np.ndarray


def neighbor_pairs(found: Iterable[tuple[np.ndarray, np.ndarray]], n_samples: int) -> NeighborPairs:
	"""Pairs that were ``found`` in any order, with each sample added to its own neighbors."""
	# In one order, sums of weights round the same whichever way the pairs were found.
	# A pair is held as one number, which takes half the memory and sorts faster.
	keys = [np.arange(n_samples) * (n_samples + 1)]
	for samples, neighbors in found:
		others = samples != neighbors
		keys.append(samples[others] * n_samples + neighbors[others])

	return NeighborPairs(*np.divmod(np.sort(np.concatenate(keys)), n_samples))


def distances_between(
	a: np.ndarray, b: np.ndarray, rows: np.ndarray, columns: np.ndarray, metric: Metric
) -> np.ndarray:
	"""Distance from each of these ``rows`` of ``a`` to the one of ``columns`` in ``b``."""
	distances = np.empty(len(rows))
	for pairs in row_blocks(len(rows), b.shape[1]):
		distances[pairs] = metric.between(a[rows[pairs]], b[columns[pairs]])

	return distances


def first_linked(a: np.ndarray, b: np.ndarray, n_samples: int) -> np.ndarray:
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
