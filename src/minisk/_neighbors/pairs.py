"""Pairs of samples that are neighbors."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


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
