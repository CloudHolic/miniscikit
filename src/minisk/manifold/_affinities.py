"""Probabilities that make near samples likely pairs."""

from dataclasses import dataclass
from typing import Self

import numpy as np

TOLERANCE = 1e-5
MAX_STEPS = 100


@dataclass(frozen=True)
class NeighborAffinities:
	"""Probabilities of the pairs of neighbors, those of sample ``i`` from ``starts[i]``."""

	starts: np.ndarray
	neighbors: np.ndarray
	values: np.ndarray

	def astype(self, dtype: np.dtype) -> Self:
		"""The same pairs with their probabilities in another type."""
		return type(self)(self.starts, self.neighbors, self.values.astype(dtype))


def dense_affinities(squares: np.ndarray, perplexity: float) -> np.ndarray:
	"""Symmetric probabilities of all pairs of samples, given their squared distances."""
	n_samples = len(squares)
	others = ~np.eye(n_samples, dtype=bool)
	affinities = np.zeros((n_samples, n_samples))
	rows = squares[others].reshape(n_samples, n_samples - 1)
	affinities[others] = _conditional(rows, perplexity).ravel()

	return (affinities + affinities.T) / (2 * n_samples)


def neighbor_affinities(
	neighbors: np.ndarray, squares: np.ndarray, perplexity: float
) -> NeighborAffinities:
	"""Symmetric probabilities of the pairs of which one is a neighbor of the other."""
	n_samples, count = neighbors.shape
	samples, others = np.repeat(np.arange(n_samples), count), neighbors.ravel()
	keys = np.concatenate([samples * n_samples + others, others * n_samples + samples])
	halves = np.tile(_conditional(squares, perplexity).ravel(), 2) / (2 * n_samples)

	pairs, places = np.unique(keys, return_inverse=True)
	firsts, seconds = np.divmod(pairs, n_samples)

	return NeighborAffinities(
		np.searchsorted(firsts, np.arange(n_samples + 1)), seconds, np.bincount(places, halves)
	)


def _conditional(squares: np.ndarray, perplexity: float) -> np.ndarray:
	"""Probabilities along each row whose entropy is the log of the perplexity."""
	# Only differences matter, and without the smallest square the sums stay away from 0.
	squares = squares - squares.min(axis=1, keepdims=True)
	# Dividing by a power of 2 near their mean is exact and lets the search start near its end.
	_, exponents = np.frexp(squares.mean(axis=1, keepdims=True))
	squares = np.ldexp(squares, -exponents)

	precisions = np.ones(len(squares))
	low, high = np.zeros(len(squares)), np.full(len(squares), np.inf)
	probabilities = np.empty_like(squares)
	active = np.arange(len(squares))

	for _ in range(MAX_STEPS):
		scaled = precisions[active, np.newaxis] * squares[active]
		weights = np.exp(-scaled)
		totals = weights.sum(axis=1)
		weights /= totals[:, np.newaxis]
		probabilities[active] = weights

		excess = np.log(totals) + np.vecdot(scaled, weights) - np.log(perplexity)
		wide = excess > 0
		low[active[wide]] = precisions[active[wide]]
		high[active[~wide]] = precisions[active[~wide]]

		active = active[np.abs(excess) > TOLERANCE]
		if not len(active):
			break
		bounded = np.isfinite(high[active])
		precisions[active] = np.where(
			bounded, (low[active] + np.where(bounded, high[active], 0)) / 2, 2 * low[active]
		)

	return probabilities
