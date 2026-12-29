"""Search for a given number of the nearest neighbors."""

import numpy as np

from minisk._core.blocks import row_blocks
from minisk._distances.metric import Metric


def nearest_neighbors(x: np.ndarray, count: int, metric: Metric) -> tuple[np.ndarray, np.ndarray]:
	"""The ``count`` other samples nearest to each, the nearest first, and their distances."""
	prepared = metric.prepare(x)
	neighbors = np.empty((len(x), count), dtype=np.intp)
	distances = np.empty((len(x), count))

	for rows in row_blocks(len(x), x.size):
		ranks, error = metric.ranks(prepared[rows], prepared)
		samples, others = _candidates(ranks - error, ranks + error, count, rows.start)
		measured = metric.between(prepared[rows][samples], prepared[others])
		neighbors[rows], distances[rows] = _first(samples, others, measured, count)

	return neighbors, distances


def nearest_in_table(distances: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
	"""The ``count`` other samples nearest to each by a square matrix, and their distances."""
	samples, others = _candidates(distances, distances.copy(), count, 0)

	return _first(samples, others, distances[samples, others], count)


def _candidates(
	low: np.ndarray, high: np.ndarray, count: int, start: int
) -> tuple[np.ndarray, np.ndarray]:
	"""Pairs that may be the nearest, given bounds on the distances of samples from ``start``."""
	own = np.arange(len(low)), np.arange(start, start + len(low))
	high[own] = np.inf
	high[np.isnan(high)] = np.inf
	limits = np.partition(high, count - 1, axis=1)[:, count - 1]

	possible = ~(low > limits[:, np.newaxis])
	possible[own] = False

	return np.nonzero(possible)


def _first(
	samples: np.ndarray, others: np.ndarray, distances: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
	order = np.lexsort((others, distances, samples))
	starts = np.flatnonzero(np.diff(samples, prepend=-1))
	picked = order[starts[:, np.newaxis] + np.arange(count)]

	return others[picked], distances[picked]
