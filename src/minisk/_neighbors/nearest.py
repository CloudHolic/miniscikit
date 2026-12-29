"""Search for a given number of the nearest neighbors."""

import numpy as np

from minisk._core.blocks import row_blocks
from minisk._distances.metric import Metric


def nearest_neighbors(x: np.ndarray, count: int, metric: Metric) -> tuple[np.ndarray, np.ndarray]:
	"""The ``count`` other samples nearest to each, the nearest first, and their distances."""
	prepared = metric.prepare(x)

	return _search(prepared, prepared, count, metric, among_others=True)


def nearest_among(
	x: np.ndarray, reference: np.ndarray, count: int, metric: Metric
) -> tuple[np.ndarray, np.ndarray]:
	"""The ``count`` samples of ``reference`` nearest to each of ``x``, and their distances."""
	return _search(metric.prepare(x), metric.prepare(reference), count, metric, among_others=False)


def nearest_in_table(
	distances: np.ndarray, count: int, *, among_others: bool = True
) -> tuple[np.ndarray, np.ndarray]:
	"""The ``count`` columns nearest to each row, not the row itself if ``among_others``."""
	rows, columns = _candidates(distances, distances.copy(), count, 0 if among_others else None)

	return _first(rows, columns, distances[rows, columns], count)


def _search(
	a: np.ndarray, b: np.ndarray, count: int, metric: Metric, *, among_others: bool
) -> tuple[np.ndarray, np.ndarray]:
	neighbors = np.empty((len(a), count), dtype=np.intp)
	distances = np.empty((len(a), count))

	for rows in row_blocks(len(a), len(b)):
		ranks, error = metric.ranks(a[rows], b)
		own = rows.start if among_others else None
		samples, others = _candidates(ranks - error, ranks + error, count, own)

		measured = np.empty(len(samples))
		for pairs in row_blocks(len(samples), b.shape[1]):
			measured[pairs] = metric.between(a[rows][samples[pairs]], b[others[pairs]])
		neighbors[rows], distances[rows] = _first(samples, others, measured, count)

	return neighbors, distances


def _candidates(
	low: np.ndarray, high: np.ndarray, count: int, own: int | None
) -> tuple[np.ndarray, np.ndarray]:
	"""Pairs that may be the nearest by these bounds; ``own`` is the column of row 0 itself."""
	high[np.isnan(high)] = np.inf
	if own is not None:
		# NaN comes after infinity in the order.
		high[np.arange(len(high)), np.arange(own, own + len(high))] = np.nan
	limits = np.partition(high, count - 1, axis=1)[:, count - 1]
	possible = ~(low > limits[:, np.newaxis])

	# Any of the samples that are infinitely far will do, and there may be very many.
	short = np.flatnonzero(limits == np.inf)
	possible[short] = False
	picked = np.argpartition(high[short], count - 1, axis=1)[:, :count]
	possible[short[:, np.newaxis], picked] = True

	if own is not None:
		possible[np.arange(len(high)), np.arange(own, own + len(high))] = False

	return np.nonzero(possible)


def _first(
	samples: np.ndarray, others: np.ndarray, distances: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
	order = np.lexsort((others, distances, samples))
	starts = np.flatnonzero(np.diff(samples, prepend=-1))
	picked = order[starts[:, np.newaxis] + np.arange(count)]

	return others[picked], distances[picked]
