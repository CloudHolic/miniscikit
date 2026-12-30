"""Boundaries of the bins that the histogram methods put the values of each feature in."""

import numpy as np

SENTINEL_GAP = np.float32(1e-5)


class Bins:
	"""Bins of each feature, with each sample's bin and the threshold after each bin."""

	def __init__(
		self, x: np.ndarray, weights: np.ndarray, max_bin: int, n_categories: np.ndarray
	) -> None:
		self.thresholds: list[np.ndarray] = []
		codes = []

		# A value goes left of a cut below it, so the trees store the float32 just below the cut.
		for column, count in zip(x.T, n_categories, strict=True):
			missing = np.isnan(column)
			if count:
				self.thresholds.append(np.full(count, -np.inf))
				codes.append(np.where(missing, count, np.nan_to_num(column)).astype(np.intp))
				continue

			cut = _cuts(column, weights, max_bin)
			self.thresholds.append(np.nextafter(cut, np.float32(-np.inf)).astype(np.float64))
			codes.append(np.where(missing, len(cut), np.searchsorted(cut[:-1], column, "right")))

		self.codes = np.column_stack(codes) if codes else np.zeros((len(x), 0), dtype=np.intp)


def _cuts(values: np.ndarray, weights: np.ndarray, max_bin: int) -> np.ndarray:
	"""Cuts between the bins of ``values``, ending with one above all of them."""
	present = ~np.isnan(values) & (weights > 0)
	distinct, codes = np.unique(values[present], return_inverse=True)
	largest = distinct[-1] if len(distinct) else np.float32(0)
	above = largest + (np.abs(largest) + SENTINEL_GAP)

	if len(distinct) <= max_bin:
		inner = distinct[1:]
	else:
		inner = distinct[_weighted_ranks(np.bincount(codes, weights[present]), max_bin)]

	return np.append(inner, above).astype(np.float32)


def _weighted_ranks(weights: np.ndarray, max_bin: int) -> np.ndarray:
	"""Ranks of the cuts at each multiple of ``1 / max_bin`` of the weight, moving past repeats."""
	cumulative = np.cumsum(weights)
	steps = np.arange(1, max_bin)
	ranks = np.searchsorted(cumulative, steps * cumulative[-1] / max_bin, "left")

	# Each cut takes the rank that the weight asks for or, if taken, the next one after the last.
	ranks = steps + np.maximum.accumulate(np.maximum(ranks - steps, 0))

	return ranks[ranks < len(weights)]
