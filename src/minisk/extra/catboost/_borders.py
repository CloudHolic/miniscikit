"""Borders that cut the values of a feature into bins."""

import math

import numpy as np

from minisk.extra.catboost._optimal_borders import PENALTY_OFFSET, optimal_cuts

BORDER_TYPES = (
	"Median",
	"GreedyLogSum",
	"UniformAndQuantiles",
	"MinEntropy",
	"MaxLogSum",
	"Uniform",
)


def select_borders(values: np.ndarray, n_borders: int, kind: str) -> np.ndarray:
	"""At most ``n_borders`` ascending borders of the ``values``, which hold no NaN."""
	ordered = np.sort(values.astype(np.float32)) + np.float32(0)
	if not len(ordered) or ordered[0] == ordered[-1]:
		return np.zeros(0, dtype=np.float32)

	# Values that cancel out or overflow give borders that no value is told apart by.
	with np.errstate(over="ignore", invalid="ignore"):
		match kind:
			case "GreedyLogSum":
				cuts = _greedy_cuts(ordered, n_borders)
				borders = _rounded_once(ordered[cuts - 1], ordered[cuts])
			case "Median":
				borders = _quantiles(ordered, n_borders)
			case "Uniform":
				borders = _uniform(ordered, n_borders)
			case "UniformAndQuantiles":
				borders = _uniform_and_quantiles(ordered, n_borders)
			case _:
				borders = _optimal(ordered, n_borders, kind)

	return np.unique(borders[~np.isnan(borders)])


def _rounded_once(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
	"""Middle of each pair in single precision, whose sum is rounded only once."""
	half = np.float32(0.5) * lower

	return (0.5 * upper.astype(np.float64) + half).astype(np.float32)


def _middles(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
	return (lower + upper) / np.float32(2)


def _separating(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
	"""Middle of each pair, lowered where it rounds up to the upper value."""
	middles = _middles(lower, upper)

	return np.where(middles == upper, lower, middles)


def _quantiles(ordered: np.ndarray, n_borders: int) -> np.ndarray:
	positions = np.arange(1, n_borders + 1) * len(ordered) // (n_borders + 1)
	cuts = np.unique(np.searchsorted(ordered, ordered[positions]))
	cuts = cuts[cuts > 0]

	return _separating(ordered[cuts - 1], ordered[cuts])


def _uniform(ordered: np.ndarray, n_borders: int) -> np.ndarray:
	# The order of these operations in single precision settles the last bit.
	steps = np.arange(1, n_borders + 1, dtype=np.float32) * (ordered[-1] - ordered[0])

	return ordered[0] + steps / np.float32(n_borders + 1)


def _uniform_and_quantiles(ordered: np.ndarray, n_borders: int) -> np.ndarray:
	half = n_borders // 2
	places = _uniform(ordered, half)
	cuts = np.where(np.isnan(places), 0, np.searchsorted(ordered, places))
	inside = cuts[(cuts > 0) & (cuts < len(ordered))]
	found = [
		_quantiles(ordered, n_borders - half),
		_separating(ordered[inside - 1], ordered[inside]),
	]
	if (cuts == 0).any():
		lowest = ordered[:1]
		found.append(lowest / np.float32(2) if lowest[0] > 0 else lowest * np.float32(2))

	return np.concatenate(found)


def _optimal(ordered: np.ndarray, n_borders: int, kind: str) -> np.ndarray:
	distinct, counts = np.unique(ordered, return_counts=True)
	if len(distinct) <= n_borders + 1:
		cuts = np.arange(1, len(distinct))
	else:
		cuts = optimal_cuts(counts, n_borders + 1, entropy=kind == "MinEntropy")

	return _middles(distinct[cuts - 1], distinct[cuts])


def _greedy_cuts(ordered: np.ndarray, n_borders: int) -> np.ndarray:
	"""Positions that halve the buckets in turn, first where the penalty falls the most."""
	heap = [_bucket(ordered, 0, len(ordered))]
	cuts: list[int] = []

	while heap and len(cuts) < n_borders and heap[0][0] > -math.inf:
		_, start, stop, cut = _pop(heap)
		cuts.append(cut)
		_push(heap, _bucket(ordered, start, cut))
		_push(heap, _bucket(ordered, cut, stop))

	return np.array(cuts, dtype=np.intp)


type _Bucket = tuple[float, int, int, int]


def _bucket(ordered: np.ndarray, start: int, stop: int) -> _Bucket:
	"""Gain of the better cut beside the middle value of a bucket, its ends and the cut."""
	middle = ordered[start + (stop - start) // 2]
	lower = max(int(np.searchsorted(ordered, middle, "left")), start)
	upper = min(int(np.searchsorted(ordered, middle, "right")), stop)

	def gain(cut: int) -> float:
		if cut in (start, stop):
			return -math.inf

		return _penalty(stop - start) - (_penalty(cut - start) + _penalty(stop - cut))

	below, above = gain(lower), gain(upper)

	return (below, start, stop, lower) if below >= above else (above, start, stop, upper)


def _penalty(count: int) -> float:
	return -math.log(count + PENALTY_OFFSET)


# Buckets of the same size tie, and which comes first changes the borders. ``heapq`` prefers the
# right of two equal children, where the left one is needed.
def _push(heap: list[_Bucket], bucket: _Bucket) -> None:
	heap.append(bucket)
	index = len(heap) - 1
	while index and heap[(index - 1) // 2][0] < bucket[0]:
		heap[index] = heap[(index - 1) // 2]
		index = (index - 1) // 2
	heap[index] = bucket


def _pop(heap: list[_Bucket]) -> _Bucket:
	last = heap.pop()
	if not heap:
		return last

	top, index = heap[0], 0
	while (child := 2 * index + 1) < len(heap):
		if child + 1 < len(heap) and heap[child][0] < heap[child + 1][0]:
			child += 1
		if heap[child][0] < last[0]:
			break
		heap[index] = heap[child]
		index = child
	heap[index] = last

	return top
