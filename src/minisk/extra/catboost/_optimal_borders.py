"""Cuts of ordered values into buckets with the least total penalty."""

import numpy as np

TOLERANCE = 1e-12
PENALTY_OFFSET = 1e-8


def optimal_cuts(counts: np.ndarray, n_buckets: int, *, entropy: bool) -> np.ndarray:
	"""First values of all buckets but the first, from the count of each distinct value."""
	totals = np.concatenate([[0], np.cumsum(counts)])
	n_values = len(counts)
	sizes = np.arange(totals[-1] + 1, dtype=np.float64)
	logs = np.log(sizes + PENALTY_OFFSET)
	layers = _Layers(totals, sizes * logs if entropy else -logs)

	# Penalty of the first values in one bucket, then in one more bucket at each layer.
	best = np.full(n_values + 1, np.inf)
	best[1:] = layers.penalties[totals[1:]]
	starts = []
	for n_before in range(1, n_buckets - 1):
		found, best = layers.advance(best, n_before)
		starts.append(found)

	candidates = np.arange(n_buckets - 1, n_values)
	cut = candidates[layers.cost(best, candidates, np.full(len(candidates), n_values)).argmin()]
	cuts = [int(cut)]
	for found in reversed(starts):
		cuts.append(int(found[cuts[-1]]))

	return np.array(cuts[::-1], dtype=np.intp)


class _Layers:
	"""Best start of the last bucket for each number of values, one bucket more at a time."""

	def __init__(self, totals: np.ndarray, penalties: np.ndarray) -> None:
		self.totals = totals
		self.penalties = penalties
		self.n_values = len(totals) - 1

	def cost(self, best: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
		"""Penalty of the first ``stops`` values whose last bucket begins at ``starts``."""
		return best[starts] + self.penalties[self.totals[stops] - self.totals[starts]]

	def advance(self, best: np.ndarray, n_before: int) -> tuple[np.ndarray, np.ndarray]:
		"""Start of the last bucket after ``n_before`` others, and the penalty with it."""
		stops = np.arange(n_before + 1, self.n_values + 1)
		starts = self._least(best, n_before)
		costs = self.cost(best, starts, stops)

		# A tie moves on to the next start as long as no earlier step raised the penalty.
		later = np.minimum(starts + 1, stops - 1)
		tied = np.flatnonzero(
			(later > starts) & (self.cost(best, later, stops) <= costs + TOLERANCE)
		)
		if len(tied):
			tied = tied[self._last_rises(best, n_before)[starts[tied]] < stops[tied]]
		while len(tied):
			starts[tied] += 1
			costs[tied] = self.cost(best, starts[tied], stops[tied])
			tied = tied[starts[tied] + 1 < stops[tied]]
			later_costs = self.cost(best, starts[tied] + 1, stops[tied])
			tied = tied[later_costs <= costs[tied] + TOLERANCE]

		return (
			np.concatenate([np.zeros(n_before + 1, dtype=np.int64), starts]),
			np.concatenate([np.full(n_before + 1, np.inf), costs]),
		)

	def _least(self, best: np.ndarray, n_before: int) -> np.ndarray:
		"""First start of the least penalty for each stop, halving the stops still unknown."""
		# The least start never falls as the stop grows, so the known ones around bound the rest.
		n_stops = self.n_values - n_before
		known = np.empty(n_stops + 2, dtype=np.int64)
		known[0], known[-1] = n_before, self.n_values - 1

		step = 1 << n_stops.bit_length()
		while step > 1:
			half = step // 2
			at = np.arange(half, n_stops + 1, step)
			lower = known[at - half]
			upper = np.minimum(known[np.minimum(at + half, n_stops + 1)], at + n_before - 1)

			lengths = upper - lower + 1
			begins = np.concatenate([[0], np.cumsum(lengths)[:-1]])
			starts = np.arange(lengths.sum()) + np.repeat(lower - begins, lengths)
			costs = self.cost(best, starts, np.repeat(at + n_before, lengths))
			least = np.repeat(np.minimum.reduceat(costs, begins), lengths)
			close = np.flatnonzero(costs <= least + TOLERANCE)
			known[at] = starts[close[np.searchsorted(close, begins)]]
			step = half

		return known[1:-1]

	def _last_rises(self, best: np.ndarray, n_before: int) -> np.ndarray:
		"""Last stop for which a step to any start up to each one raised the penalty, 0 if none."""
		starts = np.arange(n_before, self.n_values - 1)
		lower, upper = starts + 1, np.full(len(starts), self.n_values)
		while (lower < upper).any():
			middle = (lower + upper + 1) // 2
			change = self.cost(best, starts + 1, middle) - self.cost(best, starts, middle)
			rises = change > TOLERANCE
			lower = np.where(rises, middle, lower)
			upper = np.where(rises, upper, middle - 1)

		rises_until = np.zeros(self.n_values + 1, dtype=np.int64)
		rises_until[n_before + 1 : self.n_values] = np.where(lower > starts + 1, lower, 0)

		return np.maximum.accumulate(rises_until)
