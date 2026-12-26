"""Pairs of rows of one group whose labels tell which should rank higher."""

from dataclasses import dataclass

import numpy as np

from minisk._ranking.groups import Groups


@dataclass(frozen=True)
class Pairs:
	"""Row with the higher label and row with the lower label of each pair."""

	winners: np.ndarray
	losers: np.ndarray

	def __len__(self) -> int:
		return len(self.winners)

	def gaps(self, scores: np.ndarray) -> np.ndarray:
		"""Score of the winner of each pair above that of the loser."""
		return scores[self.winners] - scores[self.losers]

	def by_place(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Row of each pair that comes first, and the one that comes after it."""
		loses_ahead = self.gaps(places) > 0

		return (
			np.where(loses_ahead, self.losers, self.winners),
			np.where(loses_ahead, self.winners, self.losers),
		)


@dataclass(frozen=True)
class WeightedPairs(Pairs):
	"""Pairs that do not all count alike."""

	weights: np.ndarray

	def merged(self, n_rows: int) -> WeightedPairs:
		"""The pairs without repeated ones, whose weights are added up."""
		places, numbers = np.unique(self.winners * n_rows + self.losers, return_inverse=True)

		return WeightedPairs(*np.divmod(places, n_rows), np.bincount(numbers, self.weights))

	def rows(self, chosen: np.ndarray | slice, n_rows: int) -> WeightedPairs:
		"""Pairs of the ``chosen`` ones of the rows, numbered by their places among them."""
		kept = np.arange(n_rows)[chosen]
		places = np.full(n_rows, -1)
		places[kept] = np.arange(len(kept))
		winners, losers = places[self.winners], places[self.losers]
		inside = (winners >= 0) & (losers >= 0)

		return WeightedPairs(winners[inside], losers[inside], self.weights[inside])


def top_pairs(
	groups: Groups, labels: np.ndarray, order: np.ndarray, top: float, reach: float = np.inf
) -> Pairs:
	"""Pairs of each of the first ``top`` rows of each group with the ``reach`` rows after it."""
	places = np.arange(len(order)) - np.repeat(groups.starts, groups.sizes)
	ahead = np.flatnonzero(places < top)
	n_after = np.repeat(groups.sizes, groups.sizes)[ahead] - places[ahead] - 1
	n_after = np.minimum(n_after, reach).astype(np.intp)
	steps = np.arange(n_after.sum()) - np.repeat(np.cumsum(n_after) - n_after, n_after)
	ahead = np.repeat(ahead, n_after)

	return _by_label(labels, order[ahead], order[ahead + 1 + steps])


def random_pairs(
	groups: Groups, labels: np.ndarray, n_draws: int, rng: np.random.Generator
) -> Pairs:
	"""Pairs of each row with ``n_draws`` random rows of its group that have other labels."""
	order = groups.order(labels)
	codes, ranked = groups.codes[order], labels[order]
	changes = np.flatnonzero((np.diff(codes) != 0) | (np.diff(ranked) != 0)) + 1
	starts = np.concatenate([[0], changes])
	sizes = np.diff(starts, append=len(order))
	starts, sizes = np.repeat(starts, sizes), np.repeat(sizes, sizes)

	# The rows with equal labels are neighbors in the order, so a draw only has to skip them.
	n_others = groups.sizes[codes] - sizes
	drawing = np.repeat(np.flatnonzero(n_others), n_draws)
	drawn = groups.starts[codes[drawing]] + rng.integers(0, n_others[drawing])
	drawn += np.where(drawn >= starts[drawing], sizes[drawing], 0)

	return _by_label(labels, order[drawing], order[drawn])


def _by_label(labels: np.ndarray, first: np.ndarray, second: np.ndarray) -> Pairs:
	"""Pairs of the ``first`` and ``second`` rows, without those that have equal labels."""
	differ = labels[first] != labels[second]
	first, second = first[differ], second[differ]
	wins = labels[first] > labels[second]

	return Pairs(np.where(wins, first, second), np.where(wins, second, first))
