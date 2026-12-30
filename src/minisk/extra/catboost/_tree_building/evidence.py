"""Sums of the gradients of the drawn rows that questions are scored by."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from minisk._ranking.pairs import WeightedPairs
from minisk.extra.catboost._sampling import RowSampler
from minisk.extra.catboost._tree_building.folds import Fold


@dataclass(frozen=True)
class RowStatistics:
	"""Weighted gradients of some rows followed by their weights, one column each."""

	rows: np.ndarray
	values: np.ndarray


class RowEvidence(NamedTuple):
	"""Rows whose averages are found, those by which they are judged, and the regularization."""

	averaged: RowStatistics
	judged: RowStatistics
	l2: float


class PairEvidence(NamedTuple):
	"""Gradients of all the rows, and the pairs that were drawn."""

	gradients: RowStatistics
	pairs: WeightedPairs


class PairTreeEvidence:
	"""Evidence for the questions of one tree of a loss that is judged by its pairs."""

	def __init__(
		self,
		gradients: np.ndarray,
		pairs: WeightedPairs,
		sampler: RowSampler,
		*,
		draws_by_level: bool,
	) -> None:
		self.gradients = RowStatistics(np.arange(len(gradients)), gradients)
		self.pairs = pairs
		self.sampler = sampler
		self.draws_by_level = draws_by_level
		self._drawn = pairs

	def at(self, level: int) -> list[PairEvidence]:
		"""Evidence at this ``level`` of the tree."""
		if not level or self.draws_by_level:
			weights = self.pairs.weights * self.sampler.draw_pairs(self.pairs)
			self._drawn = WeightedPairs(self.pairs.winners, self.pairs.losers, weights)

		return [PairEvidence(self.gradients, self._drawn)]


class TreeEvidence:
	"""Evidence for the questions of one tree, from the gradients of each segment of a fold."""

	def __init__(
		self,
		fold: Fold,
		gradients: list[np.ndarray],
		weights: list[np.ndarray],
		l2_leaf_reg: float,
		sampler: RowSampler,
		*,
		draws_by_level: bool,
	) -> None:
		self.fold = fold
		self.gradients = gradients
		self.weights = weights
		self.l2_leaf_reg = l2_leaf_reg
		self.sampler = sampler
		self.draws_by_level = draws_by_level
		self.own = own_gradients(fold, gradients)
		self._drawn: dict[int, list[RowEvidence]] = {}
		self._places: dict[int, np.ndarray] = {}

	def at(self, level: int) -> list[RowEvidence]:
		"""Evidence of each segment at this ``level`` of the tree, or none if no row was drawn."""
		draw = self._draw(level)
		if draw not in self._drawn:
			multipliers = self.sampler.draw(self.own)
			self._drawn[draw] = self._evidences(multipliers) if multipliers.any() else []

		return self._drawn[draw]

	def within(self, level: int, rows: np.ndarray) -> RowEvidence:
		"""Evidence at this ``level`` of the drawn ones among the ``rows``, for a single segment."""
		draw = self._draw(level)
		if draw not in self._places:
			places = np.full(len(self.own), -1)
			for statistics, _, _ in self.at(level):
				places[statistics.rows] = np.arange(len(statistics.rows))
			self._places[draw] = places

		found = self._places[draw][rows]
		drawn = found >= 0
		l2 = self.l2_leaf_reg * float(self.fold.segments[0].targets.weights.mean())
		if not drawn.any():
			nothing = RowStatistics(rows[:0], np.zeros((0, self.own.shape[1] + 1)))
			return RowEvidence(nothing, nothing, l2)

		values = self.at(level)[0].averaged.values[found[drawn]]
		statistics = RowStatistics(rows[drawn], values)

		return RowEvidence(statistics, statistics, l2)

	def _draw(self, level: int) -> int:
		return level if self.draws_by_level else 0

	def _evidences(self, multipliers: np.ndarray) -> list[RowEvidence]:
		evidences = []

		for segment, gradients, weights in zip(
			self.fold.segments, self.gradients, self.weights, strict=True
		):
			# A single group of all the rows leaves none to judge the questions.
			if segment.judged_from == len(segment.rows):
				continue

			statistics = np.column_stack([gradients, weights])
			factors = multipliers[segment.rows]
			drawn = factors > 0
			l2 = self.l2_leaf_reg * float(segment.targets.weights[: segment.body].mean())

			judging = drawn.copy()
			judging[: segment.judged_from] = False
			judged = RowStatistics(
				segment.rows[judging], statistics[judging] * factors[judging, np.newaxis]
			)
			if not segment.judged_from:
				evidences.append(RowEvidence(judged, judged, l2))
				continue

			# Rows drawn for the averages count once, however large their multipliers are.
			averaging = drawn.copy()
			averaging[segment.body :] = False
			averaged = RowStatistics(segment.rows[averaging], statistics[averaging])
			evidences.append(RowEvidence(averaged, judged, l2))

		return evidences


def own_gradients(fold: Fold, gradients: list[np.ndarray]) -> np.ndarray:
	"""Gradients of each row in the segment that it judges, or in the first one."""
	own = np.empty((len(fold.ordered_ctrs.order), gradients[0].shape[1]))
	for index, (segment, values) in enumerate(zip(fold.segments, gradients, strict=True)):
		start = segment.judged_from if index else 0
		own[segment.rows[start:]] = values[start:]

	return own
