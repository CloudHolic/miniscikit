"""Readers who go down the ranking of each group until a row satisfies them."""

import numpy as np

from minisk._ranking.groups import Groups


class Cascade:
	"""Chance that a reader gets to each row, given the chance to go on from each to the next."""

	def __init__(self, groups: Groups, goes_on: np.ndarray, order: np.ndarray) -> None:
		self.groups = groups
		self.goes_on = goes_on
		self.order = order
		self.reaches = groups.products_before(goes_on, order)
		# Nobody goes on from the first row with a chance of 0, unless that row is left out.
		stops = (goes_on == 0) & (self.reaches > 0)
		self._past_stops = groups.products_before(np.where(stops, 1.0, goes_on), order)

	def without(self, left_out: np.ndarray, rows: np.ndarray) -> np.ndarray:
		"""Chance to get to each of the ``rows`` were the row ``left_out`` before it not there."""
		return self._over(left_out, self.reaches[rows], self._past_stops[rows])

	def between(self, values: np.ndarray, left_out: np.ndarray, rows: np.ndarray) -> np.ndarray:
		"""Sum of the ``values`` that are met after the row ``left_out`` and before ``rows``."""
		reached, past = (
			self.groups.sums_between(values * chances, self.order, left_out, rows)
			for chances in (self.reaches, self._past_stops)
		)

		return self._over(left_out, reached, past)

	def _over(self, left_out: np.ndarray, reached: np.ndarray, past: np.ndarray) -> np.ndarray:
		chances = self.goes_on[left_out]

		return np.divide(reached, chances, out=past.copy(), where=chances > 0)
