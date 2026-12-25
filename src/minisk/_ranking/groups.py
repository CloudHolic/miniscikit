"""Rows in groups, each of which is ranked on its own."""

import numpy as np


class Groups:
	"""Group of each row, with sorting and sums inside the groups."""

	def __init__(self, codes: np.ndarray) -> None:
		# Groups are numbered from 0 without gaps, though their rows need not be neighbors.
		self.codes = codes
		self.sizes = np.bincount(codes)
		self.starts = np.cumsum(self.sizes) - self.sizes

	def __len__(self) -> int:
		return len(self.sizes)

	def rows(self, chosen: np.ndarray | slice) -> Groups:
		"""Groups of the ``chosen`` rows alone, without the groups that lose all of theirs."""
		return Groups(np.unique(self.codes[chosen], return_inverse=True)[1])

	def order(self, scores: np.ndarray) -> np.ndarray:
		"""Rows of each group in turn, from the highest score and with ties in their order."""
		return np.lexsort((-scores, self.codes))

	def places(self, order: np.ndarray) -> np.ndarray:
		"""Place of each row in its group, from 0, when the rows are in this ``order``."""
		places = np.empty(len(order), dtype=np.intp)
		places[order] = np.arange(len(order)) - np.repeat(self.starts, self.sizes)

		return places

	def sums(self, values: np.ndarray) -> np.ndarray:
		"""Sum of the ``values`` of the rows of each group."""
		return np.bincount(self.codes, values, minlength=len(self))

	def running_sums(self, values: np.ndarray, order: np.ndarray) -> np.ndarray:
		"""Sum for each row over the rows of its group up to itself in the ``order``."""
		sums = np.concatenate([[0.0], np.cumsum(values[order])])
		running = np.empty(len(order))
		running[order] = sums[1:]

		return running - sums[self.starts][self.codes]

	def varying(self, values: np.ndarray) -> np.ndarray:
		"""Whether the rows of each group have more than one value."""
		first = np.unique(self.codes, return_index=True)[1]

		return self.sums(values != values[first][self.codes]) > 0
