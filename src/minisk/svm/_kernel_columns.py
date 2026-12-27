"""Columns of the kernel matrix, kept for the next time they are needed."""

from collections import OrderedDict
from typing import Self

import numpy as np

from minisk.svm._kernel_tables import KernelTable


class KernelColumns:
	"""Columns of a kernel table, the last used of which stay in ``cache_size`` megabytes."""

	def __init__(self, table: KernelTable, cache_size: float) -> None:
		self.table = table
		self.diagonal = table.diagonal()
		self._cache_size = cache_size
		self._capacity = max(2, int(cache_size * 2**20 / (len(table) * self.diagonal.itemsize)))
		self._kept: OrderedDict[int, np.ndarray] = OrderedDict()

	def column(self, i: int) -> np.ndarray:
		"""Kernel of each sample with one of them."""
		if i in self._kept:
			self._kept.move_to_end(i)
			return self._kept[i]

		if len(self._kept) == self._capacity:
			self._kept.popitem(last=False)
		self._kept[i] = self.table.column(i)

		return self._kept[i]

	def take(self, rows: np.ndarray) -> Self:
		"""Columns of some of the samples, which start with those kept here."""
		taken = type(self)(self.table.take(rows), self._cache_size)
		positions = {row: position for position, row in enumerate(rows.tolist())}
		for i, column in self._kept.items():
			if i in positions:
				taken._kept[positions[i]] = column[rows]

		return taken
