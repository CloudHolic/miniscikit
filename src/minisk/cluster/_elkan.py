"""Elkan's nearest-center search."""

import numpy as np

from minisk.metrics.pairwise import euclidean_distances


class ElkanSearch:
	"""Nearest centers of fixed samples, skipping those the triangle inequality settles."""

	def __init__(self, x: np.ndarray) -> None:
		self._x = x.astype(np.float64, copy=False)
		self._centers: np.ndarray | None = None
		self._labels = np.zeros(len(x), dtype=np.intp)
		self._upper = np.zeros(len(x))
		self._lower = np.zeros((len(x), 0))

	def __call__(self, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Nearest center of each sample and the squared distance to it."""
		centers = centers.astype(np.float64)
		previous = self._centers
		self._centers = centers

		if previous is None:
			rows = np.arange(len(self._x))
			self._lower = np.zeros((len(self._x), len(centers)))
		else:
			self._follow(np.sqrt(((centers - previous) ** 2).sum(axis=1)))
			rows = self._unsettled_rows(centers)

		if len(rows):
			distances = euclidean_distances(self._x[rows], centers)
			self._lower[rows] = distances
			self._labels[rows] = distances.argmin(axis=1)

		squared = self._squared_distances(np.arange(len(self._x)), centers)
		self._upper = np.sqrt(squared)

		return self._labels.copy(), squared

	def _follow(self, movement: np.ndarray) -> None:
		self._upper += movement[self._labels]
		self._lower -= movement
		np.maximum(self._lower, 0, out=self._lower)

	def _unsettled_rows(self, centers: np.ndarray) -> np.ndarray:
		# A center at least twice as far from the current one as the sample cannot be nearer.
		half = euclidean_distances(centers) / 2
		np.fill_diagonal(half, np.inf)

		rows = np.flatnonzero(self._upper > half.min(axis=1)[self._labels])
		rows = rows[self._may_move(rows, half)]

		exact = np.sqrt(self._squared_distances(rows, centers))
		self._upper[rows] = exact
		self._lower[rows, self._labels[rows]] = exact

		return rows[self._may_move(rows, half)]

	def _may_move(self, rows: np.ndarray, half: np.ndarray) -> np.ndarray:
		upper = self._upper[rows, np.newaxis]
		open_ = (upper > self._lower[rows]) & (upper > half[self._labels[rows]])

		return open_.any(axis=1)

	def _squared_distances(self, rows: np.ndarray, centers: np.ndarray) -> np.ndarray:
		offsets = self._x[rows] - centers[self._labels[rows]]

		return np.einsum("ij,ij->i", offsets, offsets)
