"""Local density around samples, and the part of the layout that keeps it."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._distances.metric import Metric
from minisk._neighbors.nearest import nearest_neighbors
from minisk._neighbors.pairs import distances_between
from minisk.extra.umap._graph import Edges, neighbor_edges, symmetrized, with_self

# Added to the mean squares before their logarithm, which has no value at 0.
MIN_SQUARE = 1e-8


def embedded_radii(points: np.ndarray, n_neighbors: int, metric: Metric) -> np.ndarray:
	"""Logarithmic radii around points by the graph of their own neighbors."""
	if len(points) == 1:
		return np.log([MIN_SQUARE])

	count = min(n_neighbors, len(points)) - 1
	found = with_self(nearest_neighbors(points, count, metric))
	edges = symmetrized(neighbor_edges(*found, len(points), connectivity=1).between_samples())

	return log_radii(edges, distances_between(points, points, edges.rows, edges.columns, metric))


def log_radii(edges: Edges, distances: np.ndarray) -> np.ndarray:
	"""Logarithm of the mean square of the finite distances from each sample along its edges."""
	near = np.isfinite(distances)
	edges = edges.where(near)

	return np.log(MIN_SQUARE + _means(edges, edges.weights, distances[near] ** 2)[0])


@dataclass(frozen=True)
class DensityTerm:
	"""Correlation of the radii in the embedding with the given ones, times ``weight``."""

	edges: Edges
	radii: np.ndarray
	a: float
	b: float
	weight: float
	shift: float
	share: float

	def around(self, points: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
		"""Moves of the first points of chosen edges, by the radii with all points as here."""
		squares, weights = self._along(points, slice(None))
		means, totals = _means(self.edges, weights, squares)

		given = self.radii - self.radii.mean()
		found = np.log(MIN_SQUARE + means)
		found -= found.mean()
		spread = np.sqrt(np.mean(given**2))
		variance = np.mean(found**2) + self.shift
		slopes = np.zeros(len(points))
		if spread > 0 and variance > 0:
			slopes = given / spread - np.mean(given * found) / spread / variance * found
			slopes /= np.sqrt(variance) * (MIN_SQUARE + means) * totals

		def moves(points: np.ndarray, chosen: np.ndarray) -> np.ndarray:
			rows, columns = self.edges.rows[chosen], self.edges.columns[chosen]
			squares, weights = self._along(points, chosen)
			# How the weighted sum of squares and the sum of weights change with each square.
			falls = -self.a * self.b * squares ** (self.b - 1) * weights**2
			changes = slopes[rows] * (weights + falls * (squares - means[rows]))
			changes += slopes[columns] * (weights + falls * (squares - means[columns]))
			# Edges are drawn by their weights, on which the correlation does not depend.
			scales = self.weight * self.edges.weights.sum() / self.edges.weights[chosen]

			return (scales * changes / len(points))[:, np.newaxis] * (
				points[rows] - points[columns]
			)

		return moves

	def _along(
		self, points: np.ndarray, chosen: np.ndarray | slice
	) -> tuple[np.ndarray, np.ndarray]:
		"""Squared lengths of edges in the embedding and the weights these give them there."""
		differences = points[self.edges.rows[chosen]] - points[self.edges.columns[chosen]]
		squares = np.vecdot(differences, differences).astype(np.float64)
		squares = np.maximum(squares, np.finfo(np.float32).tiny)

		return squares, 1 / (1 + self.a * squares**self.b)


def _means(edges: Edges, weights: np.ndarray, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Weighted mean of the squares on the edges from each sample, and the sum of weights."""
	totals = np.bincount(edges.rows, weights, minlength=edges.n_columns)
	sums = np.bincount(edges.rows, weights * squares, minlength=edges.n_columns)

	return sums / np.where(totals > 0, totals, 1), totals
