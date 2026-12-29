"""Divergence of the probabilities of pairs in a map from those among the samples."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from itertools import pairwise

import numpy as np

from minisk._core.blocks import row_blocks
from minisk.manifold._affinities import NeighborAffinities
from minisk.manifold._cells import GROUP_SIZE, Cells

# Pairs taken at a time, few enough to stay in the cache.
PAIRS = 2**15


class Divergence(ABC):
	"""Kullback-Leibler divergence whose map has the pairs of a Student's t-distribution."""

	def __init__(self, values: np.ndarray) -> None:
		positive = values[values > 0].astype(np.float64)
		self.negative_entropy = float(np.sum(positive * np.log(positive)))

	def gradient(self, points: np.ndarray, exaggeration: float) -> np.ndarray:
		"""Gradient over the points after the probabilities are multiplied by ``exaggeration``."""
		degrees = _degrees(points)
		attraction, repulsion, total = self._forces(points, degrees)

		return 2 * (degrees + 1) / degrees * (exaggeration * attraction - repulsion / total)

	def value(self, points: np.ndarray) -> float:
		"""Divergence at the points."""
		degrees = _degrees(points)
		_, _, total = self._forces(points, degrees)
		stretch = (degrees + 1) / 2 * self._mean_log_stretch(points, degrees)

		return float(self.negative_entropy + stretch + np.log(total))

	@abstractmethod
	def _forces(self, points: np.ndarray, degrees: int) -> tuple[np.ndarray, np.ndarray, float]:
		"""Attraction and repulsion of each point, and the sum of the similarities of all pairs."""

	@abstractmethod
	def _mean_log_stretch(self, points: np.ndarray, degrees: int) -> float:
		"""Mean of the log of 1 + squared distance / degrees under the probabilities."""


class ExactDivergence(Divergence):
	"""Divergence that compares all pairs of points."""

	def __init__(self, affinities: np.ndarray) -> None:
		super().__init__(affinities)
		self.affinities = affinities

	def _forces(self, points: np.ndarray, degrees: int) -> tuple[np.ndarray, np.ndarray, float]:
		axes = np.ascontiguousarray(points.T)
		attraction, repulsion = np.empty_like(points), np.empty_like(points)
		total = 0.0

		for rows in row_blocks(len(points), len(points), PAIRS):
			differences = axes[:, rows, np.newaxis] - axes[:, np.newaxis]
			shrinkage = _shrinkage(differences, degrees)
			similarities = _similarities(shrinkage, degrees)
			total += _total(similarities)
			attraction[rows] = np.einsum(
				"aij,ij->ia", differences, self.affinities[rows] * shrinkage
			)
			repulsion[rows] = np.einsum("aij,ij->ia", differences, similarities * shrinkage)

		return attraction, repulsion, total - len(points)

	def _mean_log_stretch(self, points: np.ndarray, degrees: int) -> float:
		axes = np.ascontiguousarray(points.T)
		total = 0.0
		for rows in row_blocks(len(points), len(points), PAIRS):
			stretch = _stretch(axes[:, rows, np.newaxis] - axes[:, np.newaxis], degrees)
			total += _total(self.affinities[rows] * np.log(stretch))

		return total


class BarnesHutDivergence(Divergence):
	"""Divergence that takes distant points together and only neighbors as likely pairs."""

	def __init__(self, affinities: NeighborAffinities, angle: float) -> None:
		super().__init__(affinities.values)
		self.affinities = affinities
		self.angle = angle
		starts = affinities.starts
		self.samples = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
		self.edges = np.unique(
			np.append(np.searchsorted(starts, np.arange(0, starts[-1], PAIRS)), len(starts) - 1)
		)

	def _forces(self, points: np.ndarray, degrees: int) -> tuple[np.ndarray, np.ndarray, float]:
		return self._attraction(points, degrees), *self._repulsion(points, degrees)

	def _attraction(self, points: np.ndarray, degrees: int) -> np.ndarray:
		starts, values = self.affinities.starts, self.affinities.values
		attraction = np.empty_like(points)
		for rows, pairs, differences in self._neighbor_differences(points):
			differences *= values[pairs] * _shrinkage(differences, degrees)
			attraction[rows] = np.add.reduceat(differences, starts[rows] - pairs.start, axis=1).T

		return attraction

	def _repulsion(self, points: np.ndarray, degrees: int) -> tuple[np.ndarray, float]:
		cells = Cells(points)
		edges, seen = cells.views(self.angle)
		axes = np.ascontiguousarray(cells.points.T)
		centers = np.ascontiguousarray(cells.centers[seen].T.astype(points.dtype))
		counts = cells.counts[seen].astype(points.dtype)
		repulsion = np.empty_like(points)
		total = 0.0

		for group in range(len(edges) - 1):
			rows = slice(group * GROUP_SIZE, (group + 1) * GROUP_SIZE)
			visible = slice(edges[group], edges[group + 1])
			differences = axes[:, rows, np.newaxis] - centers[:, np.newaxis, visible]
			shrinkage = _shrinkage(differences, degrees)
			pushes = counts[visible] * _similarities(shrinkage, degrees)
			total += _total(pushes)
			pushes *= shrinkage
			repulsion[cells.order[rows]] = np.einsum("aij,ij->ia", differences, pushes)

		return repulsion, total - len(points)

	def _mean_log_stretch(self, points: np.ndarray, degrees: int) -> float:
		return sum(
			_total(self.affinities.values[pairs] * np.log(_stretch(differences, degrees)))
			for _, pairs, differences in self._neighbor_differences(points)
		)

	def _neighbor_differences(
		self, points: np.ndarray
	) -> Iterator[tuple[slice, slice, np.ndarray]]:
		starts, neighbors = self.affinities.starts, self.affinities.neighbors
		axes = np.ascontiguousarray(points.T)
		for first, last in pairwise(self.edges):
			pairs = slice(starts[first], starts[last])
			differences = axes.take(self.samples[pairs], axis=1)
			differences -= axes.take(neighbors[pairs], axis=1)
			yield slice(first, last), pairs, differences


def _degrees(points: np.ndarray) -> int:
	return max(points.shape[1] - 1, 1)


def _stretch(differences: np.ndarray, degrees: int) -> np.ndarray:
	"""1 + squared distance / degrees, for differences whose first axis is that of the space."""
	stretch = np.einsum("a...,a...->...", differences, differences)
	stretch /= degrees
	stretch += 1

	return stretch


def _shrinkage(differences: np.ndarray, degrees: int) -> np.ndarray:
	stretch = _stretch(differences, degrees)

	return np.reciprocal(stretch, out=stretch)


def _similarities(shrinkage: np.ndarray, degrees: int) -> np.ndarray:
	return shrinkage if degrees == 1 else shrinkage ** ((degrees + 1) / 2)


def _total(values: np.ndarray) -> float:
	"""Sum in float64, from which the similarity of each point to itself can be taken away."""
	return float(values.sum(dtype=np.float64))
