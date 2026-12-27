"""Lower bounds of the distance from a point to the samples of a node."""

from typing import Protocol

import numpy as np

from minisk._distances.metric import DifferenceMetric, Metric
from minisk._neighbors.nodes import Nodes

# Share of a distance that rounding may add to or take from it.
ROUNDING = 1e-6


class Bounds(Protocol):
	"""Bounds of every node."""

	def gaps(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
		"""Distance that every sample of each node keeps at least from the point beside it."""
		...


class Boxes:
	"""Bounds from the smallest and largest value of each feature."""

	def __init__(self, metric: DifferenceMetric, X: np.ndarray, nodes: Nodes) -> None:
		self.metric = metric
		self.lower = np.array([X[rows].min(axis=0) for rows in nodes.members()])
		self.upper = np.array([X[rows].max(axis=0) for rows in nodes.members()])

	def gaps(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
		"""Distance that every sample of each node keeps at least from the point beside it."""
		outside = np.maximum(self.lower[nodes] - points, points - self.upper[nodes])

		return self.metric.length(np.maximum(outside, 0)) * (1 - ROUNDING)


class Balls:
	"""Bounds from the distance to one sample of the node and that to the farthest from it."""

	def __init__(self, metric: Metric, X: np.ndarray, nodes: Nodes) -> None:
		self.metric = metric
		centers, radii = [], []
		for rows in nodes.members():
			samples = X[rows]
			center = np.square(samples - samples.mean(axis=0)).sum(axis=1).argmin()
			centers.append(samples[center])
			radii.append(metric.between(samples[center], samples).max())
		self.centers = np.array(centers)
		self.radii = np.array(radii)

	def gaps(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
		"""Distance that every sample of each node keeps at least from the point beside it."""
		distances = self.metric.between(points, self.centers[nodes])

		return distances * (1 - ROUNDING) - self.radii[nodes] * (1 + ROUNDING)


class NoBounds:
	"""Bounds for a distance that breaks the triangle inequality, which rule nothing out."""

	def gaps(self, points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
		"""Distance that every sample of each node keeps at least from the point beside it."""
		return np.zeros(len(nodes))
