"""Weighted graph of the neighbors of each sample."""

from dataclasses import dataclass

import numpy as np

# Largest error of the sum of the weights from a sample, and the steps to get there.
SUM_ERROR = 1e-5
MAX_STEPS = 64
# Smallest width of the weights relative to the mean distance.
MIN_WIDTH = 1e-3


@dataclass(frozen=True)
class Edges:
	"""Positive weights from the samples in ``rows`` to those in ``columns``."""

	rows: np.ndarray
	columns: np.ndarray
	weights: np.ndarray
	n_columns: int

	def where(self, chosen: np.ndarray) -> Edges:
		"""The edges for which ``chosen`` is true."""
		return Edges(self.rows[chosen], self.columns[chosen], self.weights[chosen], self.n_columns)

	def reweighted(self, weights: np.ndarray) -> Edges:
		"""The same edges with other weights, without those of weight 0."""
		return Edges(self.rows, self.columns, weights, self.n_columns).where(weights > 0)

	def among(self, samples: np.ndarray) -> Edges:
		"""The edges between these samples, numbered by their places in ``samples``."""
		places = np.full(self.n_columns, -1)
		places[samples] = np.arange(len(samples))
		rows, columns = places[self.rows], places[self.columns]

		return Edges(rows, columns, self.weights, len(samples)).where((rows >= 0) & (columns >= 0))

	def between_samples(self) -> Edges:
		"""The edges that do not lead from a sample to itself."""
		return self.where(self.rows != self.columns)

	def without_faint(self, n_epochs: int) -> Edges:
		"""The edges strong enough to be drawn at least once in ``n_epochs``."""
		return self.where(self.weights >= self.weights.max(initial=0) / n_epochs)


def with_self(found: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
	"""Neighbors and distances with each sample as the first of its own neighbors."""
	neighbors, distances = found
	own = np.arange(len(neighbors))

	return np.column_stack([own, neighbors]), np.column_stack([np.zeros(len(own)), distances])


def neighbor_edges(
	neighbors: np.ndarray, distances: np.ndarray, n_columns: int, *, connectivity: float
) -> Edges:
	"""Edges to neighbors in order of distance, those infinitely far left out."""
	near = np.isfinite(distances)
	offsets = _offsets(distances, near, connectivity)
	widths = _widths(distances, near, offsets)

	beyond = np.where(near, distances, 0) - offsets[:, np.newaxis]
	weights = np.exp(-np.maximum(beyond, 0) / widths[:, np.newaxis])
	rows = np.repeat(np.arange(len(neighbors)), neighbors.shape[1])

	return Edges(rows, neighbors.ravel(), weights.ravel(), n_columns).where(near.ravel())


def symmetrized(edges: Edges, mix: float = 1.0) -> Edges:
	"""Edges in both directions, between the union (1) and the intersection (0) of the two."""
	reverse = Edges(edges.columns, edges.rows, edges.weights, edges.n_columns)
	both, forward, backward = aligned(edges, reverse)
	products = forward * backward

	return both.reweighted(mix * (forward + backward - products) + (1 - mix) * products)


def aligned(first: Edges, second: Edges) -> tuple[Edges, np.ndarray, np.ndarray]:
	"""Edges in either graph, and the weights in each, 0 where it has no such edge."""
	n = first.n_columns
	keys = np.concatenate([edges.rows * n + edges.columns for edges in (first, second)])
	found, places = np.unique(keys, return_inverse=True)
	weights = np.zeros((2, len(found)))
	weights[0, places[: len(first.rows)]] = first.weights
	weights[1, places[len(first.rows) :]] = second.weights

	return Edges(*np.divmod(found, n), np.ones(len(found)), n), weights[0], weights[1]


def _offsets(distances: np.ndarray, near: np.ndarray, connectivity: float) -> np.ndarray:
	"""Distances up to which neighbors have weight 1, between two of them if fractional."""
	apart = near & (distances > 0)
	counts = apart.sum(axis=1)
	# With 0 in front, the distance numbered i is that to the neighbor numbered i from 1.
	ordered = np.sort(np.where(apart, distances, np.inf), axis=1)
	ordered = np.column_stack([np.zeros(len(distances)), ordered])

	places = np.minimum(connectivity, counts)
	below = np.floor(places).astype(np.intp)
	above = np.minimum(below + 1, counts)
	rows = np.arange(len(distances))
	low, high = ordered[rows, below], ordered[rows, above]

	return low + (places - below) * (high - low)


def _widths(distances: np.ndarray, near: np.ndarray, offsets: np.ndarray) -> np.ndarray:
	"""Widths with which the weights after the first of each row sum to log2 of their number."""
	known = np.where(near, distances, 0)
	means = known.sum(axis=1) / np.maximum(near.sum(axis=1), 1)
	overall = known.sum() / max(near.sum(), 1)
	# A unit close to the distances makes the search independent of their scale.
	units = np.where(means > 0, means, 1.0)

	beyond = np.maximum(known[:, 1:] - offsets[:, np.newaxis], 0) / units[:, np.newaxis]
	target = np.log2(distances.shape[1])
	low, high = np.zeros(len(distances)), np.full(len(distances), np.inf)
	widths = np.ones(len(distances))

	for _ in range(MAX_STEPS):
		sums = (np.exp(-beyond / widths[:, np.newaxis]) * near[:, 1:]).sum(axis=1)
		going = np.abs(sums - target) >= SUM_ERROR
		if not going.any():
			break

		wide = sums > target
		high = np.where(going & wide, widths, high)
		low = np.where(going & ~wide, widths, low)
		tried = np.where(np.isinf(high), 2 * widths, (low + high) / 2)
		widths = np.where(going, tried, widths)

	return np.maximum(widths * units, MIN_WIDTH * np.where(offsets > 0, means, overall)).clip(
		min=np.finfo(np.float64).tiny
	)
