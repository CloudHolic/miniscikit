"""Positions from which the layout starts."""

import numpy as np

from minisk._core.columns import group_sums
from minisk._distances.minkowski import Euclidean
from minisk._linalg.lanczos import top_eigenvectors
from minisk._neighbors.nearest import nearest_neighbors
from minisk._neighbors.pairs import first_linked
from minisk.extra.umap._graph import Edges

SIDE = 10.0
# Noise that parts samples at the same place, relative to the side.
NOISE = 1e-4

EIGENVECTOR_ERROR = 1e-5
MAX_LANCZOS_STEPS = 1000


def stretched(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
	"""Points moved apart if they coincide and scaled to the same range in each dimension."""
	low, ranges = points.min(axis=0), np.ptp(points, axis=0)
	scaled = SIDE * ((points - low) / np.where(ranges > 0, ranges, 1))
	if len(np.unique(scaled, axis=0)) == len(scaled):
		return scaled

	return scaled + rng.normal(scale=NOISE * SIDE, size=scaled.shape)


def spectral_start(
	edges: Edges, x: np.ndarray | None, n_components: int, rng: np.random.Generator
) -> np.ndarray:
	"""Smoothest functions on the graph, each of its parts around the mean of its samples."""
	n_samples = edges.n_columns
	roots = first_linked(edges.rows, edges.columns, n_samples)
	parts, labels = np.unique(roots, return_inverse=True)
	if len(parts) == 1:
		return _part_start(edges, n_components, rng)

	centers = _centers(x, labels, len(parts), n_components, rng)
	gaps = nearest_neighbors(centers, 1, Euclidean())[1]
	points = centers[labels]

	samples, inside = _grouped(labels), _grouped(labels[edges.rows])

	places = np.empty(n_samples, dtype=np.intp)
	for members, own, gap in zip(samples, inside, gaps, strict=True):
		places[members] = np.arange(len(members))
		rows, columns = places[edges.rows[own]], places[edges.columns[own]]
		part = Edges(rows, columns, edges.weights[own], len(members))
		points[members] += gap / 2 * _part_start(part, n_components, rng)

	return points


def start_among(
	positions: np.ndarray, neighbors: np.ndarray, distances: np.ndarray, edges: Edges
) -> np.ndarray:
	"""Mean positions of the neighbors of new samples, weighted by the edges to these."""
	n_samples = len(neighbors)
	pulls = edges.weights[:, np.newaxis] * positions[edges.columns]
	sums = group_sums(edges.rows, pulls, n_samples)
	totals = np.bincount(edges.rows, edges.weights, minlength=n_samples)[:, np.newaxis]
	start = np.divide(sums, totals, out=np.full_like(sums, np.nan), where=totals > 0)

	# A sample equal to a fitted one starts at the same place.
	rows, places = np.nonzero(distances == 0)
	start[rows] = positions[neighbors[rows, places]]

	return start


def _part_start(edges: Edges, n_components: int, rng: np.random.Generator) -> np.ndarray:
	"""Positions of linked samples, none farther than 1 from 0 in any dimension."""
	n_samples = edges.n_columns
	if n_samples <= n_components + 1:
		return rng.uniform(-1, 1, (n_samples, n_components))

	degrees = np.bincount(edges.rows, edges.weights, minlength=n_samples)
	scaled = edges.weights / np.sqrt(degrees[edges.rows] * degrees[edges.columns])

	def product(vector: np.ndarray) -> np.ndarray:
		return np.bincount(edges.rows, scaled * vector[edges.columns], minlength=n_samples)

	vectors = top_eigenvectors(
		product,
		np.sqrt(degrees / degrees.sum()),
		n_components,
		tol=EIGENVECTOR_ERROR,
		max_steps=max(MAX_LANCZOS_STEPS, n_components),
		rng=rng,
	)

	return vectors / np.abs(vectors).max() + rng.normal(scale=NOISE, size=vectors.shape)


def _centers(
	x: np.ndarray | None,
	labels: np.ndarray,
	n_parts: int,
	n_components: int,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Places of the parts by the principal components of their means, or else at random."""
	if x is None:
		return rng.uniform(-1, 1, (n_parts, n_components))

	means = group_sums(labels, x, n_parts) / np.bincount(labels)[:, np.newaxis]
	u, s, _ = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
	scores = u[:, :n_components] * s[:n_components]

	return np.pad(scores, ((0, 0), (0, n_components - scores.shape[1])))


def _grouped(labels: np.ndarray) -> list[np.ndarray]:
	"""Places of each label, which are numbered from 0 without gaps."""
	return np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels))[:-1])
