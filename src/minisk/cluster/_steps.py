"""Steps shared by the k-means iterations."""

from typing import NamedTuple

import numpy as np

from minisk.metrics.pairwise import euclidean_distances


class Clustering(NamedTuple):
	"""The centers found by one run, with the labels, inertia and iterations they came with."""

	centers: np.ndarray
	labels: np.ndarray
	inertia: float
	n_iter: int


def assign(X: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Nearest center of each sample and the squared distance to it."""
	distances = euclidean_distances(X, centers, squared=True)
	labels = distances.argmin(axis=1)

	return labels, distances[np.arange(len(X)), labels]


def cluster_means(
	X: np.ndarray,
	weights: np.ndarray,
	labels: np.ndarray,
	distances: np.ndarray,
	centers: np.ndarray,
) -> np.ndarray:
	"""Weighted mean of each cluster, restarting empty ones at the farthest samples."""
	n_clusters = len(centers)
	totals = np.bincount(labels, weights=weights, minlength=n_clusters)
	empty = np.flatnonzero(totals == 0)

	if len(empty):
		labels = labels.copy()
		labels[np.argsort(-distances, kind="stable")[: len(empty)]] = empty
		totals = np.bincount(labels, weights=weights, minlength=n_clusters)

	weighted = X * weights[:, np.newaxis]
	sums = [np.bincount(labels, weights=column, minlength=n_clusters) for column in weighted.T]
	means = np.divide(
		np.stack(sums, axis=1),
		totals[:, np.newaxis],
		out=centers.astype(np.float64),
		where=totals[:, np.newaxis] > 0,
	)

	return means.astype(centers.dtype, copy=False)
