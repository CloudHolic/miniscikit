"""Lloyd's k-means iteration."""

import numpy as np

from minisk.cluster._steps import Clustering, assign, cluster_means


def lloyd(
	X: np.ndarray, weights: np.ndarray, centers: np.ndarray, max_iter: int, threshold: float
) -> Clustering:
	"""Alternately assign samples to the nearest center and move centers to their cluster means."""
	previous = None
	n_iter = 0

	while n_iter < max_iter:
		n_iter += 1
		labels, distances = assign(X, centers)
		moved = cluster_means(X, weights, labels, distances, centers)
		shift = ((moved - centers) ** 2).sum()
		centers = moved

		if previous is not None and np.array_equal(labels, previous):
			break
		if shift <= threshold:
			break

		previous = labels

	labels, distances = assign(X, centers)

	return Clustering(centers, labels, float(weights @ distances), n_iter)
