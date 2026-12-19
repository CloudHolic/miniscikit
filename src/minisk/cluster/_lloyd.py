"""Lloyd's k-means iteration."""

from collections.abc import Callable

import numpy as np

from minisk.cluster._steps import Clustering, cluster_means


def lloyd(
	X: np.ndarray,
	weights: np.ndarray,
	centers: np.ndarray,
	max_iter: int,
	threshold: float,
	nearest: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> Clustering:
	"""Alternately assign samples to the nearest center and move centers to their cluster means."""
	previous = None
	n_iter = 0

	while n_iter < max_iter:
		n_iter += 1
		labels, distances = nearest(centers)
		moved = cluster_means(X, weights, labels, distances, centers)
		shift = ((moved - centers) ** 2).sum()
		centers = moved

		if previous is not None and np.array_equal(labels, previous):
			break
		if shift <= threshold:
			break

		previous = labels

	labels, distances = nearest(centers)

	return Clustering(centers, labels, float(weights @ distances), n_iter)
