"""K-means++ initialization."""

import numpy as np

from minisk.metrics.pairwise import euclidean_distances


def choose_centers(
	X: np.ndarray, weights: np.ndarray, n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
	"""Pick spread-out centers, each the best of a few samples drawn by squared distance."""
	n_trials = 2 + int(np.log(n_clusters))
	chosen = [rng.choice(len(X), p=weights / weights.sum())]
	closest = euclidean_distances(X, X[chosen], squared=True)[:, 0]

	for _ in range(1, n_clusters):
		potential = weights * closest
		total = potential.sum()
		# Once every sample lies on a center, no sample is better than another.
		chances = potential / total if total > 0 else weights / weights.sum()
		candidates = rng.choice(len(X), n_trials, p=chances)

		reach = np.minimum(closest, euclidean_distances(X[candidates], X, squared=True))
		best = (reach @ weights).argmin()
		chosen.append(candidates[best])
		closest = reach[best]

	return X[chosen]
