"""K-means++ initialization."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_integer, as_matrix, as_nonnegative_weights, as_vector
from minisk._core.parameters import check_enough_samples
from minisk._core.random import Seed, as_generator
from minisk.metrics.pairwise import euclidean_distances


def kmeans_plusplus(
	x: ArrayLike,
	n_clusters: int,
	*,
	sample_weight: ArrayLike | None = None,
	x_squared_norms: ArrayLike | None = None,
	random_state: Seed = None,
	n_local_trials: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Spread-out samples to start k-means from, with their indices."""
	x = as_matrix(x)
	weights = as_nonnegative_weights(sample_weight, len(x))
	n_clusters = as_integer("n_clusters", n_clusters, low=1)
	if n_local_trials is not None:
		n_local_trials = as_integer("n_local_trials", n_local_trials, low=1)
	check_enough_samples(len(x), n_clusters=n_clusters)

	norms = squared_norms(x) if x_squared_norms is None else as_vector(x_squared_norms, len(x))

	rng = as_generator(random_state)
	indices = choose_indices(x, weights, n_clusters, rng, norms, n_local_trials)

	return x[indices], indices


def squared_norms(x: np.ndarray) -> np.ndarray:
	"""Squared norm of each sample, in float64 even for float32 samples."""
	x = x.astype(np.float64, copy=False)

	return np.einsum("ij,ij->i", x, x)


def choose_indices(
	x: np.ndarray,
	weights: np.ndarray,
	n_clusters: int,
	rng: np.random.Generator,
	norms: np.ndarray,
	n_trials: int | None,
) -> np.ndarray:
	"""Indices of spread-out samples, each the best of a few drawn by squared distance."""
	if n_trials is None:
		n_trials = 2 + int(np.log(n_clusters))

	chosen = [rng.choice(len(x), p=weights / weights.sum())]
	closest = euclidean_distances(
		x, x[chosen], x_norm_squared=norms, y_norm_squared=norms[chosen], squared=True
	)[:, 0]

	for _ in range(1, n_clusters):
		potential = weights * closest
		total = potential.sum()
		# Once every sample lies on a center, no sample is better than another.
		chances = potential / total if total > 0 else weights / weights.sum()
		candidates = rng.choice(len(x), n_trials, p=chances)

		distances = euclidean_distances(
			x[candidates], x, x_norm_squared=norms[candidates], y_norm_squared=norms, squared=True
		)
		reach = np.minimum(closest, distances)
		best = (reach @ weights).argmin()
		chosen.append(candidates[best])
		closest = reach[best]

	return np.array(chosen)
