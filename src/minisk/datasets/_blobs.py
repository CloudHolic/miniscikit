"""Gaussian clusters."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_vector
from minisk._core.parameters import check_at_least
from minisk._core.random import Seed, as_generator


def make_blobs(
	n_samples: int | ArrayLike = 100,
	n_features: int = 2,
	*,
	centers: int | ArrayLike | None = None,
	cluster_std: float | ArrayLike = 1.0,
	center_box: tuple[float, float] = (-10.0, 10.0),
	shuffle: bool = True,
	random_state: Seed = None,
	return_centers: bool = False,
) -> tuple[np.ndarray, ...]:
	"""Draw samples from Gaussian clusters, returning them with their cluster labels."""
	rng = as_generator(random_state)
	total = int(n_samples) if isinstance(n_samples, int | np.integer) else None
	sizes = np.atleast_1d(n_samples)

	if centers is None:
		centers = len(sizes) if total is None else 3
	elif total is None and isinstance(centers, int | np.integer):
		raise ValueError("centers must be coordinates if n_samples has the size of each cluster")

	if isinstance(centers, int | np.integer):
		check_at_least(1, n_features=n_features, centers=centers)
		shape = (centers, n_features)
		points = rng.uniform(min(center_box), max(center_box), shape)
	else:
		points = as_matrix(centers)

	n_centers = len(points)
	if total is not None:
		check_at_least(1, n_samples=total)
		sizes = total // n_centers + (np.arange(n_centers) < total % n_centers)
	elif len(sizes) != n_centers:
		raise ValueError(f"n_samples has {len(sizes)} cluster sizes for {n_centers} centers")

	same_std = np.ndim(cluster_std) == 0
	stds = as_vector(np.full(n_centers, cluster_std) if same_std else cluster_std, n_centers)
	check_at_least(0, cluster_std=stds.min())

	labels = np.repeat(np.arange(n_centers), sizes)
	if shuffle:
		labels = rng.permutation(labels)

	samples = rng.normal(points[labels], stds[labels, np.newaxis])

	return (samples, labels, points) if return_centers else (samples, labels)
