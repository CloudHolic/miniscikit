"""Gaussian clusters."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_integer, as_matrix, as_vector, as_whole_numbers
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
	"""Samples drawn from Gaussian clusters, with their cluster labels."""
	rng = as_generator(random_state)
	total = as_integer("n_samples", n_samples, low=1) if np.ndim(n_samples) == 0 else None
	sizes = as_whole_numbers("n_samples", np.atleast_1d(n_samples), low=0).astype(np.intp)

	if centers is None:
		centers = len(sizes) if total is None else 3
	elif total is None and isinstance(centers, int | np.integer):
		raise ValueError("centers must be coordinates if n_samples has the size of each cluster")

	if isinstance(centers, int | np.integer):
		shape = (
			as_integer("centers", centers, low=1),
			as_integer("n_features", n_features, low=1),
		)
		points = rng.uniform(min(center_box), max(center_box), shape)
	else:
		points = as_matrix(centers)

	n_centers = len(points)
	if total is not None:
		sizes = total // n_centers + (np.arange(n_centers) < total % n_centers)
	elif len(sizes) != n_centers:
		raise ValueError(f"n_samples has {len(sizes)} cluster sizes for {n_centers} centers")

	same_std = np.ndim(cluster_std) == 0
	stds = as_vector(np.full(n_centers, cluster_std) if same_std else cluster_std, n_centers)
	if (stds < 0).any():
		raise ValueError(f"cluster_std must be non-negative, got {cluster_std}")

	labels = np.repeat(np.arange(n_centers), sizes)
	if shuffle:
		labels = rng.permutation(labels)

	samples = rng.normal(points[labels], stds[labels, np.newaxis])

	return (samples, labels, points) if return_centers else (samples, labels)
