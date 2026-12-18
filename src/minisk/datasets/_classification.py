"""Classification with informative and useless features."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_vector
from minisk._core.parameters import check_at_least
from minisk._core.random import Seed, as_generator
from minisk.datasets._bunch import Bunch


def make_classification(
	n_samples: int = 100,
	n_features: int = 20,
	*,
	n_informative: int = 2,
	n_redundant: int = 2,
	n_repeated: int = 0,
	n_classes: int = 2,
	n_clusters_per_class: int = 2,
	weights: ArrayLike | None = None,
	flip_y: float = 0.01,
	class_sep: float = 1.0,
	hypercube: bool = True,
	shift: ArrayLike | None = 0.0,
	scale: ArrayLike | None = 1.0,
	shuffle: bool = True,
	random_state: Seed = None,
	return_X_y: bool = True,
) -> tuple[np.ndarray, np.ndarray] | Any:
	"""Draw samples from clusters that belong to classes, returning them with their class labels."""
	parameters = locals()
	check_at_least(1, n_samples=n_samples, n_informative=n_informative)
	check_at_least(1, n_classes=n_classes, n_clusters_per_class=n_clusters_per_class)
	check_at_least(0, n_redundant=n_redundant, n_repeated=n_repeated)
	if not 0 <= flip_y <= 1:
		raise ValueError(f"flip_y must be in [0, 1], got {flip_y}")
	if not class_sep > 0:
		raise ValueError(f"class_sep must be positive, got {class_sep}")
	if scale is not None and np.ndim(scale) == 0 and not np.greater(scale, 0):
		raise ValueError(f"scale must be positive, got {scale}")

	n_random = n_features - n_informative - n_redundant - n_repeated
	if n_random < 0:
		raise ValueError(f"The informative, redundant and repeated features exceed {n_features}")

	n_clusters = n_classes * n_clusters_per_class
	if n_clusters > 2**n_informative:
		raise ValueError(f"n_informative={n_informative} is too small for {n_clusters} clusters")

	rng = as_generator(random_state)
	sizes = _cluster_sizes(n_samples, n_classes, n_clusters_per_class, weights)
	clusters = np.repeat(np.arange(n_clusters), sizes)[:n_samples]
	if shuffle:
		clusters = rng.permutation(clusters)

	centers = class_sep * _distinct_vertices(n_clusters, n_informative, rng)
	if not hypercube:
		centers *= rng.random((n_clusters, 1)) * rng.random(n_informative)

	informative = rng.standard_normal((n_samples, n_informative))
	for cluster, center in enumerate(centers):
		members = clusters == cluster
		mixing = rng.uniform(-1, 1, (n_informative, n_informative))
		informative[members] = informative[members] @ mixing + center

	redundant = informative @ rng.uniform(-1, 1, (n_informative, n_redundant))
	useful = np.hstack([informative, redundant])
	repeated = useful[:, rng.integers(useful.shape[1], size=n_repeated)]
	samples = np.hstack([useful, repeated, rng.standard_normal((n_samples, n_random))])

	offset = rng.uniform(-class_sep, class_sep, n_features) if shift is None else np.asarray(shift)
	factor = rng.uniform(1, 101, n_features) if scale is None else np.asarray(scale)
	samples = (samples + offset) * factor

	random_labels = rng.integers(n_classes, size=n_samples)
	labels = np.where(rng.random(n_samples) < flip_y, random_labels, clusters % n_classes)

	kinds = np.repeat(
		["informative", "redundant", "repeated", "random"],
		[n_informative, n_redundant, n_repeated, n_random],
	)
	if shuffle:
		order = rng.permutation(n_features)
		samples, kinds = samples[:, order], kinds[order]

	if return_X_y:
		return samples, labels

	return Bunch(
		DESCR=make_classification.__doc__,
		parameters=parameters,
		feature_info=kinds.tolist(),
		X=samples,
		y=labels,
	)


def _cluster_sizes(
	n_samples: int, n_classes: int, n_clusters_per_class: int, weights: ArrayLike | None
) -> np.ndarray:
	"""Divide the samples among the clusters, where cluster i belongs to class i % n_classes."""
	shares = np.full(n_classes, 1 / n_classes) if weights is None else np.asarray(weights)
	if len(shares) == n_classes - 1:
		shares = np.append(shares, 1 - shares.sum())

	proportions = as_vector(shares, n_classes)
	if (proportions < 0).any():
		raise ValueError(f"weights must give every class a non-negative share, got {proportions}")

	class_sizes = n_samples * proportions / n_clusters_per_class
	sizes = np.tile(class_sizes.astype(np.int64), n_clusters_per_class)
	n_left = max(n_samples - sizes.sum(), 0)

	return sizes + n_left // len(sizes) + (np.arange(len(sizes)) < n_left % len(sizes))


def _distinct_vertices(n_vertices: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
	"""Draw different vertices of the hypercube between -1 and 1."""
	# 62 bits fit in an int64 and are enough to keep the vertices different.
	n_coded = min(n_dims, 62)
	codes = rng.choice(2**n_coded, n_vertices, replace=False)
	coded = codes[:, np.newaxis] >> np.arange(n_coded) & 1
	others = rng.integers(2, size=(n_vertices, n_dims - n_coded))

	return 2.0 * np.hstack([coded, others]) - 1
