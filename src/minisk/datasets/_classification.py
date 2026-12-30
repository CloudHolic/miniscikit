"""Classification with informative and useless features."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.bunch import Bunch
from minisk._core.inputs import as_integer, as_real, as_vector
from minisk._core.random import Seed, as_generator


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
	return_x_y: bool = True,
) -> tuple[np.ndarray, np.ndarray] | Any:
	"""Samples drawn from clusters that belong to classes, with their class labels."""
	parameters = locals()
	n_samples = as_integer("n_samples", n_samples, low=1)
	n_features = as_integer("n_features", n_features, low=1)
	n_informative = as_integer("n_informative", n_informative, low=1)
	n_redundant = as_integer("n_redundant", n_redundant, low=0)
	n_repeated = as_integer("n_repeated", n_repeated, low=0)
	n_classes = as_integer("n_classes", n_classes, low=1)
	n_clusters_per_class = as_integer("n_clusters_per_class", n_clusters_per_class, low=1)
	flip_y = as_real("flip_y", flip_y, low=0, high=1)
	class_sep = as_real("class_sep", class_sep, low=0, open_low=True)
	if scale is not None and np.ndim(scale) == 0:
		scale = as_real("scale", scale, low=0, open_low=True)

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

	if return_x_y:
		return samples, labels

	return Bunch(
		DESCR=make_classification.__doc__,
		parameters=parameters,
		feature_info=kinds.tolist(),
		x=samples,
		y=labels,
	)


def _cluster_sizes(
	n_samples: int, n_classes: int, n_clusters_per_class: int, weights: ArrayLike | None
) -> np.ndarray:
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
	# 62 bits fit in an int64 and are enough to keep the vertices different.
	n_coded = min(n_dims, 62)
	codes = rng.choice(2**n_coded, n_vertices, replace=False)
	coded = codes[:, np.newaxis] >> np.arange(n_coded) & 1
	others = rng.integers(2, size=(n_vertices, n_dims - n_coded))

	return 2.0 * np.hstack([coded, others]) - 1
