"""K-means clustering."""

import warnings
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix, as_nonnegative_weights
from minisk._core.parameters import check_at_least, check_counts
from minisk._core.random import Seed, as_generator
from minisk.cluster._kmeans_plusplus import choose_centers
from minisk.cluster._lloyd import lloyd
from minisk.cluster._steps import assign
from minisk.exceptions import ConvergenceWarning
from minisk.metrics.pairwise import euclidean_distances


class KMeans(Estimator):
	"""Partition samples into clusters with the smallest squared distances to their centers."""

	cluster_centers_: np.ndarray
	labels_: np.ndarray
	inertia_: float
	n_iter_: int

	def __init__(
		self,
		n_clusters: int = 8,
		*,
		init: ArrayLike = "k-means++",
		n_init: int | Literal["auto"] = "auto",
		max_iter: int = 300,
		tol: float = 0.0001,
		random_state: Seed = None,
	) -> None:
		self.n_clusters = n_clusters
		self.init = init
		self.n_init = n_init
		self.max_iter = max_iter
		self.tol = tol
		self.random_state = random_state

	def fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Find the cluster centers, keeping the best of ``n_init`` runs."""
		X = as_matrix(X)
		weights = as_nonnegative_weights(sample_weight, len(X))
		given = self._check_parameters(X)

		n_runs = self.n_init
		if n_runs == "auto":
			n_runs = 10 if isinstance(self.init, str) and self.init == "random" else 1
		elif given is not None and n_runs > 1:
			warnings.warn(
				f"init gives the initial centers, so only 1 run is done instead of n_init={n_runs}",
				RuntimeWarning,
				stacklevel=2,
			)
			n_runs = 1

		threshold = self.tol * X.var(axis=0).mean()
		rng = as_generator(self.random_state)
		runs = []

		for _ in range(n_runs):
			centers = self._initial_centers(X, weights, rng) if given is None else given
			runs.append(lloyd(X, weights, centers, self.max_iter, threshold))

		best = min(runs, key=lambda run: run.inertia)
		n_found = len(np.unique(best.labels))

		if n_found < self.n_clusters:
			warnings.warn(
				f"Only {n_found} distinct clusters were found for n_clusters={self.n_clusters}, "
				"possibly because X has duplicate samples",
				ConvergenceWarning,
				stacklevel=2,
			)

		self.cluster_centers_ = best.centers
		self.labels_ = best.labels
		self.inertia_ = best.inertia
		self.n_iter_ = best.n_iter
		self.n_features_in_ = X.shape[1]

		return self

	def fit_predict(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return the cluster of each."""
		return self.fit(X, y, sample_weight).labels_

	def fit_transform(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return their distances to each center."""
		return self.fit(X, y, sample_weight).transform(X)

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Return the index of the nearest center for each sample."""
		return assign(self._as_new_samples(X), self.cluster_centers_)[0]

	def transform(self, X: ArrayLike) -> np.ndarray:
		"""Return the distance from each sample to each center."""
		return euclidean_distances(self._as_new_samples(X), self.cluster_centers_)

	def score(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> float:
		"""Return the negative weighted sum of squared distances to the nearest centers."""
		X = self._as_new_samples(X)
		distances = assign(X, self.cluster_centers_)[1]

		return -float(as_nonnegative_weights(sample_weight, len(X)) @ distances)

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Return the output feature names, which are ``kmeans0``, ``kmeans1``, ..."""
		self._check_fitted()

		if input_features is not None:
			names = np.asarray(input_features, dtype=object)
			if names.shape != (self.n_features_in_,):
				raise ValueError(f"Expected {self.n_features_in_} feature names, got {names.shape}")

		return np.array([f"kmeans{i}" for i in range(len(self.cluster_centers_))], dtype=object)

	def _check_parameters(self, X: np.ndarray) -> np.ndarray | None:
		"""Validate the parameters and return the initial centers if ``init`` gives them."""
		check_counts(n_clusters=self.n_clusters, max_iter=self.max_iter)

		if self.n_init != "auto":
			check_counts(n_init=self.n_init)

		check_at_least(0, tol=self.tol)

		if len(X) < self.n_clusters:
			raise ValueError(f"{len(X)} samples cannot form n_clusters={self.n_clusters} clusters")

		if isinstance(self.init, str):
			if self.init not in ("k-means++", "random"):
				raise ValueError(
					f"init must be 'k-means++', 'random' or an array, got {self.init!r}"
				)

			return None

		centers = as_matrix(self.init).astype(X.dtype, copy=False)
		if centers.shape != (self.n_clusters, X.shape[1]):
			raise ValueError(
				f"init has shape {centers.shape}, but {self.n_clusters} centers "
				f"with {X.shape[1]} features are needed"
			)

		return centers

	def _initial_centers(
		self, X: np.ndarray, weights: np.ndarray, rng: np.random.Generator
	) -> np.ndarray:
		if self.init == "random":
			return X[rng.choice(len(X), self.n_clusters, replace=False, p=weights / weights.sum())]

		return choose_centers(X, weights, self.n_clusters, rng)
