"""K-means clustering."""

import warnings
from collections.abc import Callable
from functools import partial
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix, as_nonnegative_weights
from minisk._core.parameters import check_at_least, check_counts
from minisk._core.random import Seed, as_generator
from minisk.cluster._elkan import ElkanSearch
from minisk.cluster._kmeans_plusplus import choose_indices, squared_norms
from minisk.cluster._lloyd import lloyd
from minisk.cluster._steps import Clustering, assign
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
		init: ArrayLike | Callable[..., ArrayLike] = "k-means++",
		n_init: int | Literal["auto"] = "auto",
		max_iter: int = 300,
		tol: float = 0.0001,
		random_state: Seed = None,
		copy_x: bool = True,
		algorithm: Literal["lloyd", "elkan"] = "lloyd",
	) -> None:
		self.n_clusters = n_clusters
		self.init = init
		self.n_init = n_init
		self.max_iter = max_iter
		self.tol = tol
		self.random_state = random_state
		self.copy_x = copy_x
		self.algorithm = algorithm

	def fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Find the cluster centers, keeping the best of ``n_init`` runs."""
		X = as_matrix(X, copy=self.copy_x)
		weights = as_nonnegative_weights(sample_weight, len(X))
		given = self._check_parameters(X)

		n_runs = self.n_init
		if n_runs == "auto":
			n_runs = 10 if callable(self.init) or _is_random(self.init) else 1
		elif given is not None and n_runs > 1:
			warnings.warn(
				f"init gives the initial centers, so only 1 run is done instead of n_init={n_runs}",
				RuntimeWarning,
				stacklevel=2,
			)
			n_runs = 1

		# Distances are more accurate around the mean, and the caller's array is put back after.
		mean = X.mean(axis=0)
		X -= mean
		try:
			runs = self._run(X, weights, given if given is None else given - mean, n_runs)
		finally:
			X += mean

		best = min(runs, key=lambda run: run.inertia)
		n_found = len(np.unique(best.labels))

		if n_found < self.n_clusters:
			warnings.warn(
				f"Only {n_found} distinct clusters were found for n_clusters={self.n_clusters}, "
				"possibly because X has duplicate samples",
				ConvergenceWarning,
				stacklevel=2,
			)

		self.cluster_centers_ = best.centers + mean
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
		"""Index of the nearest center for each sample."""
		return assign(self._as_new_samples(X), self.cluster_centers_)[0]

	def transform(self, X: ArrayLike) -> np.ndarray:
		"""The distance from each sample to each center."""
		return euclidean_distances(self._as_new_samples(X), self.cluster_centers_)

	def score(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> float:
		"""Negative weighted sum of squared distances to the nearest centers."""
		X = self._as_new_samples(X)
		distances = assign(X, self.cluster_centers_)[1]

		return -float(as_nonnegative_weights(sample_weight, len(X)) @ distances)

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Output feature names, which are ``kmeans0``, ``kmeans1``, ..."""
		self._check_fitted()

		if input_features is not None:
			names = np.asarray(input_features, dtype=object)
			if names.shape != (self.n_features_in_,):
				raise ValueError(f"Expected {self.n_features_in_} feature names, got {names.shape}")

		return np.array([f"kmeans{i}" for i in range(len(self.cluster_centers_))], dtype=object)

	def _check_parameters(self, X: np.ndarray) -> np.ndarray | None:
		check_counts(n_clusters=self.n_clusters, max_iter=self.max_iter)

		if self.n_init != "auto":
			check_counts(n_init=self.n_init)

		check_at_least(0, tol=self.tol)

		if self.algorithm not in ("lloyd", "elkan"):
			raise ValueError(f"algorithm must be 'lloyd' or 'elkan', got {self.algorithm!r}")

		if len(X) < self.n_clusters:
			raise ValueError(f"{len(X)} samples cannot form n_clusters={self.n_clusters} clusters")

		if callable(self.init):
			return None

		if isinstance(self.init, str):
			if self.init not in ("k-means++", "random"):
				raise ValueError(
					f"init must be 'k-means++', 'random', an array or a function, got {self.init!r}"
				)

			return None

		return _as_centers(self.init, self.n_clusters, X)

	def _run(
		self, X: np.ndarray, weights: np.ndarray, given: np.ndarray | None, n_runs: int
	) -> list[Clustering]:
		threshold = self.tol * X.var(axis=0).mean()
		norms = squared_norms(X)
		rng = as_generator(self.random_state)
		state = np.random.RandomState(rng.integers(2**32)) if callable(self.init) else None
		runs = []

		for _ in range(n_runs):
			if given is not None:
				centers = given
			elif callable(self.init):
				drawn = self.init(X, self.n_clusters, random_state=state)
				centers = _as_centers(np.asarray(drawn), self.n_clusters, X)
			elif _is_random(self.init):
				p = weights / weights.sum()
				centers = X[rng.choice(len(X), self.n_clusters, replace=False, p=p)]
			else:
				centers = X[choose_indices(X, weights, self.n_clusters, rng, norms, None)]

			nearest = ElkanSearch(X) if self.algorithm == "elkan" else partial(assign, X)
			runs.append(lloyd(X, weights, centers, self.max_iter, threshold, nearest))

		return runs


def k_means(
	X: ArrayLike,
	n_clusters: int,
	*,
	sample_weight: ArrayLike | None = None,
	init: ArrayLike | Callable[..., ArrayLike] = "k-means++",
	n_init: int | Literal["auto"] = "auto",
	max_iter: int = 300,
	tol: float = 0.0001,
	random_state: Seed = None,
	copy_x: bool = True,
	algorithm: Literal["lloyd", "elkan"] = "lloyd",
	return_n_iter: bool = False,
) -> tuple[np.ndarray, np.ndarray, float] | tuple[np.ndarray, np.ndarray, float, int]:
	"""Cluster centers, labels and inertia found by ``KMeans``, and its iterations if asked."""
	model = KMeans(
		n_clusters,
		init=init,
		n_init=n_init,
		max_iter=max_iter,
		tol=tol,
		random_state=random_state,
		copy_x=copy_x,
		algorithm=algorithm,
	).fit(X, sample_weight=sample_weight)

	if return_n_iter:
		return model.cluster_centers_, model.labels_, model.inertia_, model.n_iter_

	return model.cluster_centers_, model.labels_, model.inertia_


def _is_random(init: object) -> bool:
	return isinstance(init, str) and init == "random"


def _as_centers(values: ArrayLike, n_clusters: int, X: np.ndarray) -> np.ndarray:
	centers = as_matrix(values).astype(X.dtype, copy=False)
	if centers.shape != (n_clusters, X.shape[1]):
		raise ValueError(
			f"init has shape {centers.shape}, but {n_clusters} centers "
			f"with {X.shape[1]} features are needed"
		)

	return centers
