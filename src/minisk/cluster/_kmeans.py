"""K-means clustering."""

from collections.abc import Callable
from functools import partial
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_matrix, as_nonnegative_weights, as_real
from minisk._core.parameters import check_choice, check_enough_samples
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
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Find the cluster centers, keeping the best of ``n_init`` runs."""
		self._check_parameters()
		x = as_matrix(x, copy=as_flag("copy_x", self.copy_x))
		weights = as_nonnegative_weights(sample_weight, len(x))
		check_enough_samples(len(x), n_clusters=self.n_clusters)
		given = self._given_centers(x)
		n_runs = self._n_runs(given)

		# Distances are more accurate around the mean, and the caller's array is put back after.
		mean = x.mean(axis=0)
		x -= mean
		try:
			runs = self._run(x, weights, given if given is None else given - mean, n_runs)
		finally:
			x += mean

		best = min(runs, key=lambda run: run.inertia)
		n_found = len(np.unique(best.labels))

		if n_found < self.n_clusters:
			warn_caller(
				f"Only {n_found} distinct clusters were found for n_clusters={self.n_clusters}, "
				"possibly because x has duplicate samples",
				ConvergenceWarning,
			)

		self.cluster_centers_ = best.centers + mean
		self.labels_ = best.labels
		self.inertia_ = best.inertia
		self.n_iter_ = best.n_iter
		self.n_features_in_ = x.shape[1]

		return self

	def fit_predict(
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return the cluster of each."""
		return self.fit(x, y, sample_weight).labels_

	def fit_transform(
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return their distances to each center."""
		return self.fit(x, y, sample_weight).transform(x)

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Index of the nearest center for each sample."""
		return assign(self._as_new_samples(x), self.cluster_centers_)[0]

	def transform(self, x: ArrayLike) -> np.ndarray:
		"""The distance from each sample to each center."""
		return euclidean_distances(self._as_new_samples(x), self.cluster_centers_)

	def score(
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> float:
		"""Negative weighted sum of squared distances to the nearest centers."""
		x = self._as_new_samples(x)
		distances = assign(x, self.cluster_centers_)[1]

		return -float(as_nonnegative_weights(sample_weight, len(x)) @ distances)

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Output feature names, which are ``kmeans0``, ``kmeans1``, ..."""
		self._check_fitted()

		return self._numbered_names("kmeans", len(self.cluster_centers_), input_features)

	def _check_parameters(self) -> None:
		as_integer("n_clusters", self.n_clusters, low=1)
		as_integer("max_iter", self.max_iter, low=1)
		as_real("tol", self.tol, low=0)
		check_choice("algorithm", self.algorithm, ("lloyd", "elkan"))
		if isinstance(self.init, str):
			check_choice("init", self.init, ("k-means++", "random"))

	def _given_centers(self, x: np.ndarray) -> np.ndarray | None:
		if callable(self.init) or isinstance(self.init, str):
			return None

		return _as_centers(self.init, self.n_clusters, x)

	def _n_runs(self, given: np.ndarray | None) -> int:
		if isinstance(self.n_init, str):
			check_choice("n_init", self.n_init, ("auto",))
			return 10 if callable(self.init) or _is_random(self.init) else 1

		n_runs = as_integer("n_init", self.n_init, low=1)
		if given is None or n_runs == 1:
			return n_runs

		warn_caller(
			f"init gives the initial centers, so only 1 run is done instead of n_init={n_runs}",
			RuntimeWarning,
		)

		return 1

	def _run(
		self, x: np.ndarray, weights: np.ndarray, given: np.ndarray | None, n_runs: int
	) -> list[Clustering]:
		threshold = self.tol * x.var(axis=0).mean()
		norms = squared_norms(x)
		rng = as_generator(self.random_state)
		state = np.random.RandomState(rng.integers(2**32)) if callable(self.init) else None
		runs = []

		for _ in range(n_runs):
			if given is not None:
				centers = given
			elif callable(self.init):
				drawn = self.init(x, self.n_clusters, random_state=state)
				centers = _as_centers(np.asarray(drawn), self.n_clusters, x)
			elif _is_random(self.init):
				p = weights / weights.sum()
				centers = x[rng.choice(len(x), self.n_clusters, replace=False, p=p)]
			else:
				centers = x[choose_indices(x, weights, self.n_clusters, rng, norms, None)]

			nearest = ElkanSearch(x) if self.algorithm == "elkan" else partial(assign, x)
			runs.append(lloyd(x, weights, centers, self.max_iter, threshold, nearest))

		return runs


def k_means(
	x: ArrayLike,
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
	).fit(x, sample_weight=sample_weight)

	if return_n_iter:
		return model.cluster_centers_, model.labels_, model.inertia_, model.n_iter_

	return model.cluster_centers_, model.labels_, model.inertia_


def _is_random(init: object) -> bool:
	return isinstance(init, str) and init == "random"


def _as_centers(values: ArrayLike, n_clusters: int, x: np.ndarray) -> np.ndarray:
	centers = as_matrix(values).astype(x.dtype, copy=False)
	if centers.shape != (n_clusters, x.shape[1]):
		raise ValueError(
			f"init has shape {centers.shape}, but {n_clusters} centers "
			f"with {x.shape[1]} features are needed"
		)

	return centers
