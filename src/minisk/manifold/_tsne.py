"""Embedding that keeps near samples together."""

from collections.abc import Mapping
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import (
	as_distances,
	as_feature_names,
	as_integer,
	as_mapping,
	as_matrix,
	as_real,
	as_shaped,
)
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._distances.choice import MetricName, as_metric
from minisk._neighbors.nearest import nearest_in_table, nearest_neighbors
from minisk.decomposition import PCA
from minisk.manifold._affinities import dense_affinities, neighbor_affinities
from minisk.manifold._descent import EARLY_STEPS, descend
from minisk.manifold._divergence import BarnesHutDivergence, Divergence, ExactDivergence

# Spread of the points at the start, small enough for them to move past each other.
INITIAL_SCALE = 1e-4


class TSNE(Estimator):
	"""Place samples in a few dimensions so that near samples stay near."""

	embedding_: np.ndarray
	kl_divergence_: float
	learning_rate_: float
	n_iter_: int

	def __init__(
		self,
		n_components: int = 2,
		*,
		perplexity: float = 30.0,
		early_exaggeration: float = 12.0,
		learning_rate: float | Literal["auto"] = "auto",
		max_iter: int = 1000,
		n_iter_without_progress: int = 300,
		min_grad_norm: float = 1e-7,
		metric: MetricName = "euclidean",
		metric_params: Mapping[str, Any] | None = None,
		init: Literal["random", "pca"] | ArrayLike = "pca",
		random_state: Seed = None,
		method: Literal["barnes_hut", "exact"] = "barnes_hut",
		angle: float = 0.5,
	) -> None:
		self.n_components = n_components
		self.perplexity = perplexity
		self.early_exaggeration = early_exaggeration
		self.learning_rate = learning_rate
		self.max_iter = max_iter
		self.n_iter_without_progress = n_iter_without_progress
		self.min_grad_norm = min_grad_norm
		self.metric = metric
		self.metric_params = metric_params
		self.init = init
		self.random_state = random_state
		self.method = method
		self.angle = angle

	def fit(self, x: ArrayLike, y: ArrayLike | None = None) -> Self:
		"""Find the positions of the samples, or of those whose distances are given."""
		x = as_matrix(x).astype(np.float64, copy=False)
		if len(x) < 2:
			raise ValueError(f"TSNE needs at least 2 samples, got {len(x)}")

		check_choice("method", self.method, ("barnes_hut", "exact"))
		most = 3 if self.method == "barnes_hut" else None
		n_components = as_integer("n_components", self.n_components, low=1, high=most)
		exaggeration = as_real("early_exaggeration", self.early_exaggeration, low=1)
		learning_rate = self._learning_rate(len(x), exaggeration)
		max_iter = as_integer("max_iter", self.max_iter, low=EARLY_STEPS)
		patience = as_integer("n_iter_without_progress", self.n_iter_without_progress, low=-1)
		min_norm = as_real("min_grad_norm", self.min_grad_norm, low=0)

		start = self._start(x, n_components)
		divergence = self._divergence(x, start.dtype)
		embedding, n_iter = descend(
			divergence,
			start,
			learning_rate=learning_rate,
			exaggeration=exaggeration,
			max_iter=max_iter,
			patience=patience,
			min_norm=min_norm,
		)

		self.embedding_ = embedding
		self.kl_divergence_ = divergence.value(embedding)
		self.learning_rate_ = learning_rate
		self.n_iter_ = n_iter
		self.n_features_in_ = x.shape[1]

		return self

	def fit_transform(self, x: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
		"""Fit to the samples and return their positions."""
		return self.fit(x, y).embedding_

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Output feature names, which are ``tsne0``, ``tsne1``, ..."""
		self._check_fitted()
		as_feature_names(input_features, self.n_features_in_)

		return np.array([f"tsne{i}" for i in range(self.embedding_.shape[1])], dtype=object)

	def _learning_rate(self, n_samples: int, exaggeration: float) -> float:
		if isinstance(self.learning_rate, str):
			check_choice("learning_rate", self.learning_rate, ("auto",))
			return max(n_samples / exaggeration / 4, 50.0)

		return as_real("learning_rate", self.learning_rate, low=0, open_low=True)

	def _start(self, x: np.ndarray, n_components: int) -> np.ndarray:
		if not isinstance(self.init, str):
			given = np.asarray(self.init)
			dtype = np.dtype(np.float32 if given.dtype == np.float32 else np.float64)
			return as_shaped("init", given, (len(x), n_components), dtype)

		check_choice("init", self.init, ("random", "pca"))
		if self.init == "pca":
			if self.metric == "precomputed":
				raise ValueError(
					'init="pca" needs samples, but metric="precomputed" takes distances'
				)

			if np.ptp(x, axis=0).max() > 4 * np.finfo(np.float64).eps * np.abs(x).max():
				pca = PCA(n_components, svd_solver="randomized", random_state=self.random_state)
				scores = pca.fit_transform(x)
				return (scores * (INITIAL_SCALE / scores[:, 0].std())).astype(np.float32)

			warn_caller("The samples are constant, so init is random instead", RuntimeWarning)

		rng = as_generator(self.random_state)

		return INITIAL_SCALE * rng.standard_normal((len(x), n_components), dtype=np.float32)

	def _divergence(self, x: np.ndarray, dtype: np.dtype) -> Divergence:
		perplexity = as_real("perplexity", self.perplexity, low=1)
		if perplexity >= len(x):
			raise ValueError(f"perplexity={perplexity} needs more samples than {len(x)}")
		angle = as_real("angle", self.angle, low=0, high=1)
		parameters = as_mapping("metric_params", self.metric_params)

		n_neighbors = min(len(x) - 1, int(3 * perplexity + 1))
		exact = self.method == "exact"
		neighbors = None

		if self.metric == "precomputed":
			if parameters:
				raise ValueError('metric="precomputed" needs no metric_params')

			distances = as_distances(x)
			if not exact:
				neighbors, distances = nearest_in_table(distances, n_neighbors)
		else:
			metric = as_metric(self.metric, parameters, x.shape[1], x)
			if exact:
				prepared = metric.prepare(x)
				distances = metric.table(prepared, prepared)
			else:
				neighbors, distances = nearest_neighbors(x, n_neighbors, metric)

		squares = _squared(distances)
		if neighbors is None:
			return ExactDivergence(dense_affinities(squares, perplexity).astype(dtype))

		affinities = neighbor_affinities(neighbors, squares, perplexity)

		return BarnesHutDivergence(affinities.astype(dtype), angle)


def _squared(distances: np.ndarray) -> np.ndarray:
	if not (distances >= 0).all():
		raise ValueError("The metric must give each pair of samples a non-negative distance")

	with np.errstate(over="ignore"):
		squares = distances**2
	if not np.isfinite(squares).all():
		raise ValueError("The distances between the samples are too large to square")

	return squares
