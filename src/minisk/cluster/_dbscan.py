"""Density-based clustering."""

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_integer, as_matrix, as_real, as_weights
from minisk._distances.choice import MetricName
from minisk._neighbors.pairs import NeighborPairs, neighbor_pairs
from minisk._neighbors.search import Algorithm, neighbors_within
from minisk.cluster._density import core_samples, density_labels


class DBSCAN(Estimator):
	"""Join samples in dense regions into clusters and leave the others as noise."""

	core_sample_indices_: np.ndarray
	components_: np.ndarray
	labels_: np.ndarray

	def __init__(
		self,
		eps: float = 0.5,
		*,
		min_samples: int = 5,
		metric: MetricName = "euclidean",
		metric_params: Mapping[str, Any] | None = None,
		algorithm: Algorithm = "auto",
		leaf_size: int = 30,
		p: float | None = None,
	) -> None:
		self.eps = eps
		self.min_samples = min_samples
		self.metric = metric
		self.metric_params = metric_params
		self.algorithm = algorithm
		self.leaf_size = leaf_size
		self.p = p

	def fit(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Find the core samples, which have enough neighbors, and the clusters they form."""
		given = np.asarray(X)
		X = as_matrix(X)
		weights = None
		if sample_weight is not None:
			weights = as_weights(sample_weight, len(X), allow_scalar=True)
		min_samples = as_integer("min_samples", self.min_samples, low=1)

		pairs = self._neighbor_pairs(X.astype(np.float64, copy=False))
		core = core_samples(pairs, weights, len(X), min_samples)

		self.core_sample_indices_ = np.flatnonzero(core)
		self.components_ = (given if given.dtype.kind in "biu" else X)[core]
		self.labels_ = density_labels(pairs, core)
		self.n_features_in_ = X.shape[1]

		return self

	def fit_predict(
		self, X: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return the cluster of each, -1 for noise."""
		return self.fit(X, y, sample_weight).labels_

	def _neighbor_pairs(self, X: np.ndarray) -> NeighborPairs:
		eps = as_real("eps", self.eps, low=0, open_low=True)
		leaf_size = as_integer("leaf_size", self.leaf_size, low=1)
		parameters = self._metric_parameters()

		if self.metric == "precomputed":
			if parameters or self.algorithm not in ("auto", "brute"):
				raise ValueError(
					'metric="precomputed" needs algorithm="auto" or "brute" and no metric_params'
				)

			return _close_pairs(X, eps)

		return neighbors_within(X, eps, self.metric, parameters, self.algorithm, leaf_size)

	def _metric_parameters(self) -> dict[str, Any]:
		if self.metric_params is not None and not isinstance(self.metric_params, Mapping):
			raise ValueError(f"metric_params must be a mapping, got {self.metric_params!r}")

		parameters = dict(self.metric_params or {})
		p = None if self.p is None else as_real("p", self.p, low=0, open_low=True)
		if self.metric == "minkowski" and p is not None:
			if "p" in parameters:
				warn_caller("p is ignored because metric_params also has it", SyntaxWarning)
			parameters.setdefault("p", p)

		return parameters


def dbscan(
	X: ArrayLike,
	eps: float = 0.5,
	*,
	min_samples: int = 5,
	metric: MetricName = "minkowski",
	metric_params: Mapping[str, Any] | None = None,
	algorithm: Algorithm = "auto",
	leaf_size: int = 30,
	p: float | None = 2,
	sample_weight: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Indices of the core samples and the cluster of each sample, -1 for noise."""
	model = DBSCAN(
		eps,
		min_samples=min_samples,
		metric=metric,
		metric_params=metric_params,
		algorithm=algorithm,
		leaf_size=leaf_size,
		p=p,
	).fit(X, sample_weight=sample_weight)

	return model.core_sample_indices_, model.labels_


def _close_pairs(distances: np.ndarray, eps: float) -> NeighborPairs:
	if distances.shape[0] != distances.shape[1]:
		raise ValueError(f"Distances must form a square matrix, got shape {distances.shape}")
	if (distances < 0).any():
		raise ValueError("Distances must be non-negative")

	# Rounding may leave a little of both even in the distances of real samples.
	allowed = 1e-5 * distances.max()
	if (np.abs(distances - distances.T) > allowed).any():
		raise ValueError("Distances must form a symmetric matrix")
	if (distances.diagonal() > allowed).any():
		raise ValueError("The distance of each sample to itself must be 0")

	return neighbor_pairs([np.nonzero(distances <= eps)], len(distances))
