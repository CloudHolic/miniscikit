"""Principal component analysis."""

import math
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_matrix, as_real
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._linalg.lanczos import partial_svd
from minisk._linalg.randomized import randomized_svd
from minisk.decomposition._dimension import count_components
from minisk.decomposition._solvers import (
	Decomposition,
	Solver,
	by_covariance,
	by_singular_values,
	choose_solver,
	truncated_rank,
)

type Normalizer = Literal["auto", "QR", "LU", "none"]


class PCA(Estimator):
	"""Project samples onto the orthogonal directions along which they vary the most."""

	n_components_: int
	n_samples_: int
	mean_: np.ndarray
	components_: np.ndarray
	explained_variance_: np.ndarray
	explained_variance_ratio_: np.ndarray
	singular_values_: np.ndarray
	noise_variance_: np.floating
	_scale: np.ndarray

	def __init__(
		self,
		n_components: float | Literal["mle"] | None = None,
		*,
		copy: bool = True,
		whiten: bool = False,
		svd_solver: Solver = "auto",
		tol: float = 0.0,
		iterated_power: int | Literal["auto"] = "auto",
		n_oversamples: int = 10,
		power_iteration_normalizer: Normalizer = "auto",
		random_state: Seed = None,
	) -> None:
		self.n_components = n_components
		self.copy = copy
		self.whiten = whiten
		self.svd_solver = svd_solver
		self.tol = tol
		self.iterated_power = iterated_power
		self.n_oversamples = n_oversamples
		self.power_iteration_normalizer = power_iteration_normalizer
		self.random_state = random_state

	def fit(self, x: ArrayLike, y: ArrayLike | None = None) -> Self:
		"""Find the principal components of the samples."""
		self._fit(x)

		return self

	def fit_transform(self, x: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
		"""Fit to the samples and return their coordinates along the components."""
		scores = self._fit(x)

		return scores / self._scale if self.whiten else scores

	def transform(self, x: ArrayLike) -> np.ndarray:
		"""Coordinates of the samples along the components."""
		scores = (self._as_new_samples(x) - self.mean_) @ self.components_.T

		return scores / self._scale if self.whiten else scores

	def inverse_transform(self, x: ArrayLike) -> np.ndarray:
		"""Samples in the original features, from their coordinates along the components."""
		self._check_fitted()

		scores = as_matrix(x)
		if scores.shape[1] != self.n_components_:
			raise ValueError(f"Expected {self.n_components_} components, got {scores.shape[1]}")

		if self.whiten:
			scores = scores * self._scale

		return scores @ self.components_ + self.mean_

	def score(self, x: ArrayLike, y: ArrayLike | None = None) -> float:
		"""Average log-likelihood of the samples."""
		return float(self.score_samples(x).mean())

	def score_samples(self, x: ArrayLike) -> np.ndarray:
		"""Log-likelihood of each sample."""
		centered = self._as_new_samples(x) - self.mean_
		variance = self._model_variance()
		n_features = self.n_features_in_
		coordinates = centered @ self.components_.T
		distance = (coordinates**2 / variance).sum(axis=1)
		log_det = np.log(variance).sum()

		# Measuring what lies outside the components directly keeps a tiny noise variance accurate.
		if self.n_components_ < n_features:
			residual = centered - coordinates @ self.components_
			distance = distance + (residual**2).sum(axis=1) / self.noise_variance_
			log_det = log_det + (n_features - self.n_components_) * np.log(self.noise_variance_)

		return -(distance + log_det + n_features * math.log(2 * math.pi)) / 2

	def get_covariance(self) -> np.ndarray:
		"""Covariance of the samples."""
		self._check_fitted()
		eye = np.eye(self.n_features_in_, dtype=self.components_.dtype)

		return (self.components_.T * self._spread()) @ self.components_ + self.noise_variance_ * eye

	def get_precision(self) -> np.ndarray:
		"""Inverse of the covariance."""
		variance = self._model_variance()
		components = self.components_
		precision = (components.T / variance) @ components

		if self.n_components_ < self.n_features_in_:
			eye = np.eye(self.n_features_in_, dtype=components.dtype)
			precision = precision + (eye - components.T @ components) / self.noise_variance_

		return precision

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Output feature names, which are ``pca0``, ``pca1``, ..."""
		self._check_fitted()

		return self._numbered_names("pca", self.n_components_, input_features)

	def _fit(self, x: ArrayLike) -> np.ndarray:
		x = as_matrix(x, copy=as_flag("copy", self.copy))
		n_samples, n_features = x.shape
		if n_samples < 2:
			raise ValueError(f"PCA needs at least 2 samples, got {n_samples}")

		self._check_parameters(n_samples, n_features)
		solver = choose_solver(self.svd_solver, self.n_components, n_samples, n_features)
		mean = x.mean(axis=0)
		found = self._decompose(x, mean, solver)
		ratio = found.variances / found.total_variance
		n_components = count_components(self.n_components, found.variances, ratio, n_samples)

		self.n_components_ = n_components
		self.n_samples_ = n_samples
		self.mean_ = mean
		self.components_ = found.directions[:n_components]
		self.explained_variance_ = found.variances[:n_components]
		self.explained_variance_ratio_ = ratio[:n_components]
		self.singular_values_ = found.singular_values[:n_components]
		self.noise_variance_ = found.noise_variance(n_components)
		# Whitening a component with no real spread would only amplify rounding errors.
		spread = np.where(found.is_negligible(), 1, np.sqrt(found.variances))
		self._scale = spread[:n_components]
		self.n_features_in_ = n_features

		return found.coordinates(n_components)

	def _decompose(self, x: np.ndarray, mean: np.ndarray, solver: Solver) -> Decomposition:
		"""Decomposition of the samples, which all solvers but one center in place."""
		if solver == "covariance_eigh":
			return by_covariance(x - mean)
		if solver == "full":
			x -= mean
			return by_singular_values(x, np.linalg.svd(x, full_matrices=False), complete=True)

		rank = truncated_rank(self.n_components, solver, *x.shape)
		x -= mean

		return by_singular_values(x, self._truncated_svd(x, solver, rank), complete=False)

	def _spread(self) -> np.ndarray:
		spread = np.maximum(self.explained_variance_ - self.noise_variance_, 0)

		# With whitening the model is built from components scaled by their standard deviations.
		return spread * self.explained_variance_ if self.whiten else spread

	def _model_variance(self) -> np.ndarray:
		self._check_fitted()
		variance = self._spread() + self.noise_variance_
		# Without noise the components alone must span every feature with some spread.
		negligible = len(variance) * np.finfo(variance.dtype).eps * variance.max(initial=0)
		if self.noise_variance_ <= 0 and (
			self.n_components_ < self.n_features_in_ or np.any(variance <= negligible)
		):
			raise np.linalg.LinAlgError(
				"The covariance of the probabilistic model is singular, "
				f"with a noise variance of {self.noise_variance_}"
			)

		return variance

	def _truncated_svd(
		self, x: np.ndarray, solver: Solver, rank: int
	) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		rng = as_generator(self.random_state)
		if solver == "arpack":
			return partial_svd(x, rank, tol=self.tol, rng=rng)

		n_iter = self.iterated_power
		if n_iter == "auto":
			n_iter = 7 if rank < 0.1 * min(x.shape) else 4

		normalizer = self.power_iteration_normalizer
		if normalizer == "auto":
			normalizer = "none" if n_iter <= 2 else "LU"

		return randomized_svd(
			x, rank, n_oversamples=self.n_oversamples, n_iter=n_iter, normalizer=normalizer, rng=rng
		)

	def _check_parameters(self, n_samples: int, n_features: int) -> None:
		check_choice("svd_solver", self.svd_solver, get_args(Solver.__value__))
		check_choice(
			"power_iteration_normalizer",
			self.power_iteration_normalizer,
			("auto", "QR", "LU", "none"),
		)
		as_flag("whiten", self.whiten)
		as_real("tol", self.tol, low=0)
		as_integer("n_oversamples", self.n_oversamples, low=1)
		if isinstance(self.iterated_power, str):
			check_choice("iterated_power", self.iterated_power, ("auto",))
		else:
			as_integer("iterated_power", self.iterated_power, low=0)

		if self.n_components == "mle" and n_samples < n_features:
			raise ValueError(
				"n_components='mle' needs at least as many samples as features, "
				f"got {n_samples} samples and {n_features} features"
			)
