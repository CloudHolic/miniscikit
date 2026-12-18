"""Principal component analysis."""

import math
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix
from minisk._core.parameters import check_at_least, check_counts
from minisk._core.random import Seed

type Solver = Literal["auto", "full", "covariance_eigh", "arpack", "randomized"]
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

	def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
		"""Find the principal components of the samples."""
		self._fit(X)

		return self

	def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
		"""Fit to the samples and return their coordinates along the components."""
		scores = self._fit(X)

		return scores / self._scale if self.whiten else scores

	def transform(self, X: ArrayLike) -> np.ndarray:
		"""Return the coordinates of the samples along the components."""
		scores = (self._as_new_samples(X) - self.mean_) @ self.components_.T

		return scores / self._scale if self.whiten else scores

	def inverse_transform(self, X: ArrayLike) -> np.ndarray:
		"""Map coordinates along the components back to the original features."""
		self._check_fitted()

		scores = as_matrix(X)
		if scores.shape[1] != self.n_components_:
			raise ValueError(f"Expected {self.n_components_} components, got {scores.shape[1]}")

		if self.whiten:
			scores = scores * self._scale

		return scores @ self.components_ + self.mean_

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Return the output feature names, which are ``pca0``, ``pca1``, ..."""
		self._check_fitted()

		if input_features is not None:
			names = np.asarray(input_features, dtype=object)
			if names.shape != (self.n_features_in_,):
				raise ValueError(f"Expected {self.n_features_in_} feature names, got {names.shape}")

		return np.array([f"pca{i}" for i in range(self.n_components_)], dtype=object)

	def _fit(self, X: ArrayLike) -> np.ndarray:
		X = as_matrix(X, copy=self.copy)
		n_samples, n_features = X.shape
		if n_samples < 2:
			raise ValueError(f"PCA needs at least 2 samples, got {n_samples}")

		self._check_parameters(n_samples, n_features)
		solver = _choose_solver(self.svd_solver, self.n_components, n_samples, n_features)
		self.mean_ = X.mean(axis=0)

		if solver == "covariance_eigh":
			# The input is left as it is, so the centered copy is also what gets projected.
			X = X - self.mean_
			eigenvalues, eigenvectors = np.linalg.eigh(X.T @ X / (n_samples - 1))
			rank = min(n_samples, n_features)

			# Rounding can make eigenvalues of a singular covariance slightly negative.
			variance = np.maximum(eigenvalues[::-1][:rank], 0)
			vt = eigenvectors[:, ::-1].T[:rank]
			singular_values = np.sqrt(variance * (n_samples - 1))
			u = None
		elif solver == "full":
			X -= self.mean_
			u, singular_values, vt = np.linalg.svd(X, full_matrices=False)
			variance = singular_values**2 / (n_samples - 1)
		else:
			raise NotImplementedError(f"svd_solver={solver!r} is not available yet")

		# The sign of each component is arbitrary, so make its largest entry positive.
		signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(axis=1)])
		vt = vt * signs[:, np.newaxis]
		ratio = variance / variance.sum()
		n_components = _count_components(self.n_components, variance, ratio, n_samples)

		# Whitening a component with no real spread would only amplify rounding errors.
		negligible = singular_values <= max(X.shape) * np.finfo(X.dtype).eps * singular_values[0]

		self.n_components_ = n_components
		self.n_samples_ = n_samples
		self.components_ = vt[:n_components]
		self.explained_variance_ = variance[:n_components]
		self.explained_variance_ratio_ = ratio[:n_components]
		self.singular_values_ = singular_values[:n_components]
		self._scale = np.where(negligible, 1, np.sqrt(variance))[:n_components]
		self.n_features_in_ = n_features

		if u is None:
			return X @ self.components_.T

		return (u * signs)[:, :n_components] * singular_values[:n_components]

	def _check_parameters(self, n_samples: int, n_features: int) -> None:
		if self.svd_solver not in ("auto", "full", "covariance_eigh", "arpack", "randomized"):
			raise ValueError(
				"svd_solver must be 'auto', 'full', 'covariance_eigh', 'arpack' or 'randomized', "
				f"got {self.svd_solver!r}"
			)

		if self.power_iteration_normalizer not in ("auto", "QR", "LU", "none"):
			raise ValueError(
				"power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none', "
				f"got {self.power_iteration_normalizer!r}"
			)

		check_at_least(0, tol=self.tol)
		check_counts(n_oversamples=self.n_oversamples)

		power = self.iterated_power
		if power != "auto" and (not isinstance(power, int | np.integer) or power < 0):
			raise ValueError(
				f"iterated_power must be 'auto' or a non-negative integer, got {power!r}"
			)

		if self.n_components == "mle" and n_samples < n_features:
			raise ValueError(
				"n_components='mle' needs at least as many samples as features, "
				f"got {n_samples} samples and {n_features} features"
			)


def _choose_solver(
	svd_solver: Solver, n_components: float | str | None, n_samples: int, n_features: int
) -> Solver:
	if svd_solver != "auto":
		return svd_solver

	if n_features <= 1000 and n_samples >= 10 * n_features:
		return "covariance_eigh"

	limit = 0.8 * min(n_samples, n_features)
	few = isinstance(n_components, int | np.integer) and 1 <= n_components < limit
	if max(n_samples, n_features) > 500 and few:
		return "randomized"

	return "full"


def _count_components(
	n_components: float | str | None, variance: np.ndarray, ratio: np.ndarray, n_samples: int
) -> int:
	limit = len(ratio)
	if n_components is None:
		return limit

	if n_components == "mle":
		return _minka_dimension(variance.astype(np.float64), n_samples)

	if isinstance(n_components, float):
		if not 0 < n_components < 1:
			raise ValueError(f"A float n_components must be in (0, 1), got {n_components!r}")

		return min(int(np.searchsorted(ratio.cumsum(), n_components, side="right")) + 1, limit)

	if not isinstance(n_components, int | np.integer) or not 0 <= n_components <= limit:
		raise ValueError(
			f"n_components must be None, 'mle', a float in (0, 1) or an int from 0 to {limit}, "
			f"got {n_components!r}"
		)

	return int(n_components)


def _minka_dimension(spectrum: np.ndarray, n_samples: int) -> int:
	"""The dimension whose Laplace-approximated evidence is the largest (Minka, 2000)."""
	evidence = [_log_evidence(spectrum, n_samples, rank) for rank in range(1, len(spectrum))]

	return int(np.argmax([-np.inf, *evidence]))


def _log_evidence(spectrum: np.ndarray, n_samples: int, rank: int) -> float:
	n_features = len(spectrum)
	# An exactly low-rank spectrum would otherwise give a zero noise variance.
	noise = max(float(spectrum[rank:].mean()), 1e-15)
	if spectrum[rank - 1] <= noise:
		return -math.inf

	kept = spectrum[:rank]
	sizes = n_features - np.arange(rank)
	log_prior = -rank * math.log(2) + sum(
		math.lgamma(size / 2) - size / 2 * math.log(math.pi) for size in sizes
	)
	log_likelihood = -n_samples / 2 * (np.log(kept).sum() + (n_features - rank) * math.log(noise))

	inverse = 1 / np.concatenate([kept, np.full(n_features - rank, noise)])
	rows, cols = np.triu_indices(n_features, 1)
	rows, cols = rows[rows < rank], cols[rows < rank]
	curvature = (inverse[cols] - inverse[rows]) * (spectrum[rows] - spectrum[cols]) * n_samples
	n_parameters = n_features * rank - rank * (rank + 1) / 2

	return float(
		log_prior
		+ log_likelihood
		+ (n_parameters + rank) / 2 * math.log(2 * math.pi)
		- np.log(curvature).sum() / 2
		- rank / 2 * math.log(n_samples)
	)
