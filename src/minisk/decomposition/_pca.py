"""Principal component analysis."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix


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
		n_components: float | None = None,
		*,
		copy: bool = True,
		whiten: bool = False,
	) -> None:
		self.n_components = n_components
		self.copy = copy
		self.whiten = whiten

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
		"""Learn the components and return the scores of the samples, which ``X`` may become."""
		X = as_matrix(X, copy=self.copy)
		n_samples, n_features = X.shape
		if n_samples < 2:
			raise ValueError(f"PCA needs at least 2 samples, got {n_samples}")

		self.mean_ = X.mean(axis=0)
		X -= self.mean_
		u, singular_values, vt = np.linalg.svd(X, full_matrices=False)
		# The sign of each component is arbitrary, so make its largest entry positive.
		signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(axis=1)])
		u, vt = u * signs, vt * signs[:, np.newaxis]

		variance = singular_values**2 / (n_samples - 1)
		ratio = variance / variance.sum()
		n_components = _count_components(self.n_components, ratio)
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

		return u[:, :n_components] * singular_values[:n_components]


def _count_components(n_components: float | None, ratio: np.ndarray) -> int:
	"""Return how many components to keep, given a count or a share of the variance."""
	limit = len(ratio)
	if n_components is None:
		return limit

	if isinstance(n_components, float):
		if not 0 < n_components < 1:
			raise ValueError(f"A float n_components must be in (0, 1), got {n_components!r}")

		return min(int(np.searchsorted(ratio.cumsum(), n_components, side="right")) + 1, limit)

	if not isinstance(n_components, int | np.integer) or not 0 <= n_components <= limit:
		raise ValueError(
			f"n_components must be None, a float in (0, 1) or an int from 0 to {limit}, "
			f"got {n_components!r}"
		)

	return int(n_components)
