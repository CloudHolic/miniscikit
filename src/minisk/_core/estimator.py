"""Base classes of all estimators."""

import inspect
from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix
from minisk.exceptions import NotFittedError


class Estimator:
	"""An object configured by its constructor parameters and fitted to data.

	Subclasses store every parameter unmodified under its own name, and set ``n_features_in_``
	when fitted.
	"""

	n_features_in_: int

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Return the parameters, including those of nested estimators if ``deep`` is True."""
		params = {name: getattr(self, name) for name in _parameters(self)}

		if deep:
			for name, value in list(params.items()):
				if isinstance(value, Estimator):
					params |= {f"{name}__{key}": inner for key, inner in value.get_params().items()}

		return params

	def set_params(self, **params: Any) -> Self:
		"""Set parameters, addressing those of nested estimators as ``<name>__<parameter>``."""
		# Sorting puts a nested estimator before its own parameters.
		for key in sorted(params):
			name, separator, inner_key = key.partition("__")
			if name not in _parameters(self):
				raise ValueError(f"{type(self).__name__} has no parameter {name!r}")

			if separator:
				getattr(self, name).set_params(**{inner_key: params[key]})
			else:
				setattr(self, name, params[key])

		return self

	def __repr__(self) -> str:
		# Comparing by repr avoids the elementwise equality of array parameters.
		changed = [
			f"{name}={getattr(self, name)!r}"
			for name, parameter in _parameters(self).items()
			if repr(getattr(self, name)) != repr(parameter.default)
		]

		return f"{type(self).__name__}({', '.join(changed)})"

	def _check_fitted(self) -> None:
		if not hasattr(self, "n_features_in_"):
			raise NotFittedError(f"{type(self).__name__} is not fitted yet, call fit first")

	def _as_new_samples(
		self, values: ArrayLike, *, allow_nan: bool = False, copy: bool = False
	) -> np.ndarray:
		"""Convert samples given after fitting, which must have the features seen by ``fit``."""
		self._check_fitted()

		samples = as_matrix(values, allow_nan=allow_nan, copy=copy)
		if samples.shape[1] != self.n_features_in_:
			raise ValueError(f"Expected {self.n_features_in_} features, got {samples.shape[1]}")

		return samples


class Transformer(Estimator, ABC):
	"""An estimator that maps samples to a new representation."""

	@abstractmethod
	def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
		"""Learn the transformation from the samples."""

	@abstractmethod
	def transform(self, X: ArrayLike) -> np.ndarray:
		"""Apply the learned transformation."""

	def fit_transform(
		self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
	) -> np.ndarray:
		"""Fit to the samples and return them transformed."""
		return self.fit(X, y, **fit_params).transform(X)


def _parameters(estimator: Estimator) -> dict[str, inspect.Parameter]:
	return dict(sorted(inspect.signature(type(estimator)).parameters.items()))
