"""Base classes shared by all estimators."""

import inspect
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk.utils.validation import check_is_fitted


class BaseEstimator:
	"""Base class providing parameter access and a readable representation.

	Subclasses must name every parameter in ``__init__`` and store it unmodified under that name.
	"""

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Return the parameters, including those of nested estimators if ``deep`` is True."""
		params: dict[str, Any] = {}
		for name in sorted(inspect.signature(type(self)).parameters):
			value = getattr(self, name)
			if deep and isinstance(value, BaseEstimator):
				params |= {f"{name}__{key}": nested for key, nested in value.get_params().items()}
			params[name] = value

		return params

	def set_params(self, **params: Any) -> Self:
		"""Set parameters, addressing those of nested estimators as ``<name>__<parameter>``."""
		valid_names = self.get_params(deep=False).keys()
		nested_params: defaultdict[str, dict[str, Any]] = defaultdict(dict)

		for key, value in params.items():
			name, separator, nested_name = key.partition("__")
			if name not in valid_names:
				raise ValueError(f"Invalid parameter {name!r} for {type(self).__name__}")

			if separator:
				nested_params[name][nested_name] = value
			else:
				setattr(self, name, value)

		for name, nested in nested_params.items():
			getattr(self, name).set_params(**nested)

		return self

	def __repr__(self) -> str:
		signature = inspect.signature(type(self)).parameters
		# Comparing by repr avoids the elementwise equality of array parameters.
		changed = [
			f"{name}={value!r}"
			for name, value in self.get_params(deep=False).items()
			if repr(value) != repr(signature[name].default)
		]

		return f"{type(self).__name__}({', '.join(changed)})"


class _Transformer(Protocol):
	@property
	def fit(self) -> Callable[..., Any]: ...

	@property
	def transform(self) -> Callable[..., np.ndarray]: ...


class TransformerMixin:
	"""Mixin adding ``fit_transform`` to transformers."""

	def fit_transform(
		self: _Transformer, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
	) -> np.ndarray:
		"""Fit to the data, then transform it."""
		return self.fit(X, y, **fit_params).transform(X)


class OneToOneFeatureMixin:
	"""Mixin for transformers whose output features correspond one-to-one to the input features."""

	n_features_in_: int

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Return the output feature name, which are ``x0``, ``x1``, ... by default."""
		check_is_fitted(self)
		if input_features is None:
			return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

		names = np.asarray(input_features, dtype=object)
		if len(names) != self.n_features_in_:
			raise ValueError(f"Expected {self.n_features_in_} feature names, got {len(names)}")

		return names
