"""Base classes of all estimators."""

import inspect
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_columns, as_matrix, as_weights
from minisk._core.labels import as_labels
from minisk._core.scores import matches, r2
from minisk.exceptions import NotFittedError


class Estimator:
	"""An object configured by its constructor parameters and fitted to data."""

	n_features_in_: int

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Parameters including those of nested estimators if ``deep`` is True."""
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
		self,
		values: ArrayLike,
		*,
		allow_nan: bool = False,
		allow_infinity: bool = False,
		copy: bool = False,
	) -> np.ndarray:
		self._check_fitted()

		samples = as_matrix(values, allow_nan=allow_nan, allow_infinity=allow_infinity, copy=copy)
		if samples.shape[1] != self.n_features_in_:
			raise ValueError(f"Expected {self.n_features_in_} features, got {samples.shape[1]}")

		return samples


class Classifier(Estimator):
	"""An estimator that assigns each sample one of the classes seen in fitting."""

	classes_: np.ndarray | list[np.ndarray]

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Class of each sample, with one column per output if there are several."""
		raise NotImplementedError

	def score(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
		"""Weighted fraction of samples whose labels are all predicted correctly."""
		correct = matches(as_labels(y), self.predict(x))

		return float(np.average(correct, weights=as_weights(sample_weight, len(correct))))


class ProbabilityClassifier(Classifier):
	"""A classifier that predicts the most probable class."""

	def predict_proba(self, x: ArrayLike) -> np.ndarray | list[np.ndarray]:
		"""Probability of each class, as one array per output if there are several."""
		raise NotImplementedError

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Most probable class of each sample, with one column per output if there are several."""
		probabilities, classes = self.predict_proba(x), self.classes_
		if isinstance(classes, list):
			labels = [c[p.argmax(axis=1)] for c, p in zip(classes, probabilities, strict=True)]
			return np.stack(labels, axis=1)

		return classes[np.asarray(probabilities).argmax(axis=1)]


class LogProbabilityClassifier(ProbabilityClassifier):
	"""A classifier that also gives the logarithm of its class probabilities."""

	def predict_log_proba(self, x: ArrayLike) -> np.ndarray | list[np.ndarray]:
		"""Log of class probabilities given by ``predict_proba``."""
		probabilities = self.predict_proba(x)
		if isinstance(probabilities, list):
			return [np.log(output) for output in probabilities]

		return np.log(probabilities)


class Regressor(Estimator):
	"""An estimator that predicts real-valued targets."""

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Predicted targets, with one column per output if there are several."""
		raise NotImplementedError

	def score(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
		"""Weighted coefficient of determination, averaged over the outputs."""
		truth, predicted = as_columns(y), as_columns(self.predict(x))

		return r2(truth, predicted, as_weights(sample_weight, len(truth)))


def _parameters(estimator: Estimator) -> dict[str, inspect.Parameter]:
	return dict(sorted(inspect.signature(type(estimator)).parameters.items()))
