"""Base classes of all estimators."""

from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.configurable import Configurable, constructor_parameters
from minisk._core.inputs import as_columns, as_feature_names, as_matrix, as_weights
from minisk._core.labels import as_labels
from minisk._core.scores import matches, r2
from minisk.exceptions import NotFittedError


class Estimator(Configurable):
	"""A configurable object that is fitted to data."""

	n_features_in_: int
	_fitted_attribute = "n_features_in_"

	def __repr__(self) -> str:
		# Comparing by repr avoids the elementwise equality of array parameters.
		changed = [
			f"{name}={getattr(self, name)!r}"
			for name, parameter in constructor_parameters(self).items()
			if repr(getattr(self, name)) != repr(parameter.default)
		]

		return f"{type(self).__name__}({', '.join(changed)})"

	def _is_fitted(self) -> bool:
		return hasattr(self, self._fitted_attribute)

	@contextmanager
	def _restored_on_error(self) -> Generator[None]:
		before = dict(vars(self))
		try:
			yield
		except BaseException:
			vars(self).clear()
			vars(self).update(before)
			raise

	def _check_fitted(self) -> None:
		if not self._is_fitted():
			raise NotFittedError(f"{type(self).__name__} is not fitted yet, call fit first")

	def _numbered_names(
		self, prefix: str, count: int, input_features: ArrayLike | None
	) -> np.ndarray:
		"""Names of ``count`` outputs that do not depend on the names of the features."""
		self._check_fitted()
		as_feature_names(input_features, self.n_features_in_)

		return np.array([f"{prefix}{i}" for i in range(count)], dtype=object)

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
