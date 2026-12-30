"""Base of the Gradient Boosting estimators."""

from abc import abstractmethod
from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator, ProbabilityClassifier
from minisk._core.inputs import as_flag
from minisk._losses.loss import Loss


class BoostedTrees(Estimator):
	"""An estimator that adds up trees round by round into raw scores."""

	warm_start: bool

	@property
	@abstractmethod
	def _loss(self) -> Loss:
		"""Loss of the raw scores."""

	@abstractmethod
	def _raw(self, x: ArrayLike) -> np.ndarray:
		"""Raw scores, one column per output."""

	@abstractmethod
	def _staged_raw(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Raw scores after each round."""

	def _continues(self) -> bool:
		return as_flag("warm_start", self.warm_start) and self._is_fitted()


class BoostedTreesClassifier(ProbabilityClassifier, BoostedTrees):
	"""A classifier whose raw scores add up over the trees."""

	# Whether a raw score of 0 means the second of 2 classes.
	_zero_is_second: bool

	def decision_function(self, x: ArrayLike) -> np.ndarray:
		"""Raw score of each class, or of the second class alone if there are 2."""
		return _decisions(self._raw(x))

	def staged_decision_function(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Raw scores after each round."""
		for raw in self._staged_raw(x):
			yield _decisions(raw)

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Most probable class of each sample."""
		return self._predicted(self._raw(x))

	def staged_predict(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Most probable classes after each round."""
		for raw in self._staged_raw(x):
			yield self._predicted(raw)

	def predict_proba(self, x: ArrayLike) -> np.ndarray:
		"""Probability of each class."""
		return self._probabilities(self._raw(x))

	def staged_predict_proba(self, x: ArrayLike) -> Iterator[np.ndarray]:
		"""Probabilities of the classes after each round."""
		for raw in self._staged_raw(x):
			yield self._probabilities(raw)

	def _predicted(self, raw: np.ndarray) -> np.ndarray:
		classes = np.asarray(self.classes_)
		if raw.shape[1] > 1:
			return classes[raw.argmax(axis=1)]

		is_second = raw[:, 0] >= 0 if self._zero_is_second else raw[:, 0] > 0

		return classes[is_second.astype(np.intp)]

	def _probabilities(self, raw: np.ndarray) -> np.ndarray:
		predicted = self._loss.inverse_link(raw)

		return predicted if raw.shape[1] > 1 else np.hstack([1 - predicted, predicted])


def _decisions(raw: np.ndarray) -> np.ndarray:
	return raw[:, 0] if raw.shape[1] == 1 else raw
