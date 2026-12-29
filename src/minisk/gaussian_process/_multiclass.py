"""Classifiers of two classes joined into one for more."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.votes import class_scores
from minisk.gaussian_process._laplace import LaplaceClassifier
from minisk.gaussian_process.kernels import CompoundKernel


class JoinedClassifiers(ABC):
	"""Classifiers of two classes, each with its own kernel."""

	def __init__(self, classifiers: list[LaplaceClassifier]) -> None:
		self._classifiers = classifiers
		self.kernel_ = CompoundKernel([each.kernel_ for each in classifiers])
		self.log_marginal_likelihood_value_ = float(
			np.mean([each.log_marginal_likelihood_value_ for each in classifiers])
		)

	@abstractmethod
	def predict(self, samples: np.ndarray) -> np.ndarray:
		"""Number of the class of each sample."""

	@abstractmethod
	def predict_proba(self, samples: np.ndarray) -> np.ndarray:
		"""Probability of each class."""

	def log_marginal_likelihood(
		self, theta: ArrayLike, *, eval_gradient: bool, clone_kernel: bool
	) -> tuple[float, np.ndarray]:
		"""Mean log likelihood under one ``theta`` for all classifiers or one after another."""
		if eval_gradient:
			raise NotImplementedError("The gradient exists only for two classes")

		values, n_classifiers = np.asarray(theta, dtype=np.float64), len(self._classifiers)
		n_dims = self.kernel_.n_dims // n_classifiers
		if values.shape == (n_dims,):
			values = np.tile(values, n_classifiers)
		elif values.shape != (n_dims * n_classifiers,):
			raise ValueError(
				f"theta must have {n_dims} or {n_dims * n_classifiers} values, "
				f"got shape {values.shape}"
			)

		likelihoods = [
			each.log_marginal_likelihood(part, eval_gradient=False, clone_kernel=clone_kernel)[0]
			for each, part in zip(
				self._classifiers, values.reshape(n_classifiers, n_dims), strict=True
			)
		]
		return float(np.mean(likelihoods)), np.empty(0)

	def _positive(self, samples: np.ndarray) -> np.ndarray:
		return np.stack([each.predict_proba(samples)[:, 1] for each in self._classifiers], axis=1)


class OneVsRest(JoinedClassifiers):
	"""One classifier for each class, which separates it from all others."""

	def predict(self, samples: np.ndarray) -> np.ndarray:
		"""Number of the most probable class of each sample."""
		return self._positive(samples).argmax(axis=1)

	def predict_proba(self, samples: np.ndarray) -> np.ndarray:
		"""Probability of each class, scaled to a sum of 1."""
		positive = self._positive(samples)

		return positive / positive.sum(axis=1, keepdims=True)


class OneVsOne(JoinedClassifiers):
	"""One classifier for each pair of classes, the second of which is the positive one."""

	def __init__(self, classifiers: list[LaplaceClassifier], n_classes: int) -> None:
		super().__init__(classifiers)
		self._n_classes = n_classes

	def predict(self, samples: np.ndarray) -> np.ndarray:
		"""Number of the class that wins the most pairs."""
		# Even odds go to the first class of the pair, as they do between two classes.
		decisions = np.nextafter(0.5, 1) - self._positive(samples)

		return class_scores(decisions, self._n_classes).argmax(axis=1)

	def predict_proba(self, samples: np.ndarray) -> np.ndarray:
		"""Not available, since the pairs do not give probabilities of all classes."""
		raise ValueError('multi_class="one_vs_one" gives no probabilities, use "one_vs_rest"')
