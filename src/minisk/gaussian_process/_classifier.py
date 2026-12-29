"""Gaussian process classification."""

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Classifier
from minisk._core.inputs import as_flag, as_integer
from minisk._core.labels import as_single_labels
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk.gaussian_process._gaussian_process import GaussianProcess, as_samples
from minisk.gaussian_process._laplace import LaplaceClassifier
from minisk.gaussian_process._multiclass import OneVsOne, OneVsRest
from minisk.gaussian_process._theta_search import Optimizer, starting_kernel
from minisk.gaussian_process.kernels import Kernel


class GaussianProcessClassifier(GaussianProcess, Classifier):
	"""Classification by the signs of functions whose covariance is a kernel."""

	base_estimator_: LaplaceClassifier | OneVsRest | OneVsOne
	n_classes_: int

	def __init__(
		self,
		kernel: Kernel | None = None,
		*,
		optimizer: Optimizer = "fmin_l_bfgs_b",
		n_restarts_optimizer: int = 0,
		max_iter_predict: int = 100,
		warm_start: bool = False,
		copy_x_train: bool = True,
		random_state: Seed = None,
		multi_class: Literal["one_vs_rest", "one_vs_one"] = "one_vs_rest",
	) -> None:
		self.kernel = kernel
		self.optimizer = optimizer
		self.n_restarts_optimizer = n_restarts_optimizer
		self.max_iter_predict = max_iter_predict
		self.warm_start = warm_start
		self.copy_x_train = copy_x_train
		self.random_state = random_state
		self.multi_class = multi_class

	def fit(self, x: ArrayLike, y: ArrayLike) -> Self:
		"""Find the most likely kernels and the function values given the labels."""
		check_choice("multi_class", self.multi_class, ("one_vs_rest", "one_vs_one"))
		max_iter = as_integer("max_iter_predict", self.max_iter_predict, low=1)
		warm_start = as_flag("warm_start", self.warm_start)
		rng = as_generator(self.random_state)
		copy = as_flag("copy_x_train", self.copy_x_train)
		samples = as_samples(x, starting_kernel(self.kernel), copy=copy)
		classes, codes = as_single_labels(y, len(samples))

		def separate(rows: np.ndarray | slice, positive: np.ndarray) -> LaplaceClassifier:
			classifier = LaplaceClassifier(
				starting_kernel(self.kernel),
				optimizer=self.optimizer,
				n_restarts=self.n_restarts_optimizer,
				max_iter=max_iter,
				warm_start=warm_start,
				rng=rng,
			)
			return classifier.fit(samples[rows], positive[rows])

		n_classes = len(classes)
		if n_classes == 2:
			fitted = separate(slice(None), codes == 1)
		elif self.multi_class == "one_vs_rest":
			fitted = OneVsRest([separate(slice(None), codes == k) for k in range(n_classes)])
		else:
			pairs = zip(*np.triu_indices(n_classes, 1), strict=True)
			fitted = OneVsOne(
				[separate((codes == i) | (codes == j), codes == j) for i, j in pairs], n_classes
			)

		self.base_estimator_ = fitted
		self.kernel_ = fitted.kernel_
		self.log_marginal_likelihood_value_ = fitted.log_marginal_likelihood_value_
		self.classes_, self.n_classes_ = classes, n_classes
		if samples.ndim == 2:
			self.n_features_in_ = samples.shape[1]

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Class of each sample."""
		samples = self._as_queries(x)

		return self.classes_[self.base_estimator_.predict(samples)]

	def predict_proba(self, x: ArrayLike) -> np.ndarray:
		"""Probability of each class."""
		samples = self._as_queries(x)

		return self.base_estimator_.predict_proba(samples)

	def latent_mean_and_variance(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		"""Mean and variance of the function whose sign separates two classes."""
		samples = self._as_queries(x)
		if not isinstance(self.base_estimator_, LaplaceClassifier):
			raise ValueError(f"There is one function only for 2 classes, got {self.n_classes_}")

		return self.base_estimator_.latent_mean_and_variance(samples)

	def log_marginal_likelihood(
		self,
		theta: ArrayLike | None = None,
		eval_gradient: bool = False,
		clone_kernel: bool = True,
	) -> float | tuple[float, np.ndarray]:
		"""Log likelihood of the labels under kernels with the given ``theta``, or its mean."""
		self._check_fitted()
		if theta is None:
			if eval_gradient:
				raise ValueError("The gradient needs a value of theta")
			return self.log_marginal_likelihood_value_

		value, gradient = self.base_estimator_.log_marginal_likelihood(
			theta, eval_gradient=eval_gradient, clone_kernel=clone_kernel
		)

		return (value, gradient) if eval_gradient else value
