"""What regression and classification with Gaussian processes have in common."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix
from minisk.gaussian_process.kernels import Kernel


class GaussianProcess(Estimator, ABC):
	"""An estimator of functions whose covariance is a kernel."""

	kernel_: Kernel
	log_marginal_likelihood_value_: float
	# A kernel may take samples that have no features to count.
	_fitted_attribute = "kernel_"

	def log_marginal_likelihood(
		self,
		theta: ArrayLike | None = None,
		eval_gradient: bool = False,
		clone_kernel: bool = True,
	) -> float | tuple[float, np.ndarray]:
		"""Log likelihood of the training data given ``theta``, or its mean over the kernels."""
		self._check_fitted()
		if theta is None:
			if eval_gradient:
				raise ValueError("The gradient needs a value of theta")
			return self.log_marginal_likelihood_value_

		value, gradient = self._likelihood_at(
			theta, eval_gradient=eval_gradient, clone_kernel=clone_kernel
		)

		return (value, gradient) if eval_gradient else value

	@abstractmethod
	def _likelihood_at(
		self, theta: ArrayLike, *, eval_gradient: bool, clone_kernel: bool
	) -> tuple[float, np.ndarray]:
		"""Log likelihood and its gradient, which is empty unless asked for."""

	def _as_queries(self, x: ArrayLike) -> np.ndarray:
		"""Samples at which the fitted functions are asked for."""
		self._check_fitted()
		if self.kernel_.requires_vector_input:
			return self._as_new_samples(x)

		return as_samples(x, self.kernel_)


def as_samples(x: ArrayLike, kernel: Kernel, *, copy: bool = False) -> np.ndarray:
	"""The input as a matrix, or as any array if the kernel takes other samples."""
	if kernel.requires_vector_input:
		return as_matrix(x, copy=copy)

	return np.array(x) if copy else np.asarray(x)
