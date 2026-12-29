"""What regression and classification with Gaussian processes have in common."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_matrix
from minisk.exceptions import NotFittedError
from minisk.gaussian_process.kernels import Kernel


class GaussianProcess(Estimator):
	"""An estimator of functions whose covariance is a kernel."""

	kernel_: Kernel
	log_marginal_likelihood_value_: float

	def _check_fitted(self) -> None:
		# A kernel may take samples that have no features to count.
		if not hasattr(self, "kernel_"):
			raise NotFittedError(f"{type(self).__name__} is not fitted yet, call fit first")

	def _as_queries(self, x: ArrayLike) -> np.ndarray:
		"""Samples at which the fitted functions are asked for."""
		self._check_fitted()
		if self.kernel_.requires_vector_input:
			return self._as_new_samples(x)

		return as_samples(x, self.kernel_)


def as_samples(x: ArrayLike, kernel: Kernel, *, copy: bool = False) -> np.ndarray:
	"""Convert the input to a matrix, or to any array if the kernel takes other samples."""
	if kernel.requires_vector_input:
		return as_matrix(x, copy=copy)

	return np.array(x) if copy else np.asarray(x)
