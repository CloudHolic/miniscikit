"""Detection of samples unlike most others."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_nonnegative_weights, as_real
from minisk.svm._kernel_machine import Gamma, Kernel, KernelMachine
from minisk.svm._problems import one_class


class OneClassSVM(KernelMachine):
	"""Outlier detector that encloses all but a share of the samples."""

	n_iter_: int
	offset_: np.ndarray

	def __init__(
		self,
		*,
		kernel: Kernel = "rbf",
		degree: int = 3,
		gamma: Gamma = "scale",
		coef0: float = 0.0,
		tol: float = 1e-3,
		nu: float = 0.5,
		shrinking: bool = True,
		cache_size: float = 200,
		max_iter: int = -1,
	) -> None:
		super().__init__(
			kernel=kernel,
			degree=degree,
			gamma=gamma,
			coef0=coef0,
			tol=tol,
			shrinking=shrinking,
			cache_size=cache_size,
			max_iter=max_iter,
		)
		self.nu = nu

	def fit(
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> Self:
		"""Find the support vectors, which are the samples outside or at the boundary."""
		nu = as_real("nu", self.nu, low=0, high=1, open_low=True)
		training = self._as_training(x)
		weights = as_nonnegative_weights(sample_weight, len(training.samples), allow_scalar=True)

		rows = np.flatnonzero(weights)
		self.n_iter_ = self._fit_together(training, rows, one_class(weights[rows], nu))
		self.offset_ = -self.intercept_
		self._warn_unless_converged()

		return self

	def fit_predict(
		self, x: ArrayLike, y: ArrayLike | None = None, sample_weight: ArrayLike | None = None
	) -> np.ndarray:
		"""Fit to the samples and return 1 for those inside the boundary, -1 for the others."""
		return self.fit(x, y, sample_weight).predict(x)

	def decision_function(self, x: ArrayLike) -> np.ndarray:
		"""Signed distance to the boundary, positive inside."""
		return self._decisions(x)[:, 0]

	def score_samples(self, x: ArrayLike) -> np.ndarray:
		"""Distance to the boundary before the offset is subtracted."""
		return self.decision_function(x) + self.offset_

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""1 for the samples inside the boundary, -1 for the others."""
		return np.where(self.decision_function(x) > 0, 1, -1)
