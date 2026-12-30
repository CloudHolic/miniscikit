"""Support vector regression."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import as_flat, as_nonnegative_weights, as_real, as_vector
from minisk.svm._kernel_machine import Gamma, Kernel, KernelMachine
from minisk.svm._problems import nu_regression, regression
from minisk.svm._sequential_optimization import Problem


class KernelRegressor(KernelMachine, Regressor, ABC):
	"""A regressor that ignores errors up to some width."""

	n_iter_: int

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the support vectors, which are the samples outside the width or at its edge."""
		training = self._as_training(x)
		targets = as_vector(as_flat(y), len(training.samples))
		weights = as_nonnegative_weights(sample_weight, len(targets), allow_scalar=True)

		rows = np.flatnonzero(weights)
		problem = self._problem(targets[rows], weights[rows])
		self.n_iter_ = self._fit_together(training, rows, problem)
		self._warn_unless_converged()

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Predicted target of each sample."""
		return self._decisions(x)[:, 0]

	@abstractmethod
	def _problem(self, targets: np.ndarray, weights: np.ndarray) -> Problem: ...


class SVR(KernelRegressor):
	"""Support vector regressor that ignores errors up to ``epsilon``."""

	def __init__(
		self,
		*,
		kernel: Kernel = "rbf",
		degree: int = 3,
		gamma: Gamma = "scale",
		coef0: float = 0.0,
		tol: float = 1e-3,
		c: float = 1.0,
		epsilon: float = 0.1,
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
		self.c = c
		self.epsilon = epsilon

	def _problem(self, targets: np.ndarray, weights: np.ndarray) -> Problem:
		penalty = as_real("c", self.c, low=0, open_low=True, allow_infinity=True)

		return regression(targets, penalty * weights, as_real("epsilon", self.epsilon, low=0))


class NuSVR(KernelRegressor):
	"""Support vector regressor with a bound on the share of samples with larger errors."""

	def __init__(
		self,
		*,
		nu: float = 0.5,
		c: float = 1.0,
		kernel: Kernel = "rbf",
		degree: int = 3,
		gamma: Gamma = "scale",
		coef0: float = 0.0,
		shrinking: bool = True,
		tol: float = 1e-3,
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
		self.c = c

	def _problem(self, targets: np.ndarray, weights: np.ndarray) -> Problem:
		penalty = as_real("c", self.c, low=0, open_low=True)
		nu = as_real("nu", self.nu, low=0, high=1, open_low=True)

		return nu_regression(targets, penalty * weights, nu)
