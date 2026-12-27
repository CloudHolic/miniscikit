"""Base class of the support vector machines with a kernel."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.blocks import row_blocks
from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_matrix, as_real
from minisk._core.parameters import check_choice
from minisk.exceptions import ConvergenceWarning, NotFittedError
from minisk.svm._kernel_tables import Formula, FormulaName, FormulaTable, KernelTable, MatrixTable
from minisk.svm._sequential_optimization import Options, Problem, optimize

type KernelFunction = Callable[[Any, Any], ArrayLike]
type Kernel = FormulaName | Literal["precomputed"] | KernelFunction
type Gamma = float | Literal["scale", "auto"]


@dataclass(frozen=True)
class Training:
	"""Samples to fit to, and the kernels between them."""

	samples: np.ndarray
	formula: Formula | None
	table: KernelTable


@dataclass(frozen=True)
class SupportVectors:
	"""The samples that matter, with a row of coefficients per decision they take part in."""

	indices: np.ndarray
	counts: np.ndarray
	coefficients: np.ndarray
	intercepts: np.ndarray


class KernelMachine(Estimator):
	"""A model whose decisions are weighted sums of the kernels with some training samples."""

	support_: np.ndarray
	support_vectors_: np.ndarray
	n_support_: np.ndarray
	dual_coef_: np.ndarray
	intercept_: np.ndarray
	fit_status_: int
	shape_fit_: tuple[int, ...]

	def __init__(
		self,
		*,
		kernel: Kernel,
		degree: int,
		gamma: Gamma,
		coef0: float,
		tol: float,
		shrinking: bool,
		cache_size: float,
		max_iter: int,
	) -> None:
		self.kernel = kernel
		self.degree = degree
		self.gamma = gamma
		self.coef0 = coef0
		self.tol = tol
		self.shrinking = shrinking
		self.cache_size = cache_size
		self.max_iter = max_iter

	@property
	def coef_(self) -> np.ndarray:
		"""Weights of the features in each decision, which only the linear kernel has."""
		if self.kernel != "linear":
			raise AttributeError('Only kernel="linear" has coef_')

		weights = self._decision_coefficients() @ self.support_vectors_
		weights.flags.writeable = False

		return weights

	def _options(self) -> Options:
		return Options(
			tol=as_real("tol", self.tol, low=0, open_low=True),
			max_iter=as_integer("max_iter", self.max_iter, low=-1),
			shrinking=as_flag("shrinking", self.shrinking),
			cache_size=as_real("cache_size", self.cache_size, low=0, open_low=True),
		)

	def _as_training(self, x: ArrayLike) -> Training:
		degree = as_integer("degree", self.degree, low=0)
		coef0 = as_real("coef0", self.coef0)
		if isinstance(self.gamma, str):
			check_choice("gamma", self.gamma, ("scale", "auto"))
		else:
			as_real("gamma", self.gamma, low=0)

		if callable(self.kernel):
			samples = np.array(x)
			matrix = _function_kernels(self.kernel, samples, samples)
			return Training(samples, None, MatrixTable(_checked(matrix)))

		names = get_args(FormulaName.__value__)
		check_choice("kernel", self.kernel, (*names, "precomputed"))
		samples = as_matrix(x).astype(np.float64, copy=False)
		if self.kernel == "precomputed":
			return Training(samples, None, MatrixTable(_checked(samples)))

		formula = Formula(self.kernel, self._gamma_for(samples), coef0, degree)
		table = FormulaTable(formula, samples)
		if not np.isfinite(table.diagonal()).all():
			raise ValueError("The kernels are not finite, try to scale the features")

		return Training(samples, formula, table)

	def _gamma_for(self, x: np.ndarray) -> float:
		if self.gamma == "auto":
			return 1 / x.shape[1]
		if self.gamma == "scale":
			variance = x.var()
			return float(1 / (x.shape[1] * variance)) if variance > 0 else 1.0

		return float(self.gamma)

	def _fit_together(self, training: Training, rows: np.ndarray, problem: Problem) -> int:
		"""Number of steps to solve one problem for the samples in ``rows``."""
		solution = optimize(problem, training.table.take(rows), self._options())
		support = np.flatnonzero(solution.coefficients)
		self._store(
			training,
			SupportVectors(
				rows[support],
				np.array([len(support)]),
				solution.coefficients[np.newaxis, support],
				np.array([solution.levels.mean()]),
			),
			converged=solution.converged,
		)

		return solution.n_iter

	def _store(self, training: Training, vectors: SupportVectors, *, converged: bool) -> None:
		self.support_ = vectors.indices.astype(np.int32)
		self.n_support_ = vectors.counts.astype(np.int32)
		self.dual_coef_ = vectors.coefficients
		self.intercept_ = vectors.intercepts
		self.fit_status_ = 0 if converged else 1
		self.shape_fit_ = training.samples.shape
		self._formula = training.formula
		self._function_samples = training.samples if callable(self.kernel) else np.empty(0)
		self.support_vectors_ = np.empty((0, 0))
		if training.formula is not None:
			self.support_vectors_ = training.samples[self.support_]
		if training.samples.ndim == 2:
			self.n_features_in_ = training.samples.shape[1]

		if not converged:
			warn_caller(
				f"The solver stopped after {self.max_iter} steps, try to scale the features",
				ConvergenceWarning,
			)

	def _decision_coefficients(self) -> np.ndarray:
		self._check_fitted()

		return self.dual_coef_

	def _decisions(self, x: ArrayLike) -> np.ndarray:
		weights = self._decision_coefficients().T
		if callable(self.kernel):
			kernels = _function_kernels(self.kernel, np.asarray(x), self._function_samples)
			return kernels[:, self.support_] @ weights + self.intercept_

		samples = self._as_new_samples(x).astype(np.float64, copy=False)
		if self._formula is None:
			return samples[:, self.support_] @ weights + self.intercept_

		decisions = np.empty((len(samples), weights.shape[1]))
		for rows in row_blocks(len(samples), max(1, len(self.support_vectors_))):
			decisions[rows] = self._formula.between(samples[rows], self.support_vectors_) @ weights

		return decisions + self.intercept_

	def _check_fitted(self) -> None:
		# A kernel function may take samples that have no features to count.
		if not hasattr(self, "support_"):
			raise NotFittedError(f"{type(self).__name__} is not fitted yet, call fit first")


def _function_kernels(kernel: KernelFunction, a: np.ndarray, b: np.ndarray) -> np.ndarray:
	kernels = as_matrix(kernel(a, b)).astype(np.float64, copy=False)
	if kernels.shape != (len(a), len(b)):
		raise ValueError(
			f"kernel must return an array of shape {(len(a), len(b))}, got {kernels.shape}"
		)

	return kernels


def _checked(matrix: np.ndarray) -> np.ndarray:
	if matrix.shape[0] != matrix.shape[1]:
		raise ValueError(f"The kernels must form a square matrix, got shape {matrix.shape}")
	# Rounding may leave a little asymmetry even in the kernels of real samples.
	if (np.abs(matrix - matrix.T) > 1e-5 * np.abs(matrix).max()).any():
		raise ValueError("The kernels must form a symmetric matrix")

	return matrix
