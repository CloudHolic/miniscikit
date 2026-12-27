"""Logistic regression."""

from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.class_weights import OutputClassWeight, class_sample_weights
from minisk._core.estimator import LogProbabilityClassifier
from minisk._core.inputs import (
	as_flag,
	as_integer,
	as_matrix,
	as_nonnegative_weights,
	as_real,
)
from minisk._core.labels import as_class_codes
from minisk._core.numeric import sigmoid, softmax
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._optimize.minimum import Minimum
from minisk.exceptions import ConvergenceWarning, DataConversionWarning
from minisk.linear_model._logistic_objective import LogisticObjective
from minisk.linear_model._logistic_solvers import (
	solve_averaged_gradient,
	solve_lbfgs,
	solve_newton_cholesky,
	solve_newton_descent,
)
from minisk.linear_model._newton import minimize_newton_cg

type _Solver = Literal[
	"lbfgs", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "sag", "saga"
]

_ABSOLUTE_SOLVERS = ("newton-cd", "newton-cd-gram", "saga")


class LogisticRegression(LogProbabilityClassifier):
	"""Linear model of the log-odds of the classes, with penalties on the coefficients."""

	coef_: np.ndarray
	intercept_: np.ndarray
	n_iter_: np.ndarray
	solver_: str

	def __init__(
		self,
		*,
		alpha: float = 1.0,
		l1_ratio: float = 0.0,
		tol: float = 1e-4,
		fit_intercept: bool = True,
		class_weight: OutputClassWeight = None,
		random_state: Seed = None,
		solver: _Solver | Literal["auto"] = "auto",
		max_iter: int = 100,
		warm_start: bool = False,
	) -> None:
		self.alpha = alpha
		self.l1_ratio = l1_ratio
		self.tol = tol
		self.fit_intercept = fit_intercept
		self.class_weight = class_weight
		self.random_state = random_state
		self.solver = solver
		self.max_iter = max_iter
		self.warm_start = warm_start

	def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients of each class, or of the second one if there are two."""
		alpha = as_real("alpha", self.alpha, low=0)
		l1_ratio = as_real("l1_ratio", self.l1_ratio, low=0, high=1)
		tol = as_real("tol", self.tol, low=0)
		max_iter = as_integer("max_iter", self.max_iter, low=0)
		fit_intercept = as_flag("fit_intercept", self.fit_intercept)
		rng = as_generator(self.random_state)

		X = as_matrix(X)
		solver = self._choose_solver(X, penalized=alpha > 0 and l1_ratio > 0)
		classes, codes = _as_classes(y, len(X))
		weights = as_nonnegative_weights(sample_weight, len(X), allow_scalar=True)
		weights = weights * class_sample_weights(
			self.class_weight, [classes], codes[:, np.newaxis], weights
		)
		if not weights.any():
			raise ValueError("The class weights leave no sample with a weight")

		l1, l2 = alpha * l1_ratio / weights.sum(), alpha * (1 - l1_ratio) / weights.sum()
		samples = X.astype(np.float64)
		objective = LogisticObjective(
			samples,
			codes,
			weights,
			n_classes=len(classes),
			l1=l1,
			l2=l2,
			fit_intercept=fit_intercept,
		)
		start = self._start(objective, X.shape[1], fit_intercept=fit_intercept)

		match solver:
			case "lbfgs":
				minimum = solve_lbfgs(objective, start, tol=tol, max_iter=max_iter)
			case "newton-cg":
				minimum = minimize_newton_cg(objective, start, tol=tol, max_iter=max_iter)
			case "newton-cholesky":
				minimum = solve_newton_cholesky(objective, start, tol=tol, max_iter=max_iter)
			case "newton-cd" | "newton-cd-gram":
				minimum = solve_newton_descent(
					objective, start, gram=solver == "newton-cd-gram", tol=tol, max_iter=max_iter
				)
			case "sag" | "saga":
				minimum = solve_averaged_gradient(
					objective,
					samples,
					start,
					l1=l1,
					l2=l2,
					unbiased=solver == "saga",
					tol=tol,
					max_iter=max_iter,
					rng=rng,
				)

		self._store(minimum, objective, X)
		self.classes_ = classes
		self.solver_ = solver
		if not minimum.converged:
			warn_caller(
				f"The {solver} solver did not converge, try a larger max_iter or tol, "
				"or scale the features",
				ConvergenceWarning,
			)

		return self

	def decision_function(self, X: ArrayLike) -> np.ndarray:
		"""Raw score of each class, or of the second one alone if there are two."""
		scores = self._as_new_samples(X) @ self.coef_.T + self.intercept_

		return scores[:, 0] if len(self.coef_) == 1 else scores

	def predict_proba(self, X: ArrayLike) -> np.ndarray:
		"""Probability of each class."""
		scores = self.decision_function(X)
		if scores.ndim == 1:
			return np.stack([sigmoid(-scores), sigmoid(scores)], axis=1)

		return softmax(scores, axis=1)

	def _choose_solver(self, X: np.ndarray, *, penalized: bool) -> _Solver:
		if self.solver == "auto":
			if not penalized:
				return "lbfgs"
			return "newton-cd-gram" if X.shape[0] >= X.shape[1] else "newton-cd"

		check_choice("solver", self.solver, ("auto", *get_args(_Solver.__value__)))
		if self.l1_ratio > 0 and self.solver not in _ABSOLUTE_SOLVERS:
			raise ValueError(
				f"l1_ratio={self.l1_ratio} needs one of the solvers {_ABSOLUTE_SOLVERS}, "
				f"got {self.solver!r}"
			)

		return self.solver

	def _start(
		self, objective: LogisticObjective, n_features: int, *, fit_intercept: bool
	) -> np.ndarray:
		if not as_flag("warm_start", self.warm_start) or not hasattr(self, "coef_"):
			return np.zeros(len(objective.l2))

		if self.coef_.shape != (objective.n_outputs, n_features):
			raise ValueError(
				f"warm_start needs coefficients of shape {(objective.n_outputs, n_features)}, "
				f"but coef_ has the shape {self.coef_.shape}"
			)
		start = self.coef_
		if fit_intercept:
			start = np.column_stack([start, self.intercept_])

		return start.astype(np.float64).ravel()

	def _store(self, minimum: Minimum, objective: LogisticObjective, X: np.ndarray) -> None:
		coefficients = minimum.x.reshape(objective.n_outputs, -1)
		if objective.n_outputs > 1:
			# What every class shares has no effect on the loss, so only a penalty determines it.
			free = (objective.l1 + objective.l2).reshape(coefficients.shape)[0] == 0
			coefficients = coefficients - np.where(free, coefficients.mean(axis=0), 0)

		coefficients = coefficients.astype(X.dtype)
		n_features = X.shape[1]
		self.coef_ = coefficients[:, :n_features]
		self.intercept_ = np.zeros(objective.n_outputs, X.dtype)
		if coefficients.shape[1] > n_features:
			self.intercept_ = coefficients[:, n_features]
		self.n_iter_ = np.array([minimum.n_iter])
		self.n_features_in_ = n_features


def _as_classes(y: ArrayLike, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
	if np.ndim(y) == 2 and np.shape(y)[1] == 1:
		warn_caller(
			"y is a column, but a 1D array is expected, so its shape is changed",
			DataConversionWarning,
		)

	classes, codes = as_class_codes(y)
	if len(classes) > 1:
		raise ValueError(f"y must have one label per sample, got {len(classes)} columns")
	if len(codes) != n_samples:
		raise ValueError(f"y has {len(codes)} samples, but X has {n_samples}")
	if len(classes[0]) < 2:
		raise ValueError(f"y must have at least 2 classes, got only {classes[0][0]!r}")

	return classes[0], codes[:, 0]
