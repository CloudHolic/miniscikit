"""Linear support vector classification."""

from dataclasses import replace
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.class_weights import OutputClassWeight, class_sample_weights
from minisk._core.estimator import Classifier
from minisk._core.inputs import as_integer, as_matrix, as_nonnegative_weights, as_real
from minisk._core.labels import as_single_labels
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._optimize.minimum import Minimum
from minisk.svm._crammer_singer import separate_together
from minisk.svm._dual_descent import descend_dual
from minisk.svm._interval_problem import IntervalProblem
from minisk.svm._linear_machine import LinearMachine
from minisk.svm._sparse_descent import descend_sparse
from minisk.svm._squared_loss import minimize_squared_loss


class LinearSVC(LinearMachine, Classifier):
	"""Linear support vector classifier that separates each class from the others."""

	def __init__(
		self,
		penalty: Literal["l1", "l2"] = "l2",
		loss: Literal["hinge", "squared_hinge"] = "squared_hinge",
		*,
		dual: bool | Literal["auto"] = "auto",
		tol: float = 1e-4,
		c: float = 1.0,
		multi_class: Literal["ovr", "crammer_singer"] = "ovr",
		fit_intercept: bool = True,
		intercept_scaling: float = 1,
		class_weight: OutputClassWeight = None,
		random_state: Seed = None,
		max_iter: int = 1000,
	) -> None:
		super().__init__(
			dual=dual,
			tol=tol,
			c=c,
			fit_intercept=fit_intercept,
			intercept_scaling=intercept_scaling,
			random_state=random_state,
			max_iter=max_iter,
		)
		self.penalty = penalty
		self.loss = loss
		self.multi_class = multi_class
		self.class_weight = class_weight

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the coefficients of each class, or of the second one if there are two."""
		check_choice("penalty", self.penalty, ("l1", "l2"))
		check_choice("loss", self.loss, ("hinge", "squared_hinge"))
		check_choice("multi_class", self.multi_class, ("ovr", "crammer_singer"))
		together = self.multi_class == "crammer_singer"
		c = as_real("c", self.c, low=0, open_low=True)
		tol = as_real("tol", self.tol, low=0, open_low=True)
		max_iter = as_integer("max_iter", self.max_iter, low=0)
		rng = as_generator(self.random_state)

		x = as_matrix(x).astype(np.float64, copy=False)
		dual = self._solves_dual(
			x,
			has_primal=together or self.loss == "squared_hinge",
			has_dual=together or self.penalty == "l2",
		)
		rows = self._with_constant(x)
		classes, codes = as_single_labels(y, len(x))
		weights = as_nonnegative_weights(sample_weight, len(x), allow_scalar=True)
		by_class = class_sample_weights(self.class_weight, [classes], codes[:, np.newaxis], weights)
		if not np.bincount(codes, weights * by_class).all():
			raise ValueError("Each class must have a sample with a weight")

		kept = weights > 0
		rows, codes, by_class = rows[kept], codes[kept], by_class[kept]
		penalties = c * weights[kept]
		if together:
			minimum = separate_together(
				rows, codes, penalties * by_class, tol=tol, max_iter=max_iter, rng=rng
			)
			if len(classes) == 2:
				minimum = replace(minimum, x=minimum.x[1:] - minimum.x[:1])
		else:
			minimum = _stacked(
				[
					self._separate(problem, dual=dual, tol=tol, max_iter=max_iter, rng=rng)
					for problem in _problems(rows, codes, penalties, by_class)
				]
			)

		self._store(minimum)
		self.classes_ = classes

		return self

	def decision_function(self, x: ArrayLike) -> np.ndarray:
		"""Raw score of each class, or of the second one alone if there are two."""
		scores = self._as_new_samples(x) @ self.coef_.T + self.intercept_

		return scores[:, 0] if len(self.coef_) == 1 else scores

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Class with the highest score for each sample."""
		scores = self.decision_function(x)
		if scores.ndim == 1:
			return self.classes_[(scores > 0).astype(np.intp)]

		return self.classes_[scores.argmax(axis=1)]

	def _separate(
		self,
		problem: IntervalProblem,
		*,
		dual: bool,
		tol: float,
		max_iter: int,
		rng: np.random.Generator,
	) -> Minimum:
		if dual:
			squared = self.loss == "squared_hinge"
			return descend_dual(
				problem, squared=squared, relative=False, tol=tol, max_iter=max_iter, rng=rng
			)

		# A rare class has little part in the gradient, so its share tightens the tolerance.
		positive = float(np.isfinite(problem.low).mean())
		tol *= min(positive, 1 - positive)
		minimize = descend_sparse if self.penalty == "l1" else minimize_squared_loss

		return minimize(problem, tol=tol, max_iter=max_iter)


def _problems(
	rows: np.ndarray, codes: np.ndarray, penalties: np.ndarray, by_class: np.ndarray
) -> list[IntervalProblem]:
	"""One problem for each class against the others, or for the second one if there are two."""
	n_classes = int(codes.max()) + 1
	if n_classes == 2:
		return [_problem(rows, codes == 1, penalties * by_class)]

	# The weight of a class is only for telling it from the others, not for being one of them.
	return [
		_problem(rows, codes == k, penalties * np.where(codes == k, by_class, 1))
		for k in range(n_classes)
	]


def _problem(rows: np.ndarray, positive: np.ndarray, penalties: np.ndarray) -> IntervalProblem:
	low, high = np.where(positive, 1, -np.inf), np.where(positive, np.inf, -1)

	return IntervalProblem(rows, low, high, penalties)


def _stacked(minima: list[Minimum]) -> Minimum:
	return Minimum(
		np.stack([minimum.x for minimum in minima]),
		max(minimum.n_iter for minimum in minima),
		all(minimum.converged for minimum in minima),
	)
