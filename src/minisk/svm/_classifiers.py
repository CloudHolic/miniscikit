"""Support vector classification."""

from abc import ABC, abstractmethod
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.class_weights import OutputClassWeight, class_sample_weights
from minisk._core.estimator import Classifier
from minisk._core.inputs import as_flag, as_nonnegative_weights, as_real
from minisk._core.labels import as_single_labels
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._core.votes import class_scores, count_votes
from minisk.svm._kernel_machine import Gamma, Kernel, KernelMachine, SupportVectors, Training
from minisk.svm._kernel_tables import KernelTable
from minisk.svm._problems import classification, nu_classification
from minisk.svm._sequential_optimization import Options, Solution, optimize


class KernelClassifier(KernelMachine, Classifier, ABC):
	"""A classifier that separates every two classes and lets the pairs vote."""

	class_weight_: np.ndarray
	n_iter_: np.ndarray

	def __init__(
		self,
		*,
		kernel: Kernel,
		degree: int,
		gamma: Gamma,
		coef0: float,
		shrinking: bool,
		tol: float,
		cache_size: float,
		class_weight: OutputClassWeight,
		max_iter: int,
		decision_function_shape: Literal["ovr", "ovo"],
		break_ties: bool,
		random_state: Seed,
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
		self.class_weight = class_weight
		self.decision_function_shape = decision_function_shape
		self.break_ties = break_ties
		self.random_state = random_state

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Find the support vectors that separate each pair of classes."""
		check_choice("decision_function_shape", self.decision_function_shape, ("ovr", "ovo"))
		as_flag("break_ties", self.break_ties)
		as_generator(self.random_state)

		training = self._as_training(x)
		classes, codes = as_single_labels(y, len(training.samples))
		weights = as_nonnegative_weights(sample_weight, len(codes), allow_scalar=True)
		by_class = class_sample_weights(self.class_weight, [classes], codes[:, np.newaxis])
		weights = weights * by_class
		if not np.bincount(codes, weights).all():
			raise ValueError("Each class must have a sample with a weight")

		members = [np.flatnonzero((codes == k) & (weights > 0)) for k in range(len(classes))]
		self._fit_pairs(training, members, weights)
		self.classes_ = classes
		self.class_weight_ = by_class[np.unique(codes, return_index=True)[1]]
		self._warn_unless_converged()

		return self

	def decision_function(self, x: ArrayLike) -> np.ndarray:
		"""Score of each class or pair of classes, or of the second class if there are two."""
		decisions = self._decisions(x)
		if len(self.classes_) == 2:
			return decisions[:, 0]
		if self.decision_function_shape == "ovo":
			return decisions

		return class_scores(decisions, len(self.classes_))

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Class with the most votes for each sample, the first of them if tied."""
		if self.break_ties and self.decision_function_shape == "ovo":
			raise ValueError('break_ties=True needs decision_function_shape="ovr"')

		decisions = self._decisions(x)
		n_classes = len(self.classes_)
		if n_classes == 2:
			return self.classes_[(decisions[:, 0] >= 0).astype(np.intp)]

		scores = class_scores if self.break_ties else count_votes

		return self.classes_[scores(decisions, n_classes).argmax(axis=1)]

	@abstractmethod
	def _separate(
		self, table: KernelTable, positive: np.ndarray, weights: np.ndarray, options: Options
	) -> tuple[Solution, float]:
		"""Solution that separates two classes, and the margin it leaves between them."""

	def _fit_pairs(
		self, training: Training, members: list[np.ndarray], weights: np.ndarray
	) -> None:
		options = self._options()
		firsts, seconds = np.triu_indices(len(members), 1)
		dual = np.zeros((len(members) - 1, len(weights)))
		intercepts, solutions = np.empty(len(firsts)), []

		for pair, (i, j) in enumerate(zip(firsts, seconds, strict=True)):
			rows = np.concatenate([members[i], members[j]])
			positive = np.arange(len(rows)) < len(members[i])
			solution, margin = self._separate(
				training.table.take(rows), positive, weights[rows], options
			)
			coefficients = solution.coefficients / margin
			dual[j - 1, members[i]] = coefficients[positive]
			dual[i, members[j]] = coefficients[~positive]
			intercepts[pair] = solution.levels.mean() / margin
			solutions.append(solution)

		if len(members) == 2:
			# The only decision is positive for the second class.
			dual, intercepts = -dual, -intercepts

		support = [rows[dual[:, rows].any(axis=0)] for rows in members]
		indices = np.concatenate(support)
		self._store(
			training,
			SupportVectors(
				indices, np.array([len(rows) for rows in support]), dual[:, indices], intercepts
			),
			converged=all(solution.converged for solution in solutions),
		)
		self.n_iter_ = np.array([solution.n_iter for solution in solutions], dtype=np.int32)

	def _decision_coefficients(self) -> np.ndarray:
		return _pair_coefficients(super()._decision_coefficients(), self.n_support_)


class SVC(KernelClassifier):
	"""Support vector classifier with a penalty on the samples inside the margin."""

	def __init__(
		self,
		*,
		c: float = 1.0,
		kernel: Kernel = "rbf",
		degree: int = 3,
		gamma: Gamma = "scale",
		coef0: float = 0.0,
		shrinking: bool = True,
		tol: float = 1e-3,
		cache_size: float = 200,
		class_weight: OutputClassWeight = None,
		max_iter: int = -1,
		decision_function_shape: Literal["ovr", "ovo"] = "ovr",
		break_ties: bool = False,
		random_state: Seed = None,
	) -> None:
		super().__init__(
			kernel=kernel,
			degree=degree,
			gamma=gamma,
			coef0=coef0,
			shrinking=shrinking,
			tol=tol,
			cache_size=cache_size,
			class_weight=class_weight,
			max_iter=max_iter,
			decision_function_shape=decision_function_shape,
			break_ties=break_ties,
			random_state=random_state,
		)
		self.c = c

	def _separate(
		self, table: KernelTable, positive: np.ndarray, weights: np.ndarray, options: Options
	) -> tuple[Solution, float]:
		penalty = as_real("c", self.c, low=0, open_low=True, allow_infinity=True)

		return optimize(classification(positive, penalty * weights), table, options), 1.0


class NuSVC(KernelClassifier):
	"""Support vector classifier with a bound on the share of samples inside the margin."""

	def __init__(
		self,
		*,
		nu: float = 0.5,
		kernel: Kernel = "rbf",
		degree: int = 3,
		gamma: Gamma = "scale",
		coef0: float = 0.0,
		shrinking: bool = True,
		tol: float = 1e-3,
		cache_size: float = 200,
		class_weight: OutputClassWeight = None,
		max_iter: int = -1,
		decision_function_shape: Literal["ovr", "ovo"] = "ovr",
		break_ties: bool = False,
		random_state: Seed = None,
	) -> None:
		super().__init__(
			kernel=kernel,
			degree=degree,
			gamma=gamma,
			coef0=coef0,
			shrinking=shrinking,
			tol=tol,
			cache_size=cache_size,
			class_weight=class_weight,
			max_iter=max_iter,
			decision_function_shape=decision_function_shape,
			break_ties=break_ties,
			random_state=random_state,
		)
		self.nu = nu

	def _separate(
		self, table: KernelTable, positive: np.ndarray, weights: np.ndarray, options: Options
	) -> tuple[Solution, float]:
		nu = as_real("nu", self.nu, low=0, high=1, open_low=True)
		solution = optimize(nu_classification(positive, weights, nu), table, options)
		margin = float(solution.levels[1] - solution.levels[0]) / 2
		if margin <= options.tol:
			raise ValueError("No decision leaves a margin between two of the classes")

		return solution, margin


def _pair_coefficients(dual: np.ndarray, n_support: np.ndarray) -> np.ndarray:
	"""Coefficients of all support vectors in the decision of each pair of classes."""
	n_classes = len(n_support)
	owners = np.repeat(np.arange(n_classes), n_support)
	firsts, seconds = np.triu_indices(n_classes, 1)

	return np.stack(
		[
			np.where(owners == i, dual[j - 1], 0) + np.where(owners == j, dual[i], 0)
			for i, j in zip(firsts, seconds, strict=True)
		]
	)
