"""Base of the Gradient Boosting estimators."""

from collections.abc import Callable, Iterator
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer, as_nonnegative_weights, as_real
from minisk._core.random import MAX_SEED, Seed, as_generator
from minisk._trees.importance import impurity_decreases
from minisk.ensemble._gradient_boosting.data import Samples, tree_values
from minisk.ensemble._gradient_boosting.initial import InitialEstimator, fit_initial
from minisk.ensemble._gradient_boosting.objectives import Objective
from minisk.ensemble._gradient_boosting.training import Rounds, TrainingParams, train
from minisk.model_selection import train_test_split
from minisk.tree import DecisionTreeRegressor

type MaxFeatures = int | float | Literal["sqrt", "log2"] | None
type Monitor = Callable[[int, Any, dict[str, Any]], Any]
type _Split = tuple[np.ndarray, np.ndarray, np.ndarray]


class GradientBoosting(Estimator):
	"""Base of the estimators that add up trees, each fitted to the gradients of a loss."""

	estimators_: np.ndarray
	init_: InitialEstimator | Literal["zero"]
	n_estimators_: int
	n_trees_per_iteration_: int
	max_features_: int
	train_score_: np.ndarray
	oob_scores_: np.ndarray
	oob_improvement_: np.ndarray
	oob_score_: float
	_objective: Objective
	_rounds: Rounds

	learning_rate: float
	n_estimators: int
	subsample: float
	min_samples_split: float
	min_samples_leaf: float
	min_weight_fraction_leaf: float
	max_depth: int | None
	min_impurity_decrease: float
	init: InitialEstimator | Literal["zero"] | None
	random_state: Seed
	max_features: MaxFeatures
	max_leaf_nodes: int | None
	warm_start: bool
	validation_fraction: float
	n_iter_no_change: int | None
	tol: float
	ccp_alpha: float

	def apply(self, x: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches in each tree."""
		x = self._as_new_samples(x)
		leaves = [[tree.tree_.apply(x) for tree in trees] for trees in self.estimators_]

		return np.array(leaves, dtype=np.float64).transpose(2, 0, 1)

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Normalized impurity decrease from the splits on each feature in all trees."""
		self._check_fitted()
		totals = np.sum(
			[impurity_decreases(tree.tree_, self.n_features_in_) for tree in self.estimators_.flat],
			axis=0,
		)
		total = totals.sum()

		return totals / total if total > 0 else totals

	def _fit(
		self,
		x: np.ndarray,
		y: np.ndarray,
		sample_weight: ArrayLike | None,
		monitor: Monitor | None,
		objective: Objective,
		*,
		stratified: bool,
	) -> None:
		params = self._training_params()
		n_estimators = as_integer("n_estimators", self.n_estimators, low=1)
		continued = self._continues()
		if continued:
			self._check_continued(n_estimators, x.shape[1], objective)

		weights = as_nonnegative_weights(sample_weight, len(x))
		drawn = as_generator(self.random_state).integers(MAX_SEED, size=n_estimators + 1)
		split_seed, *seeds = drawn.tolist()
		(x, y, weights), held_out = self._split(x, y, weights, split_seed, stratified=stratified)

		init = (
			self.init_
			if continued
			else self._fitted_init(objective, x, y, None if sample_weight is None else weights)
		)
		rounds = self._rounds.copy() if continued else Rounds()

		def samples(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Samples:
			data = Samples(x, y, weights, _starting_scores(init, objective, x))
			for trees in rounds.trees:
				data.add(trees, params.learning_rate)

			return data

		data = samples(x, y, weights)
		validation = None if held_out is None else samples(*held_out)

		def store() -> None:
			self.init_, self._objective, self._rounds = init, objective, rounds
			self.n_features_in_ = x.shape[1]
			self._set_results()

		def stops(sampled: np.ndarray) -> bool:
			if monitor is None:
				return False
			store()

			return bool(monitor(len(rounds.trees) - 1, self, _monitored(data, validation, sampled)))

		train(
			data,
			validation,
			objective,
			params,
			seeds[len(rounds.trees) :],
			self._new_tree,
			rounds,
			stops,
		)
		store()

	def _training_params(self) -> TrainingParams:
		patience = self.n_iter_no_change
		if patience is not None:
			patience = as_integer("n_iter_no_change", patience, low=1)

		return TrainingParams(
			as_real("learning_rate", self.learning_rate, low=0),
			as_real("subsample", self.subsample, low=0, high=1, open_low=True),
			patience,
			as_real("tol", self.tol, low=0),
		)

	def _split(
		self, x: np.ndarray, y: np.ndarray, weights: np.ndarray, seed: int, *, stratified: bool
	) -> tuple[_Split, _Split | None]:
		"""Samples to train on, and those held out to decide when to stop."""
		fraction = as_real(
			"validation_fraction",
			self.validation_fraction,
			low=0,
			high=1,
			open_low=True,
			open_high=True,
		)
		if self.n_iter_no_change is None:
			return (x, y, weights), None

		parts = train_test_split(
			x,
			y,
			weights,
			test_size=fraction,
			random_state=seed,
			stratify=y if stratified else None,
		)
		kept, held_out = tuple(parts[::2]), tuple(parts[1::2])
		if not held_out[2].any():
			raise ValueError("The samples held out for validation have no weight")

		return kept, held_out

	def _continues(self) -> bool:
		return as_flag("warm_start", self.warm_start) and hasattr(self, "_rounds")

	def _check_continued(self, n_estimators: int, n_features: int, objective: Objective) -> None:
		if n_estimators < self.n_estimators_:
			raise ValueError(
				f"n_estimators={n_estimators} must be at least n_estimators_={self.n_estimators_} "
				"when warm_start is True"
			)
		if n_features != self.n_features_in_:
			raise ValueError(
				f"warm_start needs the {self.n_features_in_} features of the last fit, "
				f"got {n_features}"
			)
		if type(objective) is not type(self._objective):
			raise ValueError("warm_start needs the loss of the last fit")

	def _fitted_init(
		self,
		objective: Objective,
		x: np.ndarray,
		y: np.ndarray,
		sample_weight: np.ndarray | None,
	) -> InitialEstimator | Literal["zero"]:
		init = objective.prior() if self.init is None else self.init
		if isinstance(init, InitialEstimator):
			fit_initial(init, x, y, sample_weight)
			return init
		if isinstance(init, str) and init == "zero":
			return "zero"

		raise ValueError(f'init must be None, "zero" or an estimator, got {init!r}')

	def _new_tree(self, seed: int) -> DecisionTreeRegressor:
		return DecisionTreeRegressor(
			max_depth=self.max_depth,
			min_samples_split=self.min_samples_split,
			min_samples_leaf=self.min_samples_leaf,
			min_weight_fraction_leaf=self.min_weight_fraction_leaf,
			max_features=self.max_features,
			random_state=seed,
			max_leaf_nodes=self.max_leaf_nodes,
			min_impurity_decrease=self.min_impurity_decrease,
			ccp_alpha=self.ccp_alpha,
		)

	def _set_results(self) -> None:
		rounds = self._rounds
		self.n_estimators_ = len(rounds.trees)
		self.n_trees_per_iteration_ = self._objective.n_outputs
		self.estimators_ = np.empty((self.n_estimators_, self.n_trees_per_iteration_), object)
		for index, trees in enumerate(rounds.trees):
			self.estimators_[index] = trees
		self.max_features_ = rounds.trees[-1][0].max_features_
		self.train_score_ = np.array(rounds.train_scores)

		if self.subsample < 1:
			self.oob_scores_ = np.array(rounds.oob_scores)
			self.oob_improvement_ = np.array(rounds.oob_improvements)
			self.oob_score_ = rounds.oob_scores[-1]
		else:
			for name in ("oob_scores_", "oob_improvement_", "oob_score_"):
				vars(self).pop(name, None)

	def _raw(self, x: ArrayLike) -> np.ndarray:
		*_, raw = self._staged_raw(x)

		return raw

	def _staged_raw(self, x: ArrayLike) -> Iterator[np.ndarray]:
		x = self._as_new_samples(x)
		raw = _starting_scores(self.init_, self._objective, x)
		for trees in self.estimators_:
			raw = raw + self.learning_rate * tree_values(trees, x)
			yield raw


def _starting_scores(
	init: InitialEstimator | Literal["zero"], objective: Objective, x: np.ndarray
) -> np.ndarray:
	if init == "zero":
		return np.zeros((len(x), objective.n_outputs))

	return objective.starting_scores(init, x)


def _monitored(data: Samples, validation: Samples | None, sampled: np.ndarray) -> dict[str, Any]:
	return {
		"x": data.x,
		"y": data.y,
		"sample_weight": data.weights,
		"sample_mask": sampled,
		"raw_predictions": data.raw,
		"x_val": None if validation is None else validation.x,
		"y_val": None if validation is None else validation.y,
		"sample_weight_val": None if validation is None else validation.weights,
	}
