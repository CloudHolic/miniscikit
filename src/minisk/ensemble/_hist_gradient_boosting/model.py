"""Base of the Gradient Boosting estimators that split on bins."""

from abc import abstractmethod
from collections.abc import Callable, Iterator
from functools import partial
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._boosting.ensemble import TreeEnsemble
from minisk._boosting.raw_scores import RawScores
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_categorical_mask, as_directions, as_flag, as_integer, as_real
from minisk._core.parameters import check_choice
from minisk._core.random import MAX_SEED, Seed, as_generator
from minisk.ensemble._hist_gradient_boosting.bins import Bins
from minisk.ensemble._hist_gradient_boosting.constraints import Interactions, interaction_sets
from minisk.ensemble._hist_gradient_boosting.data import Samples
from minisk.ensemble._hist_gradient_boosting.growth import HistGrowthRules
from minisk.ensemble._hist_gradient_boosting.objectives import BinaryObjective, Objective
from minisk.ensemble._hist_gradient_boosting.scoring import (
	METRICS,
	SCORERS,
	EarlyStopping,
	ScoredSamples,
	area_under_curve,
	scored_rows,
	takes_weights,
)
from minisk.ensemble._hist_gradient_boosting.training import TrainingParams, train
from minisk.model_selection import train_test_split

type Scoring = str | Callable[..., Any] | None

MIN_SAMPLES_FOR_STOPPING = 10_000


class HistGradientBoosting(Estimator):
	"""Base of the estimators that add up trees grown on histograms of the gradients."""

	n_trees_per_iteration_: int
	do_early_stopping_: bool
	train_score_: np.ndarray
	validation_score_: np.ndarray
	is_categorical_: np.ndarray | None
	_default_scoring: str
	_objective: Objective
	_bins: Bins
	_ensemble: TreeEnsemble
	_seed: int

	learning_rate: float
	max_iter: int
	max_leaf_nodes: int | None
	max_depth: int | None
	min_samples_leaf: int
	l2_regularization: float
	max_features: float
	max_bins: int
	categorical_features: ArrayLike | Literal["from_dtype"] | None
	monotonic_cst: ArrayLike | None
	interaction_cst: Interactions
	warm_start: bool
	early_stopping: Literal["auto"] | bool
	scoring: Scoring
	validation_fraction: float | None
	n_iter_no_change: int
	tol: float
	random_state: Seed

	@property
	def n_iter_(self) -> int:
		"""Number of rounds of trees."""
		self._check_fitted()

		return self._ensemble.n_rounds

	@abstractmethod
	def _truth(self, y: np.ndarray) -> np.ndarray:
		"""Targets as given to ``fit`` from those of the objective."""

	@abstractmethod
	def _predicted(self, raw: np.ndarray) -> np.ndarray:
		"""Predicted targets from raw predictions."""

	def _fit(
		self, data: Samples, given: Samples | None, objective: Objective, *, stratified: bool
	) -> None:
		n_samples, n_features = data.x.shape
		categorical = as_categorical_mask(self.categorical_features, n_features)
		params = self._training_params(n_features, categorical, objective)
		max_iter = as_integer("max_iter", self.max_iter, low=1)
		max_bins = as_integer("max_bins", self.max_bins, low=2, high=255)
		patience = as_integer("n_iter_no_change", self.n_iter_no_change, low=1)
		tol = as_real("tol", self.tol, low=0)
		stops_early = self._stops_early(n_samples, given)
		scoring = self._checked_scoring(objective)

		continued = self._continues()
		if continued:
			self._check_continued(max_iter, n_features, objective)
		else:
			self._seed = int(as_generator(self.random_state).integers(MAX_SEED))
		drawn = np.random.default_rng(self._seed).integers(MAX_SEED, size=max_iter + 3)
		split_seed, bin_seed, score_seed, *seeds = drawn.tolist()

		validation = given
		if stops_early and given is None:
			data, validation = self._split(data, split_seed, stratified=stratified)

		if not continued:
			self._ensemble = TreeEnsemble(objective.start(data))
			self._bins = Bins(
				data.x,
				data.weights,
				np.zeros(n_features, dtype=bool) if categorical is None else categorical,
				max_bins,
				np.random.default_rng(bin_seed),
			)
		histories: list[list[float]] = [[], []]
		if continued and stops_early:
			histories = [self.train_score_.tolist(), self.validation_score_.tolist()]

		self._objective = objective
		self.n_features_in_ = n_features
		self.n_trees_per_iteration_ = objective.n_outputs
		self.is_categorical_ = categorical
		self.do_early_stopping_ = stops_early

		parts = [data] if validation is None else [data, validation]
		scores = [self._raw_scores(part.x) for part in parts]
		stopping = None
		if stops_early:
			rows: list[np.ndarray | slice] = [slice(None)] * len(parts)
			if scoring != "loss":
				score_rng = np.random.default_rng(score_seed)
				rows[0] = scored_rows(data.y, score_rng, stratified=stratified)
			stopping = EarlyStopping(
				partial(self._score, scoring),
				[
					ScoredSamples(part.take(chosen), found, chosen)
					for part, found, chosen in zip(parts, scores, rows, strict=True)
				],
				histories[: len(parts)],
				patience,
				tol,
			)

		train(
			data,
			self._bins,
			objective,
			params,
			seeds[self._ensemble.n_rounds :],
			self._ensemble,
			scores,
			stopping,
		)
		self.train_score_, self.validation_score_ = map(np.array, histories)

	def _training_params(
		self, n_features: int, categorical: np.ndarray | None, objective: Objective
	) -> TrainingParams:
		leaves, depth = self.max_leaf_nodes, self.max_depth
		if not isinstance(self.max_features, float | np.floating):
			raise ValueError(f"max_features must be a float, got {self.max_features!r}")

		directions = as_directions(self.monotonic_cst, n_features)
		if directions.any() and objective.n_outputs > 1:
			raise ValueError("Monotonic constraints are not supported with more than 2 classes")
		if categorical is not None and directions[categorical].any():
			raise ValueError("Categorical features cannot have monotonic constraints")

		return TrainingParams(
			as_real("learning_rate", self.learning_rate, low=0, open_low=True),
			as_integer("min_samples_leaf", self.min_samples_leaf, low=1),
			as_real("l2_regularization", self.l2_regularization, low=0),
			HistGrowthRules(
				None if leaves is None else as_integer("max_leaf_nodes", leaves, low=2),
				None if depth is None else as_integer("max_depth", depth, low=1),
				as_real("max_features", self.max_features, low=0, high=1, open_low=True),
				interaction_sets(self.interaction_cst, n_features),
			),
			directions,
		)

	def _stops_early(self, n_samples: int, given: Samples | None) -> bool:
		if isinstance(self.early_stopping, str):
			check_choice("early_stopping", self.early_stopping, ("auto",))
			return given is not None or n_samples > MIN_SAMPLES_FOR_STOPPING

		stops_early = as_flag("early_stopping", self.early_stopping)
		if given is not None and not stops_early:
			raise ValueError("x_val is only used for early stopping, but early_stopping is False")

		return stops_early

	def _checked_scoring(self, objective: Objective) -> str | Callable[..., Any]:
		scoring = self._default_scoring if self.scoring is None else self.scoring
		if not callable(scoring):
			check_choice("scoring", scoring, SCORERS)
		if scoring == "roc_auc" and not isinstance(objective, BinaryObjective):
			raise ValueError('scoring="roc_auc" needs a classifier with 2 classes')

		return scoring

	def _score(self, scoring: str | Callable[..., Any], samples: Samples, raw: np.ndarray) -> float:
		if scoring == "loss":
			return self._objective.score(samples, raw)

		truth, weights = self._truth(samples.y), samples.weights
		if not isinstance(scoring, str):
			if weights is None:
				return float(scoring(self, samples.x, truth))
			if not takes_weights(scoring):
				raise ValueError(f"The function {scoring!r} does not support sample weights")

			return float(scoring(self, samples.x, truth, sample_weight=weights))

		weights = np.ones(len(truth)) if weights is None else weights
		if scoring == "roc_auc":
			return area_under_curve(samples.y, raw, weights)

		return METRICS[scoring](truth, self._predicted(raw), weights)

	def _split(
		self, data: Samples, seed: int, *, stratified: bool
	) -> tuple[Samples, Samples | None]:
		"""Samples to train on, and those held out to decide when to stop."""
		size = self.validation_fraction
		if size is None:
			return data, None

		if isinstance(size, int | np.integer):
			size = as_integer("validation_fraction", size, low=1)
		else:
			size = as_real(
				"validation_fraction", size, low=0, high=1, open_low=True, open_high=True
			)
		kept, held_out = train_test_split(
			np.arange(len(data.y)),
			test_size=size,
			random_state=seed,
			stratify=data.y if stratified else None,
		)
		parts = data.take(kept), data.take(held_out)
		if any(part.weights is not None and not part.weights.any() for part in parts):
			raise ValueError("The samples held out for validation or the others have no weight")

		return parts

	def _continues(self) -> bool:
		return as_flag("warm_start", self.warm_start) and hasattr(self, "_ensemble")

	def _check_continued(self, max_iter: int, n_features: int, objective: Objective) -> None:
		if max_iter < self.n_iter_:
			raise ValueError(
				f"max_iter={max_iter} must be at least n_iter_={self.n_iter_} "
				"when warm_start is True"
			)
		if n_features != self.n_features_in_:
			raise ValueError(
				f"warm_start needs the {self.n_features_in_} features of the last fit, "
				f"got {n_features}"
			)
		if type(objective) is not type(self._objective):
			raise ValueError("warm_start needs the loss of the last fit")

	def _raw_scores(self, x: np.ndarray) -> RawScores:
		start = np.tile(self._ensemble.base, (len(x), 1))
		scores = RawScores(self._bins.prepare(x), start, keep_trees=False)
		scores.update(self._ensemble, reweighted=False)

		return scores

	def _raw(self, x: ArrayLike) -> np.ndarray:
		x = self._as_new_matrix(x)

		return self._ensemble.raw(self._bins.prepare(x))

	def _staged_raw(self, x: ArrayLike) -> Iterator[np.ndarray]:
		x = self._as_new_matrix(x)
		ensemble, prepared = self._ensemble, self._bins.prepare(x)
		raw = np.tile(ensemble.base, (len(prepared), 1))
		for start, stop in pairwise(ensemble.round_starts):
			for index in range(start, stop):
				raw = raw + ensemble.added(index, prepared)
			yield raw

	def _as_new_matrix(self, x: ArrayLike) -> np.ndarray:
		return self._as_new_samples(x, allow_nan=True, allow_infinity=True).astype(np.float64)
