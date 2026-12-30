"""Random Forest."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import as_flag, as_integer
from minisk._core.random import MAX_SEED, Seed, as_generator
from minisk._trees.importance import normalized
from minisk.ensemble._warm_start import check_n_features, check_n_trees
from minisk.tree import DecisionTreeClassifier, DecisionTreeRegressor

type OobScore = bool | Callable[[np.ndarray, np.ndarray], float]

FEW_SAMPLES = 10


class Forest[T: (DecisionTreeClassifier, DecisionTreeRegressor)](Estimator):
	"""Base of the forests, which average trees grown on bootstrap samples of the data."""

	estimator_: T
	estimators_: list[T]
	n_outputs_: int
	is_categorical_: np.ndarray | None
	oob_score_: float
	_samples: list[np.ndarray]

	n_estimators: int
	criterion: str
	max_depth: int | None
	min_samples_split: float
	min_samples_leaf: float
	min_weight_fraction_leaf: float
	max_features: int | float | str | None
	max_leaf_nodes: int | None
	min_impurity_decrease: float
	bootstrap: bool
	oob_score: OobScore
	random_state: Seed
	warm_start: bool
	ccp_alpha: float
	max_samples: float | None
	monotonic_cst: ArrayLike | None
	categorical_features: ArrayLike | str | None

	def apply(self, x: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches in each tree."""
		x = self._as_new_samples(x, allow_nan=True)

		return np.column_stack([tree.apply(x) for tree in self.estimators_])

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Mean of the feature importances of the trees that split, normalized."""
		self._check_fitted()
		importances = [
			tree.feature_importances_ for tree in self.estimators_ if tree.tree_.node_count > 1
		]
		if not importances:
			return np.zeros(self.n_features_in_)

		return normalized(np.mean(importances, axis=0))

	@property
	def estimators_samples_(self) -> list[np.ndarray]:
		"""Rows drawn for each tree, with repeats."""
		self._check_fitted()

		return [rows.copy() for rows in self._samples]

	def _check_sampling(self) -> None:
		as_integer("n_estimators", self.n_estimators, low=1)
		as_flag("bootstrap", self.bootstrap)
		as_flag("warm_start", self.warm_start)
		if not callable(self.oob_score):
			as_flag("oob_score", self.oob_score)
		if not self.bootstrap and self.oob_score:
			raise ValueError("Out-of-bag estimation needs bootstrap=True")
		if not self.bootstrap and self.max_samples is not None:
			raise ValueError("max_samples needs bootstrap=True")

	def _grow(
		self,
		x: np.ndarray,
		targets: np.ndarray,
		weights: np.ndarray,
		new_tree: Callable[[int], T],
		*,
		weighted: bool,
		subsample_weights: Callable[[np.ndarray], np.ndarray] | None = None,
	) -> None:
		"""Growth of the trees up to ``n_estimators``, each weighted by ``subsample_weights``."""
		estimators: list[T] = []
		samples: list[np.ndarray] = []
		if self._continues():
			self._check_continued(x.shape[1], targets.shape[1])
			estimators, samples = list(self.estimators_), list(self._samples)

		size = self._drawn_size(len(x), float(weights.sum()) if weighted else None)
		probabilities = weights / weights.sum()
		drawn_seeds = as_generator(self.random_state).integers(MAX_SEED, size=self.n_estimators)

		for seed in drawn_seeds[len(estimators) :].tolist():
			# The weights decide how often each sample is drawn, so a tree only counts the draws.
			if self.bootstrap:
				rng = np.random.default_rng(seed)
				rows = rng.choice(len(x), size=size, p=probabilities)
				repeats = np.bincount(rows, minlength=len(x))
				tree_weights = repeats.astype(np.float64)
			else:
				rows, repeats, tree_weights = np.arange(len(x)), np.ones(len(x)), weights
			if subsample_weights is not None:
				tree_weights = tree_weights * subsample_weights(repeats)

			estimators.append(new_tree(seed).fit(x, targets, tree_weights))
			samples.append(rows.astype(np.int32))

		self.estimators_, self._samples = estimators, samples
		self.n_features_in_ = x.shape[1]
		self.n_outputs_ = targets.shape[1]
		self.is_categorical_ = estimators[-1].is_categorical_

	def _continues(self) -> bool:
		return self.warm_start and self._is_fitted()

	def _check_continued(self, n_features: int, n_outputs: int) -> None:
		n_grown = len(self.estimators_)
		check_n_trees("n_estimators", self.n_estimators, "len(estimators_)", n_grown)
		check_n_features(n_features, self.n_features_in_)
		if n_outputs != self.n_outputs_:
			raise ValueError(
				f"warm_start needs the {self.n_outputs_} outputs of the last fit, got {n_outputs}"
			)
		if self.n_estimators == n_grown:
			warn_caller(
				"Warm-start fitting without increasing n_estimators does not fit new trees.",
				UserWarning,
			)

	def _drawn_size(self, n_samples: int, total_weight: float | None) -> int:
		"""Bootstrap size."""
		value = self.max_samples
		if value is None:
			return n_samples
		if isinstance(value, int | np.integer):
			if value >= 1:
				return int(value)
		elif isinstance(value, float | np.floating) and value > 0:
			whole = n_samples if total_weight is None else total_weight
			size = max(int(value * whole), 1)
			if size < FEW_SAMPLES:
				amount = (
					f"number of samples is {n_samples}"
					if total_weight is None
					else f"total sum of sample weights is {total_weight}"
				)
				warn_caller(
					f"Using the fractional value max_samples={value} when the {amount} results "
					f"in a low number ({size}) of bootstrap samples. "
					"We recommend passing `max_samples` as an integer instead.",
					UserWarning,
				)
			return size

		raise ValueError(
			f"max_samples must be None, a positive integer or a positive fraction, got {value!r}"
		)

	def _tree_params(self) -> dict[str, Any]:
		names = [
			"criterion",
			"max_depth",
			"min_samples_split",
			"min_samples_leaf",
			"min_weight_fraction_leaf",
			"max_features",
			"max_leaf_nodes",
			"min_impurity_decrease",
			"ccp_alpha",
			"monotonic_cst",
			"categorical_features",
		]

		return {name: getattr(self, name) for name in names}

	def _oob_mean(
		self,
		x: np.ndarray,
		shape: tuple[int, ...],
		prediction: Callable[[T, np.ndarray], np.ndarray],
	) -> np.ndarray:
		"""Mean ``prediction`` of each sample by the trees that did not draw it, 0 if none."""
		n_samples = len(x)
		totals = np.zeros((n_samples, *shape))
		n_votes = np.zeros(n_samples)

		for tree, rows in zip(self.estimators_, self._samples, strict=True):
			unused = np.bincount(rows, minlength=n_samples) == 0
			if unused.any():
				totals[unused] += prediction(tree, x[unused])
				n_votes[unused] += 1

		if not n_votes.all():
			warn_caller(
				"Some inputs do not have OOB scores. This probably means too few trees were used "
				"to compute any reliable OOB estimates.",
				UserWarning,
			)

		voted = n_votes.reshape(n_samples, *[1] * len(shape))

		return np.divide(totals, voted, out=np.zeros_like(totals), where=voted > 0)

	def _oob_score_of(
		self,
		truth: np.ndarray,
		predicted: np.ndarray,
		default: Callable[[np.ndarray, np.ndarray], float],
	) -> float:
		"""Score of the out-of-bag ``predicted`` targets, one column per output."""
		if callable(self.oob_score):
			single = predicted.shape[1] == 1
			return self.oob_score(
				truth.astype(np.float64), predicted[:, 0] if single else predicted
			)

		return default(truth, predicted)
