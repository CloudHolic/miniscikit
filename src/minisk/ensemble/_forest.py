"""Random Forest."""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Estimator
from minisk._core.parameters import check_counts
from minisk._core.random import Seed, as_generator
from minisk.tree import DecisionTreeClassifier, DecisionTreeRegressor

type OobScore = bool | Callable[[np.ndarray, np.ndarray], float]

MAX_SEED = np.iinfo(np.int32).max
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

	def apply(self, X: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches in each tree."""
		X = self._as_new_samples(X, allow_nan=True)

		return np.column_stack([tree.apply(X) for tree in self.estimators_])

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Mean of the feature importances of the trees that split, normalized."""
		self._check_fitted()
		importances = [
			tree.feature_importances_ for tree in self.estimators_ if tree.tree_.node_count > 1
		]
		if not importances:
			return np.zeros(self.n_features_in_)

		mean = np.mean(importances, axis=0)

		return mean / mean.sum()

	@property
	def estimators_samples_(self) -> list[np.ndarray]:
		"""Rows drawn for each tree, with repeats."""
		self._check_fitted()

		return [rows.copy() for rows in self._samples]

	def _check_sampling(self) -> None:
		check_counts(n_estimators=self.n_estimators)
		if not self.bootstrap and self.oob_score:
			raise ValueError("Out-of-bag estimation needs bootstrap=True")
		if not self.bootstrap and self.max_samples is not None:
			raise ValueError("max_samples needs bootstrap=True")

	def _grow(
		self,
		X: np.ndarray,
		targets: np.ndarray,
		weights: np.ndarray,
		new_tree: Callable[[int], T],
		*,
		weighted: bool,
		subsample_weights: Callable[[np.ndarray], np.ndarray] | None = None,
	) -> None:
		"""Growth of the trees up to ``n_estimators``, each weighted by ``subsample_weights``."""
		fitted = self.warm_start and hasattr(self, "estimators_")
		estimators, samples = (list(self.estimators_), list(self._samples)) if fitted else ([], [])
		self._check_growth(len(estimators), fitted=fitted)

		size = self._drawn_size(len(X), float(weights.sum()) if weighted else None)
		probabilities = weights / weights.sum()
		drawn_seeds = as_generator(self.random_state).integers(MAX_SEED, size=self.n_estimators)

		for seed in drawn_seeds[len(estimators) :].tolist():
			# The weights decide how often each sample is drawn, so a tree only counts the draws.
			if self.bootstrap:
				rng = np.random.default_rng(seed)
				rows = rng.choice(len(X), size=size, p=probabilities)
				repeats = np.bincount(rows, minlength=len(X))
				tree_weights = repeats.astype(np.float64)
			else:
				rows, repeats, tree_weights = np.arange(len(X)), np.ones(len(X)), weights
			if subsample_weights is not None:
				tree_weights = tree_weights * subsample_weights(repeats)

			estimators.append(new_tree(seed).fit(X, targets, tree_weights))
			samples.append(rows.astype(np.int32))

		self.estimators_, self._samples = estimators, samples
		self.n_features_in_ = X.shape[1]
		self.n_outputs_ = targets.shape[1]
		self.is_categorical_ = estimators[-1].is_categorical_

	def _check_growth(self, n_grown: int, *, fitted: bool) -> None:
		if self.n_estimators < n_grown:
			raise ValueError(
				f"n_estimators={self.n_estimators} must be at least len(estimators_)={n_grown} "
				"when warm_start is True"
			)
		if fitted and self.n_estimators == n_grown:
			warnings.warn(
				"Warm-start fitting without increasing n_estimators does not fit new trees.",
				UserWarning,
				stacklevel=4,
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
				warnings.warn(
					f"Using the fractional value max_samples={value} when the {amount} results "
					f"in a low number ({size}) of bootstrap samples. "
					"We recommend passing `max_samples` as an integer instead.",
					UserWarning,
					stacklevel=4,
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
		X: np.ndarray,
		shape: tuple[int, ...],
		prediction: Callable[[T, np.ndarray], np.ndarray],
	) -> np.ndarray:
		"""Mean ``prediction`` of each sample by the trees that did not draw it, 0 if none."""
		n_samples = len(X)
		totals = np.zeros((n_samples, *shape))
		n_votes = np.zeros(n_samples)

		for tree, rows in zip(self.estimators_, self._samples, strict=True):
			unused = np.bincount(rows, minlength=n_samples) == 0
			if unused.any():
				totals[unused] += prediction(tree, X[unused])
				n_votes[unused] += 1

		if not n_votes.all():
			warnings.warn(
				"Some inputs do not have OOB scores. This probably means too few trees were used "
				"to compute any reliable OOB estimates.",
				UserWarning,
				stacklevel=3,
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
