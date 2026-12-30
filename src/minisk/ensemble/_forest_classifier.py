"""Random Forest Classifier."""

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.class_weights import ClassWeight, class_sample_weights
from minisk._core.estimator import LogProbabilityClassifier
from minisk._core.inputs import as_matrix, as_nonnegative_weights
from minisk._core.labels import as_class_codes
from minisk._core.parameters import check_same_length
from minisk._core.random import Seed
from minisk._core.scores import matches
from minisk.ensemble._forest import Forest, OobScore
from minisk.ensemble._warm_start import check_classes
from minisk.tree import DecisionTreeClassifier


class RandomForestClassifier(LogProbabilityClassifier, Forest[DecisionTreeClassifier]):
	"""Random Forest Classifier."""

	classes_: np.ndarray | list[np.ndarray]
	n_classes_: int | list[int]
	oob_decision_function_: np.ndarray

	def __init__(
		self,
		n_estimators: int = 100,
		*,
		criterion: Literal["gini", "entropy", "log_loss"] = "gini",
		max_depth: int | None = None,
		min_samples_split: float = 2,
		min_samples_leaf: float = 1,
		min_weight_fraction_leaf: float = 0.0,
		max_features: int | float | Literal["sqrt", "log2"] | None = "sqrt",
		max_leaf_nodes: int | None = None,
		min_impurity_decrease: float = 0.0,
		bootstrap: bool = True,
		oob_score: OobScore = False,
		random_state: Seed = None,
		warm_start: bool = False,
		class_weight: ClassWeight | Literal["balanced_subsample"] = None,
		ccp_alpha: float = 0.0,
		max_samples: float | None = None,
		monotonic_cst: ArrayLike | None = None,
		categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
	) -> None:
		self.n_estimators = n_estimators
		self.criterion = criterion
		self.max_depth = max_depth
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_fraction_leaf = min_weight_fraction_leaf
		self.max_features = max_features
		self.max_leaf_nodes = max_leaf_nodes
		self.min_impurity_decrease = min_impurity_decrease
		self.bootstrap = bootstrap
		self.oob_score = oob_score
		self.random_state = random_state
		self.warm_start = warm_start
		self.class_weight = class_weight
		self.ccp_alpha = ccp_alpha
		self.max_samples = max_samples
		self.monotonic_cst = monotonic_cst
		self.categorical_features = categorical_features

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Grow each tree on a bootstrap sample with a random subset of features at each split."""
		self._check_sampling()
		x = as_matrix(x, allow_nan=True)
		classes, codes = as_class_codes(y)
		check_same_length(len(codes), len(x))
		if self.oob_score and len(classes) > 1 and any(len(output) != 2 for output in classes):
			raise ValueError("Out-of-bag estimation needs 2 classes in each of several outputs")
		if self._continues():
			check_classes(classes, self.classes_)

		if self.warm_start and self.class_weight in ("balanced", "balanced_subsample"):
			warn_caller(
				'class_weight presets "balanced" or "balanced_subsample" are not recommended for '
				"warm_start if the fitted data differs from the full dataset. Pass weights "
				"computed on the full dataset as class_weight instead.",
				UserWarning,
			)

		weights = as_nonnegative_weights(sample_weight, len(x))
		weighted = sample_weight is not None
		subsample_weights = None
		if self.class_weight == "balanced_subsample":

			def subsample_weights(repeats: np.ndarray) -> np.ndarray:
				return class_sample_weights("balanced", classes, codes, repeats)

		else:
			weights = weights * class_sample_weights(self.class_weight, classes, codes)
			weighted = weighted or self.class_weight is not None
		if not weights.any():
			raise ValueError("The class weights leave every sample with zero weight")

		params = self._tree_params()
		self._grow(
			x,
			codes.astype(np.float64),
			weights,
			lambda seed: DecisionTreeClassifier(**params, random_state=seed),
			weighted=weighted,
			subsample_weights=subsample_weights,
		)

		single = len(classes) == 1
		self.estimator_ = DecisionTreeClassifier()
		self.classes_ = classes[0] if single else classes
		self.n_classes_ = len(classes[0]) if single else [len(output) for output in classes]

		if self.oob_score:
			# Several outputs have 2 classes each, so their probabilities stack.
			decisions = self._oob_mean(
				x,
				(len(classes[0]), len(classes)),
				lambda tree, rows: np.stack(_by_output(tree.predict_proba(rows)), axis=-1),
			)
			self.oob_decision_function_ = decisions[..., 0] if single else decisions
			self.oob_score_ = self._oob_score_of(codes, decisions.argmax(axis=1), _accuracy)

		return self

	def predict_proba(self, x: ArrayLike) -> np.ndarray | list[np.ndarray]:
		"""Mean class probabilities of the trees, 1 array per output if several."""
		x = self._as_new_samples(x, allow_nan=True)
		per_tree = [_by_output(tree.predict_proba(x)) for tree in self.estimators_]
		means = [np.mean(output, axis=0) for output in zip(*per_tree, strict=True)]

		return means if isinstance(self.classes_, list) else means[0]


def _by_output(probabilities: np.ndarray | list[np.ndarray]) -> list[np.ndarray]:
	return probabilities if isinstance(probabilities, list) else [probabilities]


def _accuracy(truth: np.ndarray, predicted: np.ndarray) -> float:
	return float(matches(truth, predicted).mean())
