"""Random Forest Regressor."""

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.estimator import Regressor
from minisk._core.inputs import as_columns, as_matrix, as_nonnegative_weights
from minisk._core.random import Seed
from minisk._core.scores import r2
from minisk.ensemble._forest import Forest, OobScore
from minisk.tree import DecisionTreeRegressor


class RandomForestRegressor(Regressor, Forest[DecisionTreeRegressor]):
	"""Random Forest Regressor."""

	oob_prediction_: np.ndarray

	def __init__(
		self,
		n_estimators: int = 100,
		*,
		criterion: Literal["squared_error", "absolute_error", "poisson"] = "squared_error",
		max_depth: int | None = None,
		min_samples_split: float = 2,
		min_samples_leaf: float = 1,
		min_weight_fraction_leaf: float = 0.0,
		max_features: int | float | Literal["sqrt", "log2"] | None = 1.0,
		max_leaf_nodes: int | None = None,
		min_impurity_decrease: float = 0.0,
		bootstrap: bool = True,
		oob_score: OobScore = False,
		random_state: Seed = None,
		warm_start: bool = False,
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
		self.ccp_alpha = ccp_alpha
		self.max_samples = max_samples
		self.monotonic_cst = monotonic_cst
		self.categorical_features = categorical_features

	def fit(self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Grow each tree on a bootstrap sample with a random subset of features at each split."""
		self._check_sampling()
		x = as_matrix(x, allow_nan=True)
		targets = as_columns(y).astype(np.float64)
		if len(targets) != len(x):
			raise ValueError(f"y has {len(targets)} samples, but x has {len(x)}")

		params = self._tree_params()
		self._grow(
			x,
			targets,
			as_nonnegative_weights(sample_weight, len(x)),
			lambda seed: DecisionTreeRegressor(**params, random_state=seed),
			weighted=sample_weight is not None,
		)
		self.estimator_ = DecisionTreeRegressor()

		if self.oob_score:
			predictions = self._oob_mean(
				x, (self.n_outputs_,), lambda tree, rows: tree.predict(rows).reshape(len(rows), -1)
			)
			self.oob_prediction_ = predictions[:, 0] if self.n_outputs_ == 1 else predictions
			self.oob_score_ = self._oob_score_of(targets, predictions, _r2)

		return self

	def predict(self, x: ArrayLike) -> np.ndarray:
		"""Mean target of the trees, with 1 column per output if several."""
		x = self._as_new_samples(x, allow_nan=True)

		return np.mean([tree.predict(x) for tree in self.estimators_], axis=0)


def _r2(truth: np.ndarray, predicted: np.ndarray) -> float:
	return r2(truth, predicted, np.ones(len(truth)))
