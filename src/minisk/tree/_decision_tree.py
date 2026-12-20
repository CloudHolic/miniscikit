"""Decision trees."""

import math
from collections.abc import Collection
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.bunch import Bunch
from minisk._core.class_weights import ClassWeight, class_sample_weights
from minisk._core.estimator import Estimator, LogProbabilityClassifier, Regressor
from minisk._core.inputs import as_columns, as_matrix, as_nonnegative_weights
from minisk._core.labels import as_class_codes
from minisk._core.parameters import check_at_least, check_counts
from minisk._core.random import Seed, as_generator
from minisk._trees.absolute import AbsoluteMeasure
from minisk._trees.candidates import TreeSplitRules
from minisk._trees.categories import CategoryCodes
from minisk._trees.growth import TreeGrowthRules, grow_greedy
from minisk._trees.measures import Measure
from minisk._trees.objectives import Entropy, Gini, Poisson, SquaredError
from minisk._trees.pruning import prune, pruning_path
from minisk._trees.random_splits import RandomSplits
from minisk._trees.splits import SortedSplits
from minisk._trees.structure import Tree
from minisk._trees.sums import SumMeasure

type MaxFeatures = int | float | Literal["sqrt", "log2"] | None


class _DecisionTree(Estimator):
	tree_: Tree
	max_features_: int
	n_outputs_: int
	is_categorical_: np.ndarray | None
	_category_codes: CategoryCodes | None

	splitter: Literal["best", "random"]
	max_depth: int | None
	min_samples_split: float
	min_samples_leaf: float
	min_weight_fraction_leaf: float
	max_features: MaxFeatures
	random_state: Seed
	max_leaf_nodes: int | None
	min_impurity_decrease: float
	ccp_alpha: float
	monotonic_cst: ArrayLike | None
	categorical_features: ArrayLike | Literal["from_dtype"] | None

	def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Grow the tree on the samples."""
		raise NotImplementedError

	def apply(self, X: ArrayLike) -> np.ndarray:
		"""Leaf that each sample reaches."""
		X = self._as_tree_samples(X)

		return self.tree_.apply(X)

	def get_depth(self) -> int:
		"""Depth of the tree, 0 for single leaf."""
		self._check_fitted()

		return self.tree_.max_depth

	def get_n_leaves(self) -> int:
		"""Number of leaves of the tree."""
		self._check_fitted()

		return self.tree_.n_leaves

	def cost_complexity_pruning_path(
		self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
	) -> Bunch:
		"""Effective alphas of the subtrees pruned in turn, with the leaf impurity after each."""
		grown = type(self)(**(self.get_params() | {"ccp_alpha": 0.0}))
		alphas, impurities = pruning_path(grown.fit(X, y, sample_weight).tree_)

		return Bunch(ccp_alphas=alphas, impurities=impurities)

	@property
	def feature_importances_(self) -> np.ndarray:
		"""Normalized impurity decrease from the splits on each feature."""
		self._check_fitted()
		tree = self.tree_
		if tree.impurity is None or tree.weighted_n_node_samples is None:
			raise ValueError("tree_ needs impurity and weighted_n_node_samples")

		weighted = tree.weighted_n_node_samples * tree.impurity
		split = tree.children_left != -1
		left, right = tree.children_left[split], tree.children_right[split]
		decrease = weighted[split] - weighted[left] - weighted[right]

		importances = np.bincount(tree.feature[split], decrease, minlength=self.n_features_in_)
		total = importances.sum()

		return importances / total if total > 0 else importances

	def _grow(
		self,
		X: np.ndarray,
		measure: Measure,
		n_outputs: int,
		weights: np.ndarray,
		categorical: np.ndarray | None,
	) -> None:
		n_samples, n_features = X.shape
		_check_choice("splitter", self.splitter, ("best", "random"))

		if categorical is not None and n_outputs > 1 and self.splitter == "best":
			raise ValueError(
				'Categorical features with splitter="best" are not supported with several outputs'
			)
		if self.monotonic_cst is not None and n_outputs > 1:
			raise ValueError("Monotonic constraints are not supported with several outputs")

		directions = _as_directions(self.monotonic_cst, n_features)
		if categorical is not None and directions[categorical].any():
			raise ValueError("Categorical features cannot have monotonic constraints")

		rules, leaf_size = self._rules(n_samples, n_features)
		category_codes = None if categorical is None else CategoryCodes(X, categorical)
		if category_codes is not None:
			X = category_codes.encode(X)

		leaf_weight = self.min_weight_fraction_leaf * weights.sum()
		n_categories = (
			np.zeros(n_features, dtype=np.intp)
			if category_codes is None
			else category_codes.n_categories
		)
		rng = as_generator(self.random_state)
		split_rules = TreeSplitRules()
		search = (
			SortedSplits(X, measure, split_rules, leaf_size, leaf_weight, n_categories, directions)
			if self.splitter == "best"
			else RandomSplits(
				X, measure, split_rules, leaf_size, leaf_weight, n_categories, directions, rng
			)
		)
		tree, _ = grow_greedy(search, np.flatnonzero(weights), rules, rng)

		self.tree_ = prune(tree, self.ccp_alpha) if self.ccp_alpha > 0 else tree
		self.max_features_ = rules.max_features
		self.n_features_in_ = n_features
		self.n_outputs_ = n_outputs
		self.is_categorical_ = categorical
		self._category_codes = category_codes

	def _rules(self, n_samples: int, n_features: int) -> tuple[TreeGrowthRules, int]:
		if self.max_depth is not None:
			check_counts(max_depth=self.max_depth)
		if self.max_leaf_nodes is not None and not (
			isinstance(self.max_leaf_nodes, int | np.integer) and self.max_leaf_nodes >= 2
		):
			raise ValueError(
				f"max_leaf_nodes must be None or at least 2, got {self.max_leaf_nodes!r}"
			)
		if not 0 <= self.min_weight_fraction_leaf <= 0.5:
			raise ValueError(
				f"min_weight_fraction_leaf must be in [0, 0.5], got {self.min_weight_fraction_leaf}"
			)

		check_at_least(
			0, min_impurity_decrease=self.min_impurity_decrease, ccp_alpha=self.ccp_alpha
		)

		split_size = _as_count(
			"min_samples_split", self.min_samples_split, n_samples, 2, closed=True
		)
		leaf_size = _as_count("min_samples_leaf", self.min_samples_leaf, n_samples, 1, closed=False)
		rules = TreeGrowthRules(
			self.max_depth,
			split_size,
			_as_feature_count(self.max_features, n_features),
			self.max_leaf_nodes,
			self.min_impurity_decrease,
		)

		return rules, leaf_size

	def _leaf_values(self, X: ArrayLike) -> np.ndarray:
		X = self._as_tree_samples(X)

		return self.tree_.predict(X)

	def _as_tree_samples(self, X: ArrayLike) -> np.ndarray:
		X = self._as_new_samples(X, allow_nan=True)

		return X if self._category_codes is None else self._category_codes.encode(X)


class DecisionTreeClassifier(LogProbabilityClassifier, _DecisionTree):
	"""Decision Tree Classifier."""

	classes_: np.ndarray | list[np.ndarray]
	n_classes_: np.integer | np.ndarray

	def __init__(
		self,
		*,
		criterion: Literal["gini", "entropy", "log_loss"] = "gini",
		splitter: Literal["best", "random"] = "best",
		max_depth: int | None = None,
		min_samples_split: float = 2,
		min_samples_leaf: float = 1,
		min_weight_fraction_leaf: float = 0.0,
		max_features: MaxFeatures = None,
		random_state: Seed = None,
		max_leaf_nodes: int | None = None,
		min_impurity_decrease: float = 0.0,
		class_weight: ClassWeight = None,
		ccp_alpha: float = 0.0,
		monotonic_cst: ArrayLike | None = None,
		categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
	) -> None:
		self.criterion = criterion
		self.splitter = splitter
		self.max_depth = max_depth
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_fraction_leaf = min_weight_fraction_leaf
		self.max_features = max_features
		self.random_state = random_state
		self.max_leaf_nodes = max_leaf_nodes
		self.min_impurity_decrease = min_impurity_decrease
		self.class_weight = class_weight
		self.ccp_alpha = ccp_alpha
		self.monotonic_cst = monotonic_cst
		self.categorical_features = categorical_features

	def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Grow the tree that splits the samples into groups of purer classes."""
		criteria = {"gini": Gini, "entropy": Entropy, "log_loss": Entropy}
		_check_choice("criterion", self.criterion, criteria)

		X = as_matrix(X, allow_nan=True)
		classes, codes = as_class_codes(y)
		_check_same_length(X, codes)

		weights = as_nonnegative_weights(sample_weight, len(X))
		weights = weights * class_sample_weights(self.class_weight, classes, codes)
		if not weights.any():
			raise ValueError("class_weight leaves no sample with a positive weight")

		n_classes = np.array([len(output) for output in classes])
		categorical = _as_categorical_mask(self.categorical_features, X.shape[1])
		if categorical is not None and n_classes.max() > 2 and self.splitter == "best":
			raise ValueError(
				'Categorical features with splitter="best" need binary classification, '
				f"got {n_classes.max()} classes"
			)
		if self.monotonic_cst is not None and n_classes.max() > 2:
			raise ValueError(
				f"Monotonic constraints need binary classification, got {n_classes.max()} classes"
			)

		objective = criteria[self.criterion](n_classes.tolist())
		measure = SumMeasure(objective.statistics(codes, weights), objective)
		self._grow(X, measure, len(classes), weights, categorical)

		single = len(classes) == 1
		self.classes_ = classes[0] if single else classes
		self.n_classes_ = n_classes[0] if single else n_classes

		return self

	def predict_proba(self, X: ArrayLike) -> np.ndarray | list[np.ndarray]:
		"""Class proportions of the leaf each sample reaches, 1 array per output if several."""
		values = self._leaf_values(X)
		if isinstance(self.classes_, list):
			return [values[:, output, : len(c)] for output, c in enumerate(self.classes_)]

		return values[:, 0, : len(self.classes_)]


class DecisionTreeRegressor(Regressor, _DecisionTree):
	"""Decision Tree Regressor."""

	def __init__(
		self,
		*,
		criterion: Literal["squared_error", "absolute_error", "poisson"] = "squared_error",
		splitter: Literal["best", "random"] = "best",
		max_depth: int | None = None,
		min_samples_split: float = 2,
		min_samples_leaf: float = 1,
		min_weight_fraction_leaf: float = 0.0,
		max_features: MaxFeatures = None,
		random_state: Seed = None,
		max_leaf_nodes: int | None = None,
		min_impurity_decrease: float = 0.0,
		ccp_alpha: float = 0.0,
		monotonic_cst: ArrayLike | None = None,
		categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
	) -> None:
		self.criterion = criterion
		self.splitter = splitter
		self.max_depth = max_depth
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf
		self.min_weight_fraction_leaf = min_weight_fraction_leaf
		self.max_features = max_features
		self.random_state = random_state
		self.max_leaf_nodes = max_leaf_nodes
		self.min_impurity_decrease = min_impurity_decrease
		self.ccp_alpha = ccp_alpha
		self.monotonic_cst = monotonic_cst
		self.categorical_features = categorical_features

	def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
		"""Grow the tree that splits the samples into groups of closer targets."""
		objectives = {"squared_error": SquaredError, "poisson": Poisson}
		_check_choice("criterion", self.criterion, [*objectives, "absolute_error"])

		X = as_matrix(X, allow_nan=True)
		targets = as_columns(y).astype(np.float64)
		_check_same_length(X, targets)
		weights = as_nonnegative_weights(sample_weight, len(X))

		if self.criterion == "poisson":
			_check_poisson_targets(targets, weights)

		categorical = _as_categorical_mask(self.categorical_features, X.shape[1])
		if self.criterion == "absolute_error":
			if categorical is not None:
				raise ValueError(
					'Categorical features are not supported with criterion="absolute_error"'
				)

			measure: Measure = AbsoluteMeasure(targets, weights)
		else:
			objective = objectives[self.criterion](targets.shape[1])
			measure = SumMeasure(objective.statistics(targets, weights), objective)

		self._grow(X, measure, targets.shape[1], weights, categorical)

		return self

	def predict(self, X: ArrayLike) -> np.ndarray:
		"""Mean target of the leaf each sample reaches, with 1 column per output if several."""
		values = self._leaf_values(X)[:, :, 0]

		return values[:, 0] if self.n_outputs_ == 1 else values


def _check_choice(name: str, value: object, choices: Collection[str]) -> None:
	if value not in choices:
		raise ValueError(f"{name} must be one of {', '.join(map(repr, choices))}, got {value!r}")


def _check_poisson_targets(targets: np.ndarray, weights: np.ndarray) -> None:
	if (targets < 0).any():
		raise ValueError("Poisson regression needs non-negative targets")
	if (weights @ targets <= 0).any():
		raise ValueError("Poisson regression needs targets with a positive weighted sum")


def _check_same_length(X: np.ndarray, targets: np.ndarray) -> None:
	if len(targets) != len(X):
		raise ValueError(f"y has {len(targets)} samples, but X has {len(X)}")


def _as_count(name: str, value: float, n_samples: int, minimum: int, *, closed: bool) -> int:
	"""Count given as is or as a fraction of ``n_samples``, in (0, 1] if ``closed``."""
	if isinstance(value, int | np.integer):
		if value >= minimum:
			return int(value)
	elif (
		isinstance(value, float | np.floating)
		and value > 0
		and (value <= 1 if closed else value < 1)
	):
		return max(minimum, math.ceil(value * n_samples))

	fraction = "(0, 1]" if closed else "(0, 1)"
	raise ValueError(
		f"{name} must be an integer of at least {minimum} or in {fraction}, got {value!r}"
	)


def _as_directions(monotonic_cst: ArrayLike | None, n_features: int) -> np.ndarray:
	if monotonic_cst is None:
		return np.zeros(n_features, dtype=np.intp)

	directions = np.asarray(monotonic_cst)
	if directions.shape != (n_features,):
		raise ValueError(
			f"monotonic_cst must have one value per feature ({n_features}), "
			f"got shape {directions.shape}"
		)
	if not np.isin(directions, (-1, 0, 1)).all():
		raise ValueError(f"monotonic_cst must hold only -1, 0 and 1, got {directions}")

	return directions.astype(np.intp)


def _as_feature_count(value: MaxFeatures, n_features: int) -> int:
	if value is None:
		return n_features
	if value == "sqrt":
		return max(1, math.isqrt(n_features))
	if value == "log2":
		return max(1, int(math.log2(n_features)))
	if isinstance(value, int | np.integer):
		if value >= 1:
			return int(value)
	elif isinstance(value, float | np.floating) and 0 < value <= 1:
		return max(1, int(value * n_features))

	raise ValueError(
		'max_features must be None, "sqrt", "log2", a positive integer or a fraction in (0, 1], '
		f"got {value!r}"
	)


def _as_categorical_mask(
	categorical_features: ArrayLike | Literal["from_dtype"] | None, n_features: int
) -> np.ndarray | None:
	if categorical_features is None:
		return None
	if isinstance(categorical_features, str):
		# Arrays have no dtypes that mark a column as categorical.
		if categorical_features == "from_dtype":
			return None

		raise ValueError(f'categorical_features must be "from_dtype", got {categorical_features!r}')

	features = np.asarray(categorical_features)
	if features.ndim == 0:
		raise ValueError(
			f"categorical_features must be a boolean mask or feature indices, got {features!r}"
		)

	features = features.ravel()
	if features.size == 0:
		return None

	if features.dtype == np.bool_:
		if features.shape != (n_features,):
			raise ValueError(
				f"A boolean categorical_features must have {n_features} values, got {features.size}"
			)
		mask = features
	elif features.dtype.kind in "iu":
		if ((features < 0) | (features >= n_features)).any():
			raise ValueError(f"categorical_features indices must be in [0, {n_features - 1}]")
		mask = np.zeros(n_features, dtype=bool)
		mask[features] = True
	elif features.dtype.kind == "U":
		raise ValueError("categorical_features cannot name features of data without feature names")
	else:
		raise ValueError(
			f"categorical_features must be a boolean mask or feature indices, got {features.dtype}"
		)

	return mask if mask.any() else None
