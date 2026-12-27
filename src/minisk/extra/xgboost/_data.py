"""Conversion of the samples, targets and weights between the user's arrays and the training's."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_whole_numbers
from minisk._ranking.gains import exponential_gains
from minisk._ranking.groups import Groups

MAX_CATEGORY = 2**24
MAX_DEGREE = 31
FEATURE_TYPES = {"q": False, "float": False, "int": False, "i": False, "c": True}


@dataclass(frozen=True)
class TrainingData:
	"""Samples with their targets, weights and starting raw scores."""

	samples: np.ndarray
	targets: np.ndarray
	weights: np.ndarray
	margins: np.ndarray


def as_samples(x: ArrayLike, missing: float, *, fitting: bool) -> np.ndarray:
	"""Samples as float32, with NaN in place of the missing values."""
	samples = np.asarray(x)
	if samples.dtype.kind not in "biuf":
		raise ValueError(f"x must hold numbers, got {samples.dtype}")
	if samples.ndim != 2:
		raise ValueError(f"Expected a 2D array, got {samples.ndim}D")
	if samples.shape[1] == 0:
		raise ValueError("x must have at least 1 column")

	samples = samples.astype(np.float32)
	if not np.isnan(missing):
		samples[samples == missing] = np.nan

	infinite = np.isinf(samples)
	if infinite.any():
		if fitting:
			raise ValueError("Input data contains inf while missing is not set to inf")

		# Every threshold is finite, so the largest float32 values go the same way as inf.
		samples[infinite] = np.copysign(np.finfo(np.float32).max, samples[infinite])

	return samples


def categorical_features(feature_types: Sequence[str] | None, n_features: int) -> np.ndarray:
	"""Whether each feature is categorical, from types such as ``"q"`` and ``"c"``."""
	if feature_types is None:
		return np.zeros(n_features, dtype=bool)

	types = list(feature_types) if isinstance(feature_types, list | tuple) else None
	if types is None or len(types) != n_features or any(t not in FEATURE_TYPES for t in types):
		raise ValueError(
			f"feature_types must list one of {sorted(FEATURE_TYPES)} for each of the "
			f"{n_features} features, got {feature_types!r}"
		)

	return np.array([FEATURE_TYPES[t] for t in types])


def check_categories(x: np.ndarray, categorical: np.ndarray) -> None:
	"""Raise an error if a categorical feature holds a value that is not a category."""
	values = x[:, categorical]
	present = values[~np.isnan(values)]
	if ((present < 0) | (present >= MAX_CATEGORY)).any():
		raise ValueError(
			"Categorical value should be non-negative and less than "
			f"{MAX_CATEGORY} in training data"
		)


def as_targets(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Targets as float32 values in float64, one row per sample."""
	targets = np.asarray(y)
	if targets.dtype.kind not in "biuf":
		raise ValueError(f"y must hold numbers, got {targets.dtype}")
	if targets.ndim not in (1, 2) or len(targets) != n_samples:
		raise ValueError(f"y must have {n_samples} rows in a 1D or 2D array, got {targets.shape}")

	targets = targets.astype(np.float32).astype(np.float64)
	if not np.isfinite(targets).all():
		raise ValueError("Label contains NaN, infinity or a value too large")

	return targets


def as_target_columns(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Targets as ``as_targets`` gives them, with one column per output."""
	targets = as_targets(y, n_samples)

	return targets[:, np.newaxis] if targets.ndim == 1 else targets


def as_sample_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray:
	"""Sample weights as float32 values in float64, 1 for every sample if there are none."""
	if sample_weight is None:
		return np.ones(n_samples)

	weights = np.asarray(sample_weight)
	if weights.dtype.kind not in "biuf" or weights.shape != (n_samples,):
		raise ValueError(f"sample_weight must be {n_samples} numbers, got shape {weights.shape}")

	weights = weights.astype(np.float32).astype(np.float64)
	if not np.isfinite(weights).all() or (weights < 0).any():
		raise ValueError("Weights must be finite and non-negative")
	if n_samples and not weights.any():
		raise ValueError("Weights must contain at least one non-zero value")

	return weights


def as_feature_weights(feature_weights: ArrayLike | None, n_features: int) -> np.ndarray | None:
	"""Weights by which the features are drawn, one per feature."""
	if feature_weights is None:
		return None

	weights = np.asarray(feature_weights, dtype=np.float64)
	if weights.shape != (n_features,):
		raise ValueError(f"feature_weights must have {n_features} values, got {weights.shape}")

	if not np.isfinite(weights).all() or (weights < 0).any():
		raise ValueError("Feature weight must be finite and non-negative")

	return weights


@dataclass(frozen=True)
class QueryGroups:
	"""Groups of the samples to rank with a weight for each, and whether those were given."""

	groups: Groups
	weights: np.ndarray
	weighted: bool

	@property
	def row_weights(self) -> np.ndarray:
		"""Weight of the group of each sample."""
		return self.weights[self.groups.codes]


def as_query_groups(
	group: ArrayLike | None,
	qid: ArrayLike | None,
	sample_weight: ArrayLike | None,
	n_samples: int,
) -> QueryGroups:
	"""Groups given by their sizes or by the query of each sample, with a weight for each."""
	if group is not None and qid is not None:
		raise ValueError("Only one of `group` and `qid` can be given")
	if group is not None:
		sizes = as_whole_numbers("group", group, low=1).astype(np.int64)
		codes = np.repeat(np.arange(len(sizes)), sizes)
	elif qid is not None:
		codes = _codes_of_queries(qid)
	else:
		raise ValueError("Either `group` or `qid` is required for ranking task")
	if len(codes) != n_samples:
		raise ValueError(
			f"Invalid query group structure. The groups have {len(codes)} rows in all, "
			f"but the data has {n_samples}."
		)

	groups = Groups(codes)
	if sample_weight is not None and np.shape(sample_weight) != (len(groups),):
		raise ValueError(
			"Size of weight must equal to the number of query groups when ranking group is used."
		)

	weights = as_sample_weights(sample_weight, len(groups))

	return QueryGroups(groups, weights, sample_weight is not None)


def as_gains(labels: np.ndarray, *, exponential: bool) -> np.ndarray:
	"""Gain of each relevance degree, which is the degree itself unless ``exponential``."""
	if not exponential:
		if (labels < 0).any():
			raise ValueError("Relevance degrees must be non-negative")

		return labels

	if (labels < 0).any() or (labels != np.floor(labels)).any():
		raise ValueError(
			"When using relevance degree as target, label must be either 0 or positive integer."
		)
	if (labels > MAX_DEGREE).any():
		raise ValueError(
			f"Relevance degrees must be at most {MAX_DEGREE} when the exponential NDCG gain "
			"function is used. Set `ndcg_exp_gain` to False to use custom gains."
		)

	return exponential_gains(labels)


def as_ranking_scores(margins: np.ndarray) -> np.ndarray:
	"""Scores of a single column as float32 values in float64."""
	# Equal scores keep the order of the samples, which rounding errors of float64 sums would break.
	return margins[:, 0].astype(np.float32).astype(np.float64)


def check_relevance(name: str, labels: np.ndarray) -> None:
	"""Raise an error if a label is not 0 or 1."""
	if not np.isin(labels, (0, 1)).all():
		raise ValueError(f"{name} can only be used with binary labels.")


def as_margins(base_margin: ArrayLike | None, n_samples: int, n_outputs: int) -> np.ndarray | None:
	"""Starting raw scores of the samples, one column per output."""
	if base_margin is None:
		return None

	margins = np.asarray(base_margin, dtype=np.float64)
	if margins.ndim == 1 and n_outputs == 1:
		margins = margins[:, np.newaxis]
	if margins.shape != (n_samples, n_outputs) or not np.isfinite(margins).all():
		raise ValueError(
			f"base_margin must be finite with shape ({n_samples}, {n_outputs}), got {margins.shape}"
		)

	return margins.astype(np.float32).astype(np.float64)


class Categories:
	"""Number of categories of each categorical feature, one more than the largest seen."""

	def __init__(self, x: np.ndarray, categorical: np.ndarray) -> None:
		self.features = np.flatnonzero(categorical)
		self.counts = np.zeros(x.shape[1], dtype=np.intp)
		for feature in self.features:
			column = x[:, feature]
			present = column[~np.isnan(column)]
			self.counts[feature] = int(present.max()) + 1 if len(present) else 0

	def encode(self, x: np.ndarray) -> np.ndarray:
		"""Copy of ``x`` with each category truncated, and its count if it is past the largest."""
		encoded = x.copy()

		for feature in self.features:
			column = np.trunc(x[:, feature])
			count = self.counts[feature]
			known = (column >= 0) & (column < count)
			encoded[:, feature] = np.where(np.isnan(column), np.nan, np.where(known, column, count))

		return encoded


def squeezed(values: np.ndarray) -> np.ndarray:
	"""Values of a single column as a 1D array, or every column as it is."""
	return values[:, 0] if values.shape[1] == 1 else values


def _codes_of_queries(qid: ArrayLike) -> np.ndarray:
	queries = as_whole_numbers("qid", qid)
	if (queries[1:] < queries[:-1]).any():
		raise ValueError("`qid` must be sorted in non-decreasing order along with data.")

	return np.cumsum(np.diff(queries, prepend=queries[:1]) != 0)
