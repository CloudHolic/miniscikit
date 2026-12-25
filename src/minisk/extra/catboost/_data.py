"""Checks and conversions of the samples, targets, weights and starting scores."""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._ranking.groups import Groups

MISSING_TEXTS = frozenset(
	(
		*("", "-", "nan", "NaN", "NAN", "-nan", "-NaN", "NULL", "null", "Null", "none", "None"),
		*("NA", "Na", "na", "N/A", "n/a", "#N/A", "#N/A N/A", "#NA"),
		*("1.#IND", "-1.#IND", "1.#QNAN", "-1.#QNAN"),
	)
)


@dataclass(frozen=True)
class Samples:
	"""Numerical features in single precision, and the categorical ones as texts."""

	numbers: np.ndarray
	categories: dict[int, np.ndarray]

	def __len__(self) -> int:
		return len(self.numbers)

	@property
	def n_features(self) -> int:
		"""Number of features of either kind."""
		return self.numbers.shape[1]

	@property
	def categorical(self) -> np.ndarray:
		"""Whether each feature is categorical."""
		return np.isin(np.arange(self.n_features), list(self.categories))

	def rows(self, chosen: np.ndarray) -> Samples:
		"""Samples at the ``chosen`` positions, or where ``chosen`` is True."""
		return Samples(
			self.numbers[chosen],
			{feature: texts[chosen] for feature, texts in self.categories.items()},
		)


@dataclass(frozen=True)
class TargetRows:
	"""Targets of some rows, with all that a loss or a metric reads next to them."""

	y: np.ndarray
	weights: np.ndarray
	groups: Groups | None

	def __len__(self) -> int:
		return len(self.y)

	def rows(self, chosen: np.ndarray | slice) -> TargetRows:
		"""Targets at the ``chosen`` positions with all that belongs to them."""
		groups = None if self.groups is None else self.groups.rows(chosen)

		return TargetRows(self.y[chosen], self.weights[chosen], groups)


@dataclass(frozen=True)
class TrainingData:
	"""Samples with their targets and, if any, the scores that training starts from."""

	samples: Samples
	targets: TargetRows
	baseline: np.ndarray | None

	def rows(self, chosen: np.ndarray) -> TrainingData:
		"""Samples at the ``chosen`` positions with all that belongs to them."""
		baseline = None if self.baseline is None else self.baseline[chosen]

		return TrainingData(self.samples.rows(chosen), self.targets.rows(chosen), baseline)

	def start(self, base: np.ndarray) -> np.ndarray:
		"""Raw scores before the first tree of a model that starts from ``base``."""
		scores = np.zeros((len(self.samples), len(base))) + base

		return scores if self.baseline is None else scores + self.baseline


def joined(parts: list[Samples]) -> Samples:
	"""Rows of all the ``parts`` one after another."""
	return Samples(
		np.concatenate([part.numbers for part in parts]),
		{
			feature: np.concatenate([part.categories[feature] for part in parts])
			for feature in parts[0].categories
		},
	)


def as_table(X: ArrayLike, *, one_row: bool) -> ArrayLike:
	"""Samples in two dimensions, where a single one is a row or a column."""
	if np.ndim(X) != 1:
		return X

	values = X if isinstance(X, np.ndarray) else np.asarray(X, dtype=object)

	return values[np.newaxis] if one_row else values[:, np.newaxis]


def as_samples(X: ArrayLike, categorical: Collection[int]) -> Samples:
	"""Samples with the features at the ``categorical`` indices taken as categories."""
	# Mixed columns of a nested list keep their own types only as objects.
	values = (
		X if isinstance(X, np.ndarray) else np.asarray(X, dtype=object if categorical else None)
	)
	if values.dtype.kind == "c":
		raise ValueError("Complex data not supported")
	if values.dtype.kind not in "biufOSU":
		raise ValueError(f"X must hold numbers or strings, got {values.dtype}")
	if values.ndim != 2:
		raise ValueError(f"Expected a 2D array, got {values.ndim}D")
	if not values.shape[1]:
		raise ValueError("Input data must have at least one feature")
	if categorical and values.dtype.kind == "f":
		raise ValueError(
			"X holds floating point numbers, which can't be categories. "
			"Categorical features must be integers or strings"
		)

	categories = {feature: _as_texts(values[:, feature], feature) for feature in categorical}
	if values.dtype.kind in "OSU":
		numbers = np.zeros(values.shape, dtype=np.float32)
		for feature in range(values.shape[1]):
			if feature not in categories:
				numbers[:, feature] = _as_numbers(values[:, feature], feature)
	else:
		numbers = _single(values)
		numbers[:, list(categories)] = 0

	return Samples(numbers, categories)


def categorical_indices(value: object, n_features: int) -> tuple[int, ...]:
	"""Sorted indices of the categorical features given as a list or an array."""
	if value is None:
		return ()
	if not isinstance(value, list | np.ndarray):
		raise ValueError(
			f"Invalid cat_features type={type(value)}: must be a list or a NumPy array"
		)

	for position, feature in enumerate(value):
		if isinstance(feature, bool | np.bool_) or not isinstance(feature, int | np.integer):
			raise ValueError(
				f"Invalid cat_features[{position}] = {feature!r} value: must be an integer"
			)
		if not 0 <= feature < n_features:
			raise ValueError(
				f"Invalid cat_features[{position}] = {feature} value: "
				f"index must be in [0, {n_features})"
			)

	return tuple(sorted({int(feature) for feature in value}))


def as_targets(y: ArrayLike, n_samples: int, *, allow_nan: bool = False) -> np.ndarray:
	"""Numerical targets rounded to single precision, one column per target."""
	values = as_target_array(y, n_samples)
	if values.dtype.kind in "OSU":
		values = np.stack([_as_numbers(column, None) for column in values.T], axis=1)
	targets = _single(values).astype(np.float64)
	if np.isnan(targets).any() and not allow_nan:
		raise ValueError("NaN values are not supported for target")
	if np.isinf(targets).any():
		raise ValueError("Target holds infinity or a value too large for single precision")

	return targets


def as_target_array(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Targets of any type, one column per target."""
	values = np.asarray(y)
	if values.ndim == 1:
		values = values[:, np.newaxis]
	if values.ndim != 2 or not values.shape[1] or values.dtype.kind not in "biufOSU":
		raise ValueError(
			f"y must hold numbers or strings in a 1D or 2D array, got {values.dtype} "
			f"in an array of shape {values.shape}"
		)
	if len(values) != n_samples:
		raise ValueError(
			f"Length of label={len(values)} and length of data={n_samples} is different."
		)
	if not n_samples:
		raise ValueError("Labels variable is empty.")

	return values


def as_weights(given: ArrayLike | None, n_samples: int, name: str = "weight") -> np.ndarray | None:
	"""Weights rounded to single precision, or None if there are none."""
	if given is None:
		return None

	values = np.asarray(given)
	if values.ndim != 1 or values.dtype.kind not in "biuf":
		raise ValueError(
			"Weights must be 1 dimensional data with elements of an integer or a floating-point "
			f"type, got {values.dtype} in an array of shape {values.shape}"
		)
	if len(values) != n_samples:
		raise ValueError(
			f"Length of {name}={len(values)} and length of data={n_samples} are different."
		)

	weights = _single(values).astype(np.float64)
	if not np.isfinite(weights).all() or (weights < 0).any():
		raise ValueError("Weights must be finite and non-negative")
	if not weights.any():
		raise ValueError("All data in Weights is 0")

	return weights


def as_baseline(baseline: ArrayLike | None, n_samples: int, n_outputs: int) -> np.ndarray | None:
	"""Starting scores, one column per output, or None if there are none."""
	if baseline is None:
		return None

	values = np.asarray(baseline)
	if values.dtype.kind not in "biuf":
		raise ValueError(f"baseline must hold numbers, got {values.dtype}")
	scores = values[:, np.newaxis] if values.ndim == 1 else values
	if scores.shape != (n_samples, n_outputs):
		raise ValueError(
			f"baseline must have the shape {(n_samples, n_outputs)}, got {values.shape}"
		)
	scores = _single(scores).astype(np.float64)
	if not np.isfinite(scores).all():
		raise ValueError("baseline holds NaN or infinity")

	return scores


def training_data(
	samples: Samples,
	targets: np.ndarray,
	weights: np.ndarray | None,
	multipliers: np.ndarray | None,
	baseline: np.ndarray | None,
	groups: Groups | None = None,
) -> TrainingData:
	"""Samples with their targets, and weights that include those of their classes."""
	if weights is None:
		weights = np.ones(len(samples))
	if multipliers is not None:
		weights = weights * multipliers[targets[:, 0].astype(np.intp)]

	return TrainingData(samples, TargetRows(targets, weights, groups), baseline)


def _single(values: np.ndarray) -> np.ndarray:
	"""A copy in single precision, where values out of its range become infinite."""
	with np.errstate(over="ignore"):
		return values.astype(np.float32)


def _as_numbers(column: np.ndarray, feature: int | None) -> np.ndarray:
	return _single(np.array([_number(value, feature) for value in column.tolist()], np.float64))


def _number(value: object, feature: int | None) -> float:
	"""Number held by an object or written as a text, NaN for the texts of a missing value."""
	if isinstance(value, bytes):
		value = value.decode()
	if value is None or (isinstance(value, str) and value in MISSING_TEXTS):
		return np.nan
	if isinstance(value, int | float | np.number | np.bool_ | str) and not isinstance(
		value, np.complexfloating
	):
		try:
			return float(value)
		except ValueError:
			pass

	where = "y" if feature is None else f"feature {feature}"
	raise ValueError(f"Bad value for {where}: cannot convert {value!r} to float")


def _as_texts(column: np.ndarray, feature: int) -> np.ndarray:
	"""Text of each category, the same for an integer and the text that writes it."""
	if column.dtype.kind == "b":
		column = column.astype(np.int8)
	if column.dtype.kind in "iuU":
		return column.astype(str)

	return np.array([_category(value, feature) for value in column.tolist()], dtype=str)


def _category(value: object, feature: int) -> str:
	if isinstance(value, bytes):
		return value.decode()
	if isinstance(value, bool | np.bool_ | int | np.integer):
		return str(int(value))
	if isinstance(value, str):
		return str(value)

	raise ValueError(
		f"Invalid type for cat_feature[{feature}]={value!r}: cat_features must be integer or "
		"string, real number values and NaN values should be converted to string."
	)
