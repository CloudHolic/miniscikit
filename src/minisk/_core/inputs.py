"""Conversion of user inputs into validated arrays and values."""

from collections.abc import Mapping
from enum import Enum
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from minisk._core.caller import warn_caller
from minisk._core.parameters import check_choice
from minisk.exceptions import DataConversionWarning


def as_floats(values: ArrayLike) -> np.ndarray:
	"""The input as a float64 array, or as it is if it is float32."""
	array = np.asarray(values)
	if array.dtype.kind == "c":
		raise ValueError("Complex data is not supported")

	return array if array.dtype in (np.float32, np.float64) else array.astype(np.float64)


def as_single(values: np.ndarray) -> np.ndarray:
	"""``values`` rounded to single precision, still as float64."""
	return values.astype(np.float32).astype(np.float64)


def as_matrix(
	values: ArrayLike, *, allow_nan: bool = False, allow_infinity: bool = False, copy: bool = False
) -> np.ndarray:
	"""The input as a non-empty float matrix with one row per sample."""
	matrix = as_floats(values)
	if matrix.ndim != 2:
		raise ValueError(f"Expected a 2D array, got {matrix.ndim}D")
	if matrix.size == 0:
		raise ValueError(f"Expected at least one sample and one feature, got shape {matrix.shape}")

	refused = [
		name
		for name, allowed, found in (
			("NaN", allow_nan, np.isnan(matrix)),
			("infinity", allow_infinity, np.isinf(matrix)),
		)
		if not allowed and found.any()
	]
	if refused:
		raise ValueError(f"Input contains {' and '.join(refused)}")

	return matrix.copy() if copy and np.may_share_memory(matrix, values) else matrix


def as_distances(values: ArrayLike, *, allow_infinity: bool = False) -> np.ndarray:
	"""The input as a symmetric matrix of the distances between samples."""
	distances = as_matrix(values, allow_infinity=allow_infinity)
	if distances.shape[0] != distances.shape[1]:
		raise ValueError(f"Distances must form a square matrix, got shape {distances.shape}")
	if (distances < 0).any():
		raise ValueError("Distances must be non-negative")

	# Rounding may leave a little of both even in the distances of real samples.
	allowed = 1e-5 * distances[np.isfinite(distances)].max(initial=0)
	unequal = distances != distances.T

	if (np.abs(distances[unequal] - distances.T[unequal]) > allowed).any():
		raise ValueError("Distances must form a symmetric matrix")
	if (distances.diagonal() > allowed).any():
		raise ValueError("The distance of each sample to itself must be 0")

	return distances


def as_pair(
	first: ArrayLike,
	second: ArrayLike | None,
	*,
	allow_nan: bool = False,
	allow_infinity: bool = False,
	copy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
	"""Two matrices of the same features and type, which are one array if there is no second."""
	a = as_matrix(first, allow_nan=allow_nan, allow_infinity=allow_infinity, copy=copy)
	if second is None or second is first:
		return a, a

	b = as_matrix(second, allow_nan=allow_nan, allow_infinity=allow_infinity, copy=copy)
	if a.shape[1] != b.shape[1]:
		raise ValueError(f"x has {a.shape[1]} features, but y has {b.shape[1]}")

	dtype = np.result_type(a, b)
	return a.astype(dtype, copy=False), b.astype(dtype, copy=False)


def as_columns(values: ArrayLike) -> np.ndarray:
	"""The input as a finite float matrix, whose only column is a 1D array."""
	array = np.asarray(values)

	return as_matrix(array[:, np.newaxis] if array.ndim == 1 else array)


def as_flat(values: ArrayLike) -> np.ndarray:
	"""The input as an array, which becomes 1D with a warning if it is a column."""
	array = np.asarray(values)
	if array.ndim != 2 or array.shape[1] != 1:
		return array

	warn_caller(
		"y is a column, but a 1D array is expected, so its shape is changed",
		DataConversionWarning,
	)

	return array[:, 0]


def as_vector(values: ArrayLike, n_samples: int) -> np.ndarray:
	"""The input as a finite float64 vector with one value per sample."""
	vector = as_floats(values).astype(np.float64, copy=False)
	if vector.shape != (n_samples,):
		raise ValueError(f"Expected {n_samples} values in a 1D array, got shape {vector.shape}")
	if not np.isfinite(vector).all():
		raise ValueError("Input contains NaN or infinity")

	return vector


def as_shaped(
	name: str, values: ArrayLike, shape: tuple[int, ...], dtype: DTypeLike = np.float64
) -> np.ndarray:
	"""The input as a finite array, which must have the given shape."""
	array = as_floats(values).astype(dtype)
	if array.shape != shape:
		raise ValueError(f"{name} must have the shape {shape}, got {array.shape}")
	if not np.isfinite(array).all():
		raise ValueError(f"{name} contains NaN or infinity")

	return array


def as_feature_names(input_features: ArrayLike | None, n_features: int) -> np.ndarray:
	"""Feature names as an object array, which are ``x0``, ``x1``, ... if none are given."""
	if input_features is None:
		return np.array([f"x{i}" for i in range(n_features)], dtype=object)

	names = np.asarray(input_features, dtype=object)
	if names.shape != (n_features,):
		raise ValueError(f"Expected {n_features} feature names, got {names.shape}")

	return names


def as_weights(
	sample_weight: ArrayLike | None, n_samples: int, *, allow_scalar: bool = False
) -> np.ndarray:
	"""Sample weights as a vector, which are all 1 if none are given."""
	if sample_weight is None:
		return np.ones(n_samples)
	if allow_scalar and np.ndim(sample_weight) == 0:
		sample_weight = np.full(n_samples, as_real("sample_weight", sample_weight))

	weights = as_vector(sample_weight, n_samples)
	if not weights.any():
		raise ValueError("At least one sample weight must be non-zero")

	return weights


def as_nonnegative_weights(
	sample_weight: ArrayLike | None, n_samples: int, *, allow_scalar: bool = False
) -> np.ndarray:
	"""Sample weights as those of ``as_weights``, none of which may be negative."""
	weights = as_weights(sample_weight, n_samples, allow_scalar=allow_scalar)
	if (weights < 0).any():
		raise ValueError("Sample weights must be non-negative")

	return weights


def as_integer(name: str, value: object, *, low: int | None = None, high: int | None = None) -> int:
	"""``value`` as an integer in the range, both ends of which are included."""
	if isinstance(value, bool) or not isinstance(value, int | np.integer):
		raise ValueError(f"{name} must be an integer, got {value!r}")
	if (low is not None and value < low) or (high is not None and value > high):
		raise ValueError(f"{name} must be {_range(low, high)}, got {value!r}")

	return int(value)


def as_whole_numbers(name: str, values: ArrayLike, *, low: int | None = None) -> np.ndarray:
	"""``values`` as a vector of whole numbers of any type, none of them below ``low``."""
	numbers = np.asarray(values)
	if numbers.ndim == 2 and numbers.shape[1] == 1:
		numbers = numbers[:, 0]
	if numbers.ndim != 1 or numbers.dtype.kind not in "biuf":
		raise ValueError(f"{name} must be a 1D array of integers, got {values!r}")
	if numbers.dtype.kind == "f" and not (np.isfinite(numbers) & (numbers % 1 == 0)).all():
		raise ValueError(f"{name} must hold integers only")
	if low is not None and (numbers < low).any():
		raise ValueError(f"{name} must hold integers of at least {low}, got {numbers.min()}")

	return numbers


def as_real(
	name: str,
	value: object,
	*,
	low: float | None = None,
	high: float | None = None,
	open_low: bool = False,
	open_high: bool = False,
	allow_infinity: bool = False,
) -> float:
	"""``value`` as a number in the range, whose ends are included unless open."""
	if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
		raise ValueError(f"{name} must be a real number, got {value!r}")

	number = float(value)
	below = low is not None and (number <= low if open_low else number < low)
	above = high is not None and (number >= high if open_high else number > high)
	refused = np.isnan(number) if allow_infinity else not np.isfinite(number)
	if refused or below or above:
		condition = _range(low, high, open_low=open_low, open_high=open_high)
		kind = "a number" if allow_infinity else "a finite number"
		expected = f"{kind} {condition}" if condition else kind
		raise ValueError(f"{name} must be {expected}, got {value!r}")

	return number


def as_flag(name: str, value: object) -> bool:
	"""``value`` as a boolean, given as one or as 0 or 1."""
	if not isinstance(value, bool | np.bool | int | np.integer) or value not in (0, 1):
		raise ValueError(f"{name} must be a boolean, got {value!r}")

	return bool(value)


def as_mapping(name: str, value: object) -> dict[str, Any]:
	"""``value`` as a new dictionary, which is empty if it is None."""
	if value is None:
		return {}
	if not isinstance(value, Mapping):
		raise ValueError(f"{name} must be a mapping, got {value!r}")

	return dict(value)


def as_directions(monotonic_cst: ArrayLike | None, n_features: int) -> np.ndarray:
	"""Direction, -1, 0 or 1, in which the output follows each feature."""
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


def as_categorical_mask(
	categorical_features: ArrayLike | Literal["from_dtype"] | None, n_features: int
) -> np.ndarray | None:
	"""Whether each feature is categorical, or None if none is."""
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


def as_member[E: Enum](name: str, value: E | str, kind: type[E]) -> E:
	"""Member of an enumeration given as itself or by its name."""
	if isinstance(value, kind):
		return value
	check_choice(name, value, [member.name for member in kind])

	return kind[str(value)]


def _range(
	low: float | None,
	high: float | None,
	*,
	open_low: bool = False,
	open_high: bool = False,
) -> str:
	if low is None and high is None:
		return ""
	if high is None:
		return f"{'greater than' if open_low else 'at least'} {low}"
	if low is None:
		return f"{'less than' if open_high else 'at most'} {high}"

	return f"in {'(' if open_low else '['}{low}, {high}{')' if open_high else ']'}"
