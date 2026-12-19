"""Conversion of user inputs into validated arrays."""

import numpy as np
from numpy.typing import ArrayLike


def as_floats(values: ArrayLike) -> np.ndarray:
	"""Convert the input to a float64 array, or keep it if it is float32."""
	array = np.asarray(values)
	if array.dtype.kind == "c":
		raise ValueError("Complex data is not supported")

	return array if array.dtype in (np.float32, np.float64) else array.astype(np.float64)


def as_matrix(values: ArrayLike, *, allow_nan: bool = False, copy: bool = False) -> np.ndarray:
	"""Convert the input to a non-empty float matrix with one row per sample."""
	matrix = as_floats(values)
	if matrix.ndim != 2:
		raise ValueError(f"Expected a 2D array, got {matrix.ndim}D")
	if matrix.size == 0:
		raise ValueError(f"Expected at least one sample and one feature, got shape {matrix.shape}")

	if np.isinf(matrix).any() or (not allow_nan and np.isnan(matrix).any()):
		raise ValueError(
			"Input contains infinity" if allow_nan else "Input contains NaN or infinity"
		)

	return matrix.copy() if copy and np.may_share_memory(matrix, values) else matrix


def as_columns(values: ArrayLike) -> np.ndarray:
	"""Convert the input to a finite float matrix, making a 1D array its only column."""
	array = np.asarray(values)

	return as_matrix(array[:, np.newaxis] if array.ndim == 1 else array)


def as_vector(values: ArrayLike, n_samples: int) -> np.ndarray:
	"""Convert the input to a finite float64 vector with one value per sample."""
	vector = as_floats(values).astype(np.float64, copy=False)
	if vector.shape != (n_samples,):
		raise ValueError(f"Expected {n_samples} values in a 1D array, got shape {vector.shape}")
	if not np.isfinite(vector).all():
		raise ValueError("Input contains NaN or infinity")

	return vector


def as_feature_names(input_features: ArrayLike | None, n_features: int) -> np.ndarray:
	"""Convert feature names to an object array, using ``x0``, ``x1``, ... if none are given."""
	if input_features is None:
		return np.array([f"x{i}" for i in range(n_features)], dtype=object)

	names = np.asarray(input_features, dtype=object)
	if names.shape != (n_features,):
		raise ValueError(f"Expected {n_features} feature names, got {names.shape}")

	return names


def as_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray:
	"""Convert sample weights to a vector, weighting every sample equally if there are none."""
	if sample_weight is None:
		return np.ones(n_samples)

	weights = as_vector(sample_weight, n_samples)
	if not weights.any():
		raise ValueError("At least one sample weight must be non-zero")

	return weights


def as_nonnegative_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray:
	"""Convert the sample weights as ``as_weights`` does, rejecting negative ones."""
	weights = as_weights(sample_weight, n_samples)
	if (weights < 0).any():
		raise ValueError("Sample weights must be non-negative")

	return weights
