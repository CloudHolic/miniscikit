"""Input validation helpers."""

import numbers
from collections.abc import Sized
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk.exceptions import NotFittedError


def check_array(
	array: ArrayLike,
	*,
	dtype: type[np.generic] | list[type[np.generic]] | Literal["numeric"] | None = "numeric",
	copy: bool = False,
	ensure_all_finite: bool | Literal["allow-nan"] = True,
	ensure_2d: bool = True,
) -> np.ndarray:
	"""Convert the input to a non-empty array and validate its shape and values.

	``dtype="numeric"`` keeps numeric dtypes and converts objects to float64. A list of dtypes
	keeps the input dtype if it is listed and converts to the first entry otherwise.
	"""
	result = np.asarray(array)

	if dtype == "numeric":
		if result.dtype.kind in "US":
			raise ValueError("Expected numeric data, got strings")

		dtype = np.float64 if result.dtype.kind == "O" else None
	elif isinstance(dtype, list):
		dtype = None if result.dtype in dtype else dtype[0]

	if dtype is not None:
		result = result.astype(dtype, copy=False)

	min_ndim = 2 if ensure_2d else 1
	if not min_ndim <= result.ndim <= 2:
		raise ValueError(f"Expected {min_ndim}D array, got {result.ndim}D array")
	if result.size == 0:
		raise ValueError(f"Found empty array with shape {result.shape}")

	if result.dtype.kind == "f" and ensure_all_finite is not False:
		allow_nan = ensure_all_finite == "allow-nan"
		invalid = np.isinf(result) if allow_nan else ~np.isfinite(result)
		if invalid.any():
			raise ValueError(f"Input contains {'infinity' if allow_nan else 'NaN or infinity'}")

	if copy and np.may_share_memory(result, array):
		result = result.copy()

	return result


def check_consistent_length(*arrays: Sized | None) -> None:
	"""Check that all arrays other than None have the same number of samples."""
	lengths = [len(array) for array in arrays if array is not None]
	if len(set(lengths)) > 1:
		raise ValueError(f"Found inconsistent numbers of samples: {lengths}")


def check_is_fitted(estimator: object) -> None:
	"""Check that the estimator has at least one attribute set by fitting."""
	if not any(name.endswith("_") and not name.startswith("__") for name in vars(estimator)):
		raise NotFittedError(f"{type(estimator).__name__} is not fitted yet, call fit first")


def check_random_state(seed: int | np.random.RandomState | None) -> np.random.RandomState:
	"""Turn a seed into a RandomState, returning an existing RandomState unchanged."""
	if seed is None:
		# The global instance is the one controlled by np.random.seed
		return np.random.mtrand._rand

	if isinstance(seed, np.random.RandomState):
		return seed
	if isinstance(seed, numbers.Integral):
		return np.random.RandomState(seed)

	raise ValueError(f"{seed!r} cannot be used to seed a RandomState")
