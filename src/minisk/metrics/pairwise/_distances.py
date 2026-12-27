"""Distances between every pair of samples."""

from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flag, as_matrix, as_vector
from minisk._core.parameters import check_choice
from minisk._distances.angles import Cosine, Haversine
from minisk._distances.choice import MetricName, as_metric
from minisk._distances.metric import CustomMetric, Metric
from minisk._distances.minkowski import Manhattan
from minisk._distances.missing import NanEuclidean
from minisk.metrics.pairwise._inputs import as_pair


def pairwise_distances(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	metric: MetricName = "euclidean",
	*,
	ensure_all_finite: bool | Literal["allow-nan"] = True,
	**kwds: Any,
) -> np.ndarray:
	"""Distances by a metric given by name or as a function, or ``X`` if it holds them."""
	if isinstance(ensure_all_finite, str):
		check_choice("ensure_all_finite", ensure_all_finite, ("allow-nan",))
		allow_nan, allow_infinity = True, False
	else:
		allow_nan = allow_infinity = not as_flag("ensure_all_finite", ensure_all_finite)

	if callable(metric) and np.asarray(X).dtype.kind not in "iuf":
		return _custom_distances(X, Y, metric, kwds)
	if isinstance(metric, str) and metric in NAMED:
		return NAMED[metric](X, Y, **kwds)
	if metric == "precomputed":
		return _given_distances(X, Y, kwds, allow_nan=allow_nan, allow_infinity=allow_infinity)

	X, Y = as_pair(X, Y, allow_nan=allow_nan, allow_infinity=allow_infinity)
	data = X.astype(np.float64, copy=False) if Y is X else None

	return _table(as_metric(metric, kwds, X.shape[1], data), X, Y)


def euclidean_distances(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	*,
	Y_norm_squared: ArrayLike | None = None,
	squared: bool = False,
	X_norm_squared: ArrayLike | None = None,
) -> np.ndarray:
	"""The Euclidean distances ``||x||^2 - 2 * x @ y + ||y||^2``."""
	X, Y = as_pair(X, Y)
	same = Y is X
	dtype = X.dtype

	# The subtraction cancels most digits of close points, which float32 cannot afford.
	X = X.astype(np.float64, copy=False)
	Y = Y.astype(np.float64, copy=False)

	x_norms = _squared_norms(X, X_norm_squared)
	y_norms = x_norms if same else _squared_norms(Y, Y_norm_squared)

	distances = x_norms[:, np.newaxis] - 2 * (X @ Y.T) + y_norms
	np.maximum(distances, 0, out=distances)

	if same:
		np.fill_diagonal(distances, 0)
	if not squared:
		np.sqrt(distances, out=distances)

	return distances.astype(dtype, copy=False)


def manhattan_distances(X: ArrayLike, Y: ArrayLike | None = None) -> np.ndarray:
	"""Sums of the absolute differences."""
	return _table(Manhattan(), *as_pair(X, Y))


def cosine_distances(X: ArrayLike, Y: ArrayLike | None = None) -> np.ndarray:
	"""1 minus the cosines of the angles between samples."""
	X, Y = as_pair(X, Y)

	return _table(Cosine(), X, Y).astype(X.dtype, copy=False)


def haversine_distances(X: ArrayLike, Y: ArrayLike | None = None) -> np.ndarray:
	"""Angles between points on a sphere, given as latitude and longitude in radians."""
	return _table(Haversine(), *as_pair(X, Y))


def nan_euclidean_distances(
	X: ArrayLike,
	Y: ArrayLike | None = None,
	*,
	squared: bool = False,
	missing_values: float = np.nan,
	copy: bool = True,
) -> np.ndarray:
	"""Euclidean distances on the features present in both samples, scaled up to all of them."""
	if not isinstance(missing_values, int | float | np.integer | np.floating):
		raise ValueError(f"missing_values must be a number, got {missing_values!r}")

	X, Y = as_pair(X, Y, allow_nan=bool(np.isnan(missing_values)), copy=copy)
	if not np.isnan(missing_values):
		for samples in (X, Y):
			samples[samples == missing_values] = np.nan

	metric = NanEuclidean()
	distances = metric.table(X.astype(np.float64, copy=False), Y.astype(np.float64, copy=False))
	if Y is X:
		present = ~np.isnan(X).all(axis=1)
		distances[present, present] = 0
	if squared:
		distances **= 2

	return distances.astype(X.dtype, copy=False)


NAMED = {
	"cityblock": manhattan_distances,
	"cosine": cosine_distances,
	"euclidean": euclidean_distances,
	"haversine": haversine_distances,
	"l1": manhattan_distances,
	"l2": euclidean_distances,
	"manhattan": manhattan_distances,
	"nan_euclidean": nan_euclidean_distances,
}


def _table(metric: Metric, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
	# Infinite values, if allowed, have no difference from each other.
	with np.errstate(invalid="ignore"):
		a = metric.prepare(X.astype(np.float64, copy=False))
		b = a if Y is X else metric.prepare(Y.astype(np.float64, copy=False))
		distances = metric.table(a, b)
	if Y is X and not isinstance(metric, CustomMetric):
		np.fill_diagonal(distances, 0)

	return distances


def _custom_distances(
	X: ArrayLike,
	Y: ArrayLike | None,
	metric: Callable[..., Any],
	arguments: Mapping[str, Any],
) -> np.ndarray:
	"""Distances by a function that takes samples which are not numbers."""
	a = np.asarray(X)
	b = a if Y is None else np.asarray(Y)
	if a.ndim != 2 or b.ndim != 2 or a.size == 0 or b.size == 0:
		raise ValueError(f"Expected non-empty 2D arrays, got shapes {a.shape} and {b.shape}")

	return CustomMetric(metric, arguments).table(a, b)


def _given_distances(
	X: ArrayLike,
	Y: ArrayLike | None,
	parameters: Mapping[str, Any],
	*,
	allow_nan: bool,
	allow_infinity: bool,
) -> np.ndarray:
	if parameters:
		raise ValueError(f'metric="precomputed" has no parameters, got {", ".join(parameters)}')

	distances = as_matrix(X, allow_nan=allow_nan, allow_infinity=allow_infinity)
	n_columns = len(distances) if Y is None else len(np.asarray(Y))
	if distances.shape[1] != n_columns:
		raise ValueError(f"X must hold distances to {n_columns} samples, got {distances.shape[1]}")
	if (distances < 0).any():
		raise ValueError("Distances must be non-negative")

	return distances


def _squared_norms(points: np.ndarray, precomputed: ArrayLike | None) -> np.ndarray:
	if precomputed is not None:
		given = np.asarray(precomputed)
		n_points = len(points)

		if given.shape not in {(n_points,), (n_points, 1), (1, n_points)}:
			raise ValueError(f"Expected {n_points} squared norms, got {given.shape}")

		norms = as_vector(given.ravel(), n_points)
		if given.dtype != np.float32:
			return norms

	return np.einsum("ij,ij->i", points, points)
