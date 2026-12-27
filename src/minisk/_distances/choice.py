"""Choice of the distance by its name and parameters."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_real, as_shaped
from minisk._core.parameters import check_choice
from minisk._distances.angles import Correlation, Cosine, Haversine
from minisk._distances.boolean import (
	Dice,
	Jaccard,
	RogersTanimoto,
	RussellRao,
	SokalSneath,
	Yule,
)
from minisk._distances.metric import CustomMetric, Metric
from minisk._distances.minkowski import (
	Chebyshev,
	Euclidean,
	Mahalanobis,
	Manhattan,
	Minkowski,
	SquaredEuclidean,
)
from minisk._distances.missing import NanEuclidean
from minisk._distances.ratios import BrayCurtis, Canberra, Hamming

type MetricName = str | Callable[..., Any]

PLAIN = {
	"cityblock": Manhattan,
	"cosine": Cosine,
	"euclidean": Euclidean,
	"haversine": Haversine,
	"l1": Manhattan,
	"l2": Euclidean,
	"manhattan": Manhattan,
	"nan_euclidean": NanEuclidean,
}
WEIGHTED = {
	"braycurtis": BrayCurtis,
	"canberra": Canberra,
	"correlation": Correlation,
	"dice": Dice,
	"hamming": Hamming,
	"jaccard": Jaccard,
	"rogerstanimoto": RogersTanimoto,
	"russellrao": RussellRao,
	"sokalsneath": SokalSneath,
	"yule": Yule,
}
PARAMETERS = {
	**dict.fromkeys(PLAIN, ()),
	**dict.fromkeys((*WEIGHTED, "chebyshev", "sqeuclidean"), ("w",)),
	"mahalanobis": ("V", "VI"),
	"minkowski": ("p", "w"),
	"seuclidean": ("V",),
}


def as_metric(
	metric: MetricName, parameters: Mapping[str, Any], n_features: int, data: np.ndarray | None
) -> Metric:
	"""Distance with this name or function, which may estimate parameters from the ``data``."""
	if callable(metric):
		return CustomMetric(metric, parameters)

	check_choice("metric", metric, PARAMETERS)
	for name in parameters:
		if name not in PARAMETERS[metric]:
			raise ValueError(f"metric={metric!r} has no parameter {name!r}")

	if metric in PLAIN:
		return PLAIN[metric]()
	if metric == "seuclidean":
		return Euclidean(1 / np.sqrt(_variances(parameters.get("V"), n_features, data)))
	if metric == "mahalanobis":
		return Mahalanobis(_whitening(parameters, n_features, data))

	given = parameters.get("w")
	weights = None if given is None else _as_feature_weights(given, n_features)
	if metric in WEIGHTED:
		return WEIGHTED[metric](np.ones(n_features) if weights is None else weights)

	power = {"chebyshev": np.inf, "sqeuclidean": 2.0}.get(metric, parameters.get("p", 2.0))
	if power != np.inf:
		power = as_real("p", power, low=0, open_low=True)
	if weights is not None:
		weights = (weights > 0).astype(np.float64) if power == np.inf else weights ** (1 / power)

	if metric == "sqeuclidean":
		return SquaredEuclidean(weights)
	named = {1.0: Manhattan, 2.0: Euclidean, np.inf: Chebyshev}

	return named[power](weights) if power in named else Minkowski(power, weights)


def _as_feature_weights(values: ArrayLike, n_features: int) -> np.ndarray:
	weights = as_shaped("w", values, (n_features,), np.dtype(np.float64))
	if (weights < 0).any() or not weights.any():
		raise ValueError(f"w must hold non-negative weights that are not all 0, got {weights}")

	return weights


def _variances(given: ArrayLike | None, n_features: int, data: np.ndarray | None) -> np.ndarray:
	if given is not None:
		variances = as_shaped("V", given, (n_features,), np.dtype(np.float64))
		if (variances <= 0).any():
			raise ValueError(f"V must hold positive variances, got {variances}")

		return variances
	if data is None:
		raise ValueError('metric="seuclidean" needs V if Y is given')

	# A constant feature adds nothing to a distance, whatever it is divided by.
	constant = np.ptp(data, axis=0) == 0
	variances = np.ones(n_features)
	variances[~constant] = data[:, ~constant].var(axis=0, ddof=1)

	return variances


def _whitening(
	parameters: Mapping[str, Any], n_features: int, data: np.ndarray | None
) -> np.ndarray:
	"""Matrix whose product with its transpose is the inverse of the covariance."""
	shape = n_features, n_features
	if "V" in parameters and "VI" in parameters:
		raise ValueError('metric="mahalanobis" takes either V or its inverse VI, not both')
	if "VI" in parameters:
		return _root("VI", as_shaped("VI", parameters["VI"], shape, np.dtype(np.float64)), 0.5)
	if "V" in parameters:
		return _root("V", as_shaped("V", parameters["V"], shape, np.dtype(np.float64)), -0.5)
	if data is None:
		raise ValueError('metric="mahalanobis" needs V or VI if Y is given')
	if len(data) < 2:
		raise ValueError('metric="mahalanobis" needs V or VI if there is only 1 sample')

	return _root("The covariance of X", np.cov(data.T).reshape(shape), -0.5)


def _root(name: str, matrix: np.ndarray, power: float) -> np.ndarray:
	"""Matrix whose product with its transpose is ``matrix`` to twice the ``power``."""
	if not np.allclose(matrix, matrix.T):
		raise ValueError(f"{name} must be symmetric")

	values, vectors = np.linalg.eigh(matrix)
	noise = len(matrix) * np.finfo(np.float64).eps * np.abs(values).max()
	if values[0] < -noise:
		raise ValueError(f"{name} must be positive semidefinite")
	if power < 0 and values[0] <= noise:
		raise ValueError(f"{name} has no inverse")

	return vectors * np.maximum(values, 0) ** power
