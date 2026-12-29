"""Kernels between every pair of samples."""

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_flag, as_pair, as_real
from minisk._core.parameters import check_choice
from minisk._distances.angles import Cosine
from minisk._distances.metric import CustomMetric
from minisk._distances.ratios import ChiSquared
from minisk._kernels.formulas import gaussian, polynomial, sigmoid
from minisk.metrics.pairwise._distances import euclidean_distances, manhattan_distances
from minisk.metrics.pairwise._inputs import as_precomputed, as_rows


def pairwise_kernels(
	x: ArrayLike,
	y: ArrayLike | None = None,
	metric: str | Callable[..., Any] = "linear",
	*,
	filter_params: bool = False,
	**kwds: Any,
) -> np.ndarray:
	"""Kernels given by name or as a function of two samples, or ``x`` if it holds them."""
	filtered = as_flag("filter_params", filter_params)

	if callable(metric):
		numeric = np.asarray(x).dtype.kind in "iuf"
		return CustomMetric(metric, kwds).table(*(as_pair(x, y) if numeric else as_rows(x, y)))
	if metric == "precomputed":
		return as_precomputed(x, y, {} if filtered else kwds)

	check_choice("metric", metric, [*NAMED, "precomputed"])
	kernel = NAMED[metric]
	if filtered:
		accepted = inspect.signature(kernel).parameters
		kwds = {name: value for name, value in kwds.items() if name in accepted}

	return kernel(x, y, **kwds)


def linear_kernel(
	x: ArrayLike, y: ArrayLike | None = None, dense_output: bool = True
) -> np.ndarray:
	"""The linear kernel ``x @ y``."""
	x, y = as_pair(x, y)
	return x @ y.T


def polynomial_kernel(
	x: ArrayLike,
	y: ArrayLike | None = None,
	degree: float = 3,
	gamma: float | None = None,
	coef0: float = 1,
) -> np.ndarray:
	"""The polynomial kernel ``(gamma * x @ y + coef0) ** degree``."""
	if degree < 1:
		raise ValueError(f"degree must be at least 1, got {degree}")

	x, y = as_pair(x, y)
	return polynomial(x @ y.T, gamma=_resolve_gamma(gamma, x.shape[1]), coef0=coef0, degree=degree)


def sigmoid_kernel(
	x: ArrayLike, y: ArrayLike | None = None, gamma: float | None = None, coef0: float = 1
) -> np.ndarray:
	"""The sigmoid kernel ``tanh(gamma * x @ y + coef0)``."""
	shift = as_real("coef0", coef0)

	x, y = as_pair(x, y)
	return sigmoid(x @ y.T, gamma=_resolve_gamma(gamma, x.shape[1]), coef0=shift)


def rbf_kernel(x: ArrayLike, y: ArrayLike | None = None, gamma: float | None = None) -> np.ndarray:
	"""The Gaussian kernel ``exp(-gamma * ||x - y||^2)``."""
	x, y = as_pair(x, y)
	return gaussian(
		euclidean_distances(x, y, squared=True), gamma=_resolve_gamma(gamma, x.shape[1])
	)


def laplacian_kernel(
	x: ArrayLike, y: ArrayLike | None = None, gamma: float | None = None
) -> np.ndarray:
	"""The Laplacian kernel ``exp(-gamma * ||x - y||_1)``."""
	x, y = as_pair(x, y)
	scale = _resolve_gamma(gamma, x.shape[1], allow_zero=False)

	return gaussian(manhattan_distances(x, y), gamma=scale)


def cosine_similarity(
	x: ArrayLike, y: ArrayLike | None = None, dense_output: bool = True
) -> np.ndarray:
	"""Cosines of the angles between samples, 0 for a sample of zeros."""
	x, y = as_pair(x, y)
	metric = Cosine()
	a = metric.prepare(x.astype(np.float64, copy=False))
	b = a if y is x else metric.prepare(y.astype(np.float64, copy=False))

	return (a @ b.T).astype(x.dtype, copy=False)


def additive_chi2_kernel(x: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
	"""The additive chi-squared kernel ``-sum((x - y)^2 / (x + y))``."""
	x, y = as_pair(x, y)
	if (x < 0).any() or (y < 0).any():
		raise ValueError("The chi-squared kernels need non-negative samples")

	distances = ChiSquared().table(
		x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
	)
	return -distances.astype(x.dtype, copy=False)


def chi2_kernel(x: ArrayLike, y: ArrayLike | None = None, gamma: float = 1.0) -> np.ndarray:
	"""The exponential chi-squared kernel ``exp(-gamma * sum((x - y)^2 / (x + y)))``."""
	scale = as_real("gamma", gamma, low=0, open_low=True)

	return gaussian(-additive_chi2_kernel(x, y), gamma=scale)


NAMED = {
	"additive_chi2": additive_chi2_kernel,
	"chi2": chi2_kernel,
	"cosine": cosine_similarity,
	"laplacian": laplacian_kernel,
	"linear": linear_kernel,
	"poly": polynomial_kernel,
	"polynomial": polynomial_kernel,
	"rbf": rbf_kernel,
	"sigmoid": sigmoid_kernel,
}


def _resolve_gamma(gamma: float | None, n_features: int, *, allow_zero: bool = True) -> float:
	if gamma is None:
		return 1 / n_features

	return as_real("gamma", gamma, low=0, open_low=not allow_zero)
