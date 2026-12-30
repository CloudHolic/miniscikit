"""Distances between samples by the names and arguments that UMAP gives them."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from minisk._core.inputs import as_real, as_shaped
from minisk._core.numeric import softmax
from minisk._core.parameters import check_choice
from minisk._distances.angles import Cosine
from minisk._distances.boolean import BooleanMetric
from minisk._distances.choice import MetricName, as_metric
from minisk._distances.metric import Metric
from minisk._distances.minkowski import Euclidean


class Direction(Metric):
	"""1 minus the cosine of the angle between the samples, 0 between two that are all 0."""

	obeys_triangle = False

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples divided by their norms, with one more feature that is 1 if they are all 0."""
		return np.column_stack([Cosine().prepare(x), ~x.any(axis=1)])

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		differences = a - b

		return np.vecdot(differences, differences) / 2

	def ranks(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
		"""Distances from a matrix product, and the most each may be off."""
		return 1 - a @ b.T, 4 * (a.shape[1] + 4) * float(np.finfo(np.float64).eps)


class CenteredDirection(Direction):
	"""1 minus the correlation of the samples, 0 between two that are constant."""

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples less their mean, divided by the norm of that."""
		constant = np.ptp(x, axis=1, keepdims=True) == 0

		return super().prepare(np.where(constant, 0, x - x.mean(axis=1, keepdims=True)))


class Hellinger(Direction):
	"""Hellinger distance between the distributions proportional to the samples."""

	obeys_triangle = True

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Square roots of the shares of each sample."""
		_check_non_negative("hellinger", x)

		return super().prepare(np.sqrt(x))

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return np.sqrt(super().between(a, b))


class SoftmaxHellinger(Hellinger):
	"""Hellinger distance between the softmax of the samples."""

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Square roots of the softmax of each sample."""
		return super().prepare(softmax(x, axis=1))


class SymmetricKullbackLeibler(Metric):
	"""Mean of the two KL divergences between the distributions proportional to the samples."""

	obeys_triangle = False

	def __init__(self, shift: float) -> None:
		self.shift = shift

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Shares of each sample after the shift, and their logarithms."""
		_check_non_negative("symmetric_kl", x)
		shares = x + self.shift
		shares = shares / shares.sum(axis=1, keepdims=True)

		return np.hstack([shares, np.log(shares)])

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		shares, logs = np.split(a - b, 2, axis=-1)

		return np.vecdot(shares, logs) / 2


class Poincare(Metric):
	"""Hyperbolic distance between points inside the unit ball."""

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples followed by how far their squared norms are below 1."""
		room = 1 - np.vecdot(x, x)
		if (room <= 0).any():
			raise ValueError('metric="poincare" needs samples of norm below 1')

		return np.column_stack([x, room])

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		differences = a[..., :-1] - b[..., :-1]
		ratios = np.vecdot(differences, differences) / (a[..., -1] * b[..., -1])

		# This is arccosh(1 + 2 * ratios) without the loss of small ratios.
		return 2 * np.arcsinh(np.sqrt(ratios))


class DirichletLikelihood(Metric):
	"""How unlikely the counts of each sample are given those of the other."""

	obeys_triangle = False

	def prepare(self, x: np.ndarray) -> np.ndarray:
		"""Samples followed by their sums and their likelihoods given themselves."""
		_check_non_negative("ll_dirichlet", x)
		totals = x.sum(axis=1)
		if (totals == 0).any():
			raise ValueError('metric="ll_dirichlet" needs a positive count in every sample')

		return np.column_stack([x, totals, _log_likelihood(x, x, totals, totals)])

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		first, second = a[..., -2], b[..., -2]
		joint = _log_likelihood(a[..., :-2], b[..., :-2], first, second)
		excess = (joint - a[..., -1]) / first + (joint - b[..., -1]) / second

		return np.sqrt(np.maximum(excess, 0))


class Matching(BooleanMetric):
	"""Share of the features that are true in only one of the samples."""

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return (first + second) / self.total


class Kulsinski(BooleanMetric):
	"""Kulsinski dissimilarity, 0 between equal samples."""

	obeys_triangle = False

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		differ = first + second

		return np.where(differ == 0, 0, (differ - both + self.total) / (differ + self.total))


class RussellRao(BooleanMetric):
	"""Russell-Rao dissimilarity, 0 between equal samples."""

	obeys_triangle = False

	def from_weights(self, both: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
		"""Distances from the weights true in both samples, only the first and only the second."""
		return np.where(first + second == 0, 0, (self.total - both) / self.total)


ALIASES = {
	"l1": "manhattan",
	"l2": "euclidean",
	"linf": "chebyshev",
	"linfinity": "chebyshev",
	"linfty": "chebyshev",
	"sokalmichener": "rogerstanimoto",
	"standardised_euclidean": "seuclidean",
	"taxicab": "manhattan",
	"weighted_minkowski": "wminkowski",
}
SHARED = (
	"braycurtis",
	"canberra",
	"chebyshev",
	"dice",
	"euclidean",
	"hamming",
	"haversine",
	"jaccard",
	"manhattan",
	"rogerstanimoto",
	"sokalsneath",
	"yule",
)
PLAIN: dict[str, Callable[[], Metric]] = {
	"correlation": CenteredDirection,
	"cosine": Direction,
	"hellinger": Hellinger,
	"ll_dirichlet": DirichletLikelihood,
	"poincare": Poincare,
	"softmax_hellinger": SoftmaxHellinger,
}
BOOLEAN: dict[str, Callable[[np.ndarray], Metric]] = {
	"kulsinski": Kulsinski,
	"matching": Matching,
	"russellrao": RussellRao,
}
KEYWORDS = {
	"mahalanobis": ("vinv",),
	"minkowski": ("p",),
	"seuclidean": ("sigma",),
	"symmetric_kl": ("z",),
	"wminkowski": ("w", "p"),
}
# Distances at which samples of these metrics have nothing in common.
# Added to the samples of ``symmetric_kl`` before they are divided by their sums.
DEFAULT_SHIFT = 1e-11
FARTHEST = {"correlation": 2.0, "cosine": 2.0, "dice": 1.0, "hellinger": 1.0, "jaccard": 1.0}


def as_named_metric(
	argument: str, metric: MetricName, keywords: Mapping[str, Any], n_features: int
) -> Metric:
	"""Distance given to the ``argument`` as a name or a function, and its own arguments."""
	if not isinstance(metric, str):
		if not callable(metric):
			raise ValueError(f"{argument} must be a name or a function, got {metric!r}")

		return as_metric(metric, keywords, n_features, None)

	check_choice(argument, metric, (*SHARED, *PLAIN, *BOOLEAN, *KEYWORDS, *ALIASES))
	name = ALIASES.get(metric, metric)
	for keyword in keywords:
		if keyword not in KEYWORDS.get(name, ()):
			raise ValueError(f"{argument}={metric!r} has no argument {keyword!r}")

	if name in PLAIN:
		return PLAIN[name]()
	if name in BOOLEAN:
		return BOOLEAN[name](np.ones(n_features))
	if name == "symmetric_kl":
		return SymmetricKullbackLeibler(
			as_real("z", keywords.get("z", DEFAULT_SHIFT), low=0, open_low=True)
		)
	if name == "seuclidean":
		sigma = keywords.get("sigma", np.ones(n_features))
		variances = as_shaped("sigma", sigma, (n_features,))
		if (variances <= 0).any():
			raise ValueError(f"sigma must hold positive variances, got {variances}")

		return Euclidean(1 / np.sqrt(variances))
	if name == "mahalanobis":
		return as_metric(name, {"VI": keywords.get("vinv", np.eye(n_features))}, n_features, None)

	return as_metric("minkowski" if name == "wminkowski" else name, keywords, n_features, None)


def farthest(metric: MetricName) -> float:
	"""Distance from which samples are not neighbors unless told otherwise."""
	return FARTHEST.get(metric, np.inf) if isinstance(metric, str) else np.inf


def _check_non_negative(name: str, x: np.ndarray) -> None:
	if (x < 0).any():
		raise ValueError(f"metric={name!r} needs samples without negative values")


def _log_likelihood(
	a: np.ndarray, b: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
	"""Logarithms of the beta functions of the counts, less that of their sums."""
	shared = (a > 0) & (b > 0)
	counts = _log_beta(np.where(shared, a, 1), np.where(shared, b, 1))

	return counts.sum(axis=-1) - _log_beta(first, second)


def _log_beta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	return _log_gamma(a) + _log_gamma(b) - _log_gamma(a + b)


def _log_gamma(values: np.ndarray) -> np.ndarray:
	"""Stirling's series after a shift to where it is accurate."""
	shifted = values + 8
	factors = np.ones_like(values)
	for i in range(8):
		factors = factors * ((values + i) / shifted)

	inverse = 1 / shifted**2
	series = (1 / 12 - inverse * (1 / 360 - inverse * (1 / 1260 - inverse / 1680))) / shifted
	stirling = (shifted - 0.5) * np.log(shifted) - shifted + 0.5 * np.log(2 * np.pi) + series

	return stirling - np.log(factors) - 8 * np.log(shifted)
