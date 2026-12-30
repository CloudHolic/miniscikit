"""Squared distances between points of the embedding, and which way they grow."""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import numpy as np

from minisk._core.numeric import softmax
from minisk._core.parameters import check_choice
from minisk._distances.choice import MetricName
from minisk._distances.metric import Metric
from minisk._distances.minkowski import Euclidean
from minisk.extra.umap._distances import ALIASES, DEFAULT_SHIFT, as_named_metric

# Squared distances along the last axis of arrays that broadcast, and half their gradients
# with respect to the first points.
type Separation = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

# Smallest number to divide by, for points at the same or at opposite places.
TINY = 1e-12
# Width added to the Gaussians, which would have no density without any.
MIN_WIDTH = 1e-6


class Separated(Metric):
	"""Distance between points of the embedding by their separation."""

	obeys_triangle = False

	def __init__(self, separation: Separation) -> None:
		self.separation = separation

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Distances along the last axis of arrays that broadcast."""
		return np.sqrt(self.separation(a, b)[0])


def as_distance(separation: Separation) -> Metric:
	"""Distance between points of the embedding, by the fastest way to compare them."""
	return Euclidean() if separation is euclidean else Separated(separation)


def euclidean(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation along the straight line between the points."""
	differences = a - b

	return np.vecdot(differences, differences), differences


def as_separation(metric: MetricName, keywords: Mapping[str, Any], n_components: int) -> Separation:
	"""Separation by the output metric with this name or function, and its own arguments."""
	if not isinstance(metric, str):
		if not callable(metric):
			raise ValueError(f"output_metric must be a name or a function, got {metric!r}")

		return partial(_custom, function=metric, keywords=keywords)

	check_choice("output_metric", metric, (*FORMULAS, *GAUSSIANS, *LENGTHS, *OTHERS, *ALIASES))
	name = ALIASES.get(metric, metric)
	needed = 2 if name == "haversine" else GAUSSIANS.get(name, n_components)
	if n_components != needed:
		raise ValueError(f"output_metric={metric!r} needs n_components={needed}")
	if name in FORMULAS or name in GAUSSIANS:
		if keywords:
			raise ValueError(f"output_metric={metric!r} needs no output_metric_kwds")

		return FORMULAS.get(name, _gaussians)

	measure = as_named_metric("output_metric", name, keywords, n_components)
	if name == "euclidean":
		return euclidean
	if name == "symmetric_kl":
		return partial(_symmetric_kl, shift=keywords.get("z", DEFAULT_SHIFT))

	return partial(
		_length,
		power=LENGTHS.get(name, keywords.get("p", 2.0)),
		factor=measure.prepare(np.eye(n_components)),
	)


def _custom(
	a: np.ndarray, b: np.ndarray, *, function: Callable[..., Any], keywords: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
	"""Separation by a function of 2 points that gives their distance and its gradient."""
	a, b = np.broadcast_arrays(a.astype(np.float64), b.astype(np.float64))
	distances, slopes = np.empty(a.shape[:-1]), np.empty(a.shape)

	for place in np.ndindex(distances.shape):
		found = function(a[place], b[place], **keywords)
		if not isinstance(found, tuple) or len(found) != 2 or np.shape(found[1]) != a.shape[-1:]:
			raise ValueError("output_metric must return a tuple of a distance and its gradient")
		distances[place], slopes[place] = found

	return _squared(distances, slopes)


def _squared(distances: np.ndarray, slopes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation from distances and their gradients, 0 if a distance is negative."""
	distances = np.maximum(distances, 0)

	return distances**2, distances[..., np.newaxis] * slopes


def _length(
	a: np.ndarray, b: np.ndarray, *, power: float, factor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
	"""Separation by the root of the sum of powers, after a product with ``factor``."""
	differences = (a.astype(np.float64) - b) @ factor
	sizes = np.abs(differences)
	largest = sizes.max(axis=-1, keepdims=True)

	if power == np.inf:
		first = sizes.argmax(axis=-1, keepdims=True)
		slopes = np.zeros_like(differences)
		np.put_along_axis(slopes, first, 1, axis=-1)
		lengths = largest
	else:
		ratios = sizes / np.where(largest > 0, largest, 1)
		totals = (ratios**power).sum(axis=-1, keepdims=True)
		roots = np.where(largest > 0, totals, 1) ** (1 / power)
		slopes = np.where(ratios > 0, ratios, 1) ** (power - 1) * roots ** (1 - power)
		lengths = largest * roots

	return lengths[..., 0] ** 2, lengths * (np.sign(differences) * slopes) @ factor.T


def _canberra(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	a, b = a.astype(np.float64), b.astype(np.float64)
	sums = np.abs(a) + np.abs(b)
	sums = np.where(sums > 0, sums, 1)
	ratios = np.abs(a - b) / sums

	return _squared(ratios.sum(axis=-1), (np.sign(a - b) - ratios * np.sign(a)) / sums)


def _braycurtis(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	a, b = a.astype(np.float64), b.astype(np.float64)
	sums = np.abs(a + b).sum(axis=-1, keepdims=True)
	sums = np.where(sums > 0, sums, 1)
	ratios = np.abs(a - b).sum(axis=-1, keepdims=True) / sums

	return _squared(ratios[..., 0], (np.sign(a - b) - ratios * np.sign(a + b)) / sums)


def _cosine(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	a, b = np.broadcast_arrays(a.astype(np.float64), b.astype(np.float64))
	first, second = (np.linalg.norm(points, axis=-1, keepdims=True) for points in (a, b))
	a, b = a / np.where(first > 0, first, 1), b / np.where(second > 0, second, 1)
	cosines = np.where((first == 0) & (second == 0), 1, np.vecdot(a, b)[..., np.newaxis])

	return _squared(1 - cosines[..., 0], (cosines * a - b) / np.where(first > 0, first, np.inf))


def _correlation(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	return _cosine(a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True))


def _hellinger(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation of the distributions proportional to the sizes of the coordinates."""
	first, a_sums = _shares(a, 0)
	second, b_sums = _shares(b, 0)
	shared = np.sqrt(first * second).sum(axis=-1, keepdims=True)
	shared = np.where((a_sums == 0) & (b_sums == 0), 1, shared)
	ratios = np.sqrt(second / np.where(first > 0, first, 1))
	slopes = (shared - ratios) / np.where(a_sums > 0, a_sums, np.inf) / 4

	return np.maximum(1 - shared[..., 0], 0), np.sign(a) * slopes


def _softmax_hellinger(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	first = softmax(a.astype(np.float64), axis=-1)
	roots = np.sqrt(first * softmax(b.astype(np.float64), axis=-1))
	shared = roots.sum(axis=-1, keepdims=True)

	return np.maximum(1 - shared[..., 0], 0), (first * shared - roots) / 4


def _symmetric_kl(a: np.ndarray, b: np.ndarray, *, shift: float) -> tuple[np.ndarray, np.ndarray]:
	"""Separation of the distributions proportional to the sizes of the coordinates."""
	first, sums = _shares(a, shift)
	second = _shares(b, shift)[0]
	logs = np.log(first) - np.log(second)
	slopes = (logs + (first - second) / first) / 2
	slopes = (slopes - np.vecdot(first, slopes)[..., np.newaxis]) / sums

	return _squared(np.vecdot(first - second, logs) / 2, np.sign(a) * slopes)


def _shares(points: np.ndarray, shift: float) -> tuple[np.ndarray, np.ndarray]:
	sizes = np.abs(points.astype(np.float64)) + shift
	sums = sizes.sum(axis=-1, keepdims=True)

	return sizes / np.where(sums > 0, sums, 1), sums


def _haversine(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation on a sphere by the angles from a pole and around it."""
	a, b = np.broadcast_arrays(a.astype(np.float64), b.astype(np.float64))
	halves = np.sin((a - b) / 2)
	sines = np.sin(a[..., 0]) * np.sin(b[..., 0])
	chords = np.clip(halves[..., 0] ** 2 + sines * halves[..., 1] ** 2, 0, 1)
	angles = 2 * np.arcsin(np.sqrt(chords))

	along = np.sin(a[..., 0] - b[..., 0]) / 2
	along += np.cos(a[..., 0]) * np.sin(b[..., 0]) * halves[..., 1] ** 2
	around = sines * np.sin(a[..., 1] - b[..., 1]) / 2
	ratios = np.where(chords < TINY, 2, angles / np.sqrt(np.maximum(chords * (1 - chords), TINY)))

	return angles**2, ratios[..., np.newaxis] * np.stack([along, around], axis=-1)


def _hyperboloid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation on the upper sheet of a hyperboloid above the points."""
	a, b = np.broadcast_arrays(a.astype(np.float64), b.astype(np.float64))
	first, second = (np.sqrt(1 + np.vecdot(points, points))[..., np.newaxis] for points in (a, b))
	differences = a - b
	heights = np.vecdot(differences, a + b) / (first + second)[..., 0]
	# The cosh of the distance less 1, without the loss of small distances.
	excess = np.maximum(np.vecdot(differences, differences) - heights**2, 0) / 2
	distances = 2 * np.arcsinh(np.sqrt(excess / 2))
	sinhs = np.sqrt(excess * (excess + 2))
	ratios = np.where(sinhs > TINY, distances / np.maximum(sinhs, TINY), 1)

	return distances**2, ratios[..., np.newaxis] * (second / first * a - b)


def _gaussians(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Separation by -log of the inner product of Gaussians given by means, widths and angle."""
	a, b = np.broadcast_arrays(a.astype(np.float64), b.astype(np.float64))
	first, (cosines, sines) = _covariances(a)
	xx, xy, yy = first + _covariances(b)[0]
	determinants = np.maximum(xx * yy - xy**2, MIN_WIDTH**2)
	across, up = a[..., 0] - b[..., 0], a[..., 1] - b[..., 1]
	x_slopes = (yy * across - xy * up) / determinants
	y_slopes = (xx * up - xy * across) / determinants
	energies = (across * x_slopes + up * y_slopes + np.log(determinants)) / 2 + np.log(2 * np.pi)

	# How the energy grows with the covariance, and with it along the axes of the first ones.
	xx, xy, yy = yy / determinants, -xy / determinants, xx / determinants
	xx, xy, yy = (xx - x_slopes**2) / 2, (xy - x_slopes * y_slopes) / 2, (yy - y_slopes**2) / 2
	mixed = 2 * cosines * sines * xy
	widths = [
		cosines**2 * xx + mixed + sines**2 * yy,
		sines**2 * xx - mixed + cosines**2 * yy,
	]
	if a.shape[-1] == 3:
		widths = [widths[0] + widths[1]]
	slopes = [x_slopes, y_slopes, *(np.sign(a[..., 2 + i]) * w for i, w in enumerate(widths))]
	if a.shape[-1] == 5:
		skew = cosines * sines * (xx - yy) + (sines**2 - cosines**2) * xy
		slopes.append(2 * (np.abs(a[..., 3]) - np.abs(a[..., 2])) * skew)

	return _squared(energies, np.stack(slopes, axis=-1))


def _covariances(points: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
	"""Entries xx, xy and yy of the covariances, and the cosines and sines of the angles."""
	angles = points[..., 4] if points.shape[-1] == 5 else np.zeros(points.shape[:-1])
	cosines, sines = np.cos(angles), np.sin(angles)
	widths = np.abs(points[..., 2:4]) + MIN_WIDTH
	first, second = widths[..., 0], widths[..., -1]
	entries = [
		first * cosines**2 + second * sines**2,
		(first - second) * cosines * sines,
		first * sines**2 + second * cosines**2,
	]

	return np.stack(entries), (cosines, sines)


FORMULAS: dict[str, Separation] = {
	"braycurtis": _braycurtis,
	"canberra": _canberra,
	"correlation": _correlation,
	"cosine": _cosine,
	"haversine": _haversine,
	"hellinger": _hellinger,
	"hyperboloid": _hyperboloid,
	"softmax_hellinger": _softmax_hellinger,
}
# Numbers of coordinates that describe a Gaussian in the plane.
GAUSSIANS = {"diagonal_gaussian_energy": 4, "gaussian_energy": 5, "spherical_gaussian_energy": 3}
# Powers of the coordinates in the distances that are lengths of the difference.
LENGTHS = {
	"chebyshev": np.inf,
	"euclidean": 2.0,
	"mahalanobis": 2.0,
	"manhattan": 1.0,
	"seuclidean": 2.0,
}
OTHERS = "minkowski", "symmetric_kl", "wminkowski"
