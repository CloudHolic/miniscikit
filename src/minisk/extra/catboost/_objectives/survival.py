"""Accelerated failure time model of times known exactly or within an interval."""

import math
from typing import Protocol

import numpy as np

from minisk._core.numeric import sigmoid

VANISHING = 1e-100
STEEPEST = 15.0
FLATTEST = 1e-16


class ErrorDistribution(Protocol):
	"""Distribution of the standardized logarithm of a time."""

	def density(self, z: np.ndarray) -> np.ndarray:
		"""Density at ``z``."""
		...

	def slope(self, z: np.ndarray) -> np.ndarray:
		"""Derivative of the logarithm of the density at ``z``, with its sign changed."""
		...

	def bend(self, z: np.ndarray) -> np.ndarray:
		"""Second derivative of the logarithm of the density at ``z``, with its sign changed."""
		...

	def below(self, z: np.ndarray) -> np.ndarray:
		"""Probability below ``z``."""
		...

	def above(self, z: np.ndarray) -> np.ndarray:
		"""Probability above ``z``."""
		...


class _Normal:
	def density(self, z: np.ndarray) -> np.ndarray:
		return np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi)

	def slope(self, z: np.ndarray) -> np.ndarray:
		return z

	def bend(self, z: np.ndarray) -> np.ndarray:
		return np.ones(len(z))

	def below(self, z: np.ndarray) -> np.ndarray:
		return self.above(-z)

	def above(self, z: np.ndarray) -> np.ndarray:
		return np.array([math.erfc(value / math.sqrt(2)) / 2 for value in z.tolist()])


class _Logistic:
	def density(self, z: np.ndarray) -> np.ndarray:
		return sigmoid(z) * sigmoid(-z)

	def slope(self, z: np.ndarray) -> np.ndarray:
		return np.tanh(z / 2)

	def bend(self, z: np.ndarray) -> np.ndarray:
		return 2 * self.density(z)

	def below(self, z: np.ndarray) -> np.ndarray:
		return sigmoid(z)

	def above(self, z: np.ndarray) -> np.ndarray:
		return sigmoid(-z)


class _Extreme:
	def density(self, z: np.ndarray) -> np.ndarray:
		return np.exp(z - np.exp(z))

	def slope(self, z: np.ndarray) -> np.ndarray:
		return np.expm1(z)

	def bend(self, z: np.ndarray) -> np.ndarray:
		return np.exp(z)

	def below(self, z: np.ndarray) -> np.ndarray:
		return -np.expm1(-np.exp(z))

	def above(self, z: np.ndarray) -> np.ndarray:
		return np.exp(-np.exp(z))


DISTRIBUTIONS: dict[str, ErrorDistribution] = {
	"Normal": _Normal(),
	"Logistic": _Logistic(),
	"Extreme": _Extreme(),
}


class AcceleratedFailureTime:
	"""Negative log-likelihood of times between a lower and an upper column of the targets."""

	def __init__(self, distribution: str, scale: float) -> None:
		self.distribution = DISTRIBUTIONS[distribution]
		self.scale = scale

	def loss(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, up to a constant."""
		low, high, exact = self._ends(y, raw)
		chances = np.where(exact, self.distribution.density(low), self._chances(low, high))

		return -np.log(np.maximum(chances, np.finfo(np.float64).tiny))

	def gradient(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw score, limited in size."""
		slopes = -self._derivatives(y, raw)[0] / self.scale

		return np.clip(slopes, -STEEPEST, STEEPEST)[:, np.newaxis]

	def hessian(self, y: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw score, limited in size."""
		bends = self._derivatives(y, raw)[1] / self.scale**2

		return np.clip(bends, FLATTEST, STEEPEST)[:, np.newaxis]

	def _derivatives(self, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""First and second derivatives by the standardized logarithms of the times."""
		low, high, exact = self._ends(y, raw)
		distribution = self.distribution

		# Next to nothing lies in an interval far away, where only its nearer end matters.
		chances = self._chances(low, high)
		vanishing = exact | (chances < VANISHING)
		nearer = np.where(low > 0, low, high)
		slopes, bends = distribution.slope(nearer), distribution.bend(nearer)

		inside = ~vanishing
		low, high, chances = low[inside], high[inside], chances[inside]
		at_low, slope_low = self._edge(low)
		at_high, slope_high = self._edge(high)
		slopes[inside] = (at_low - at_high) / chances
		bends[inside] = slopes[inside] ** 2 - (slope_low - slope_high) / chances

		return slopes, bends

	def _ends(self, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Standardized ends of each interval, and whether they are the same time."""
		known = y > 0
		logs = np.log(np.where(known, y, 1.0))
		ends = np.where(known, (logs - raw) / self.scale, [-np.inf, np.inf])

		return ends[:, 0], ends[:, 1], y[:, 0] == y[:, 1]

	def _chances(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
		"""Probability of each interval, from the tail that it is in to keep it exact."""
		distribution = self.distribution

		return np.where(
			low > 0,
			distribution.above(low) - distribution.above(high),
			distribution.below(high) - distribution.below(low),
		)

	def _edge(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		"""Density and its product with the slope at an end, which are 0 if it is unbounded."""
		finite = np.isfinite(z)
		density, product = np.zeros(len(z)), np.zeros(len(z))
		density[finite] = self.distribution.density(z[finite])
		product[finite] = density[finite] * self.distribution.slope(z[finite])

		return density, product
