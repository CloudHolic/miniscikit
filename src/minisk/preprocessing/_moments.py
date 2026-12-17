"""Mean and variance that can be merged across batches."""

from dataclasses import dataclass
from typing import Self

import numpy as np


@dataclass(frozen=True)
class Moments:
	"""Total weight, mean and variance of each feature, ignoring NaNs.

	The mean and variance of a feature without any weight are 0.
	"""

	weight: np.ndarray
	mean: np.ndarray
	var: np.ndarray

	@classmethod
	def of(cls, samples: np.ndarray, sample_weight: np.ndarray) -> Self:
		"""Compute the moments of one batch."""
		valid = ~np.isnan(samples)
		values = np.where(valid, samples, 0).astype(np.float64)
		weight = sample_weight @ valid
		mean = _divide(sample_weight @ values, weight)
		squared_deviations = np.where(valid, values - mean, 0) ** 2

		return cls(weight, mean, _divide(sample_weight @ squared_deviations, weight))

	def merge(self, other: Self) -> Self:
		"""Return the moments of both batches together."""
		weight = self.weight + other.weight
		share = _divide(other.weight, weight)
		shift = other.mean - self.mean
		mean = self.mean + share * shift
		var = (1 - share) * self.var + share * other.var + share * (1 - share) * shift**2

		return type(self)(weight, mean, var)


def _divide(numerator: np.ndarray, weight: np.ndarray) -> np.ndarray:
	return np.divide(numerator, weight, out=np.zeros_like(weight), where=weight > 0)
