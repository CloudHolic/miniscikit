"""Tweedie deviance."""

import numpy as np

from minisk._losses.links import LogLink
from minisk._losses.loss import sample_sums


class Tweedie(LogLink):
	"""Negative log-likelihood of a Tweedie distribution whose variance grows as ``mean**power``."""

	def __init__(self, power: float = 1.5) -> None:
		if not 1 <= power < 2:
			raise ValueError(f"power must be in [1, 2), got {power}")

		self.power = float(power)

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, summed over its outputs."""
		power = self.power
		growth = np.exp((2 - power) * raw) / (2 - power)

		# At power 1 the first term tends to the Poisson one, up to a constant.
		if power == 1:
			return sample_sums(growth - y_true * raw)

		return sample_sums(growth - y_true * np.exp((1 - power) * raw) / (1 - power))

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		power = self.power

		return np.exp((2 - power) * raw) - y_true * np.exp((1 - power) * raw)

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		power = self.power

		return (2 - power) * np.exp((2 - power) * raw) - y_true * (1 - power) * np.exp(
			(1 - power) * raw
		)
