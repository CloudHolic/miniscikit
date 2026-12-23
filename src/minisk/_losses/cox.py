"""Partial likelihood of the Cox proportional hazards model."""

import numpy as np

from minisk._losses.links import LogLink


class Cox(LogLink):
	"""Negative partial log-likelihood of survival times, negative where the time is censored."""

	def loss(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Loss of each sample, which only the samples with an event have."""
		events, codes, (risks, _, _, shift) = self._risks(y_true, raw)

		return np.where(events, np.log(risks[codes]) + shift - raw, 0.0)

	def gradient(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Derivative of the loss by each raw prediction."""
		events, codes, (_, inverse, _, shift) = self._risks(y_true, raw)

		return np.exp(raw - shift) * inverse[codes] - events

	def hessian(self, y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
		"""Second derivative of the loss by each raw prediction."""
		_, codes, (_, inverse, squared, shift) = self._risks(y_true, raw)
		hazards = np.exp(raw - shift)

		return hazards * inverse[codes] - hazards**2 * squared[codes]

	def _risks(
		self, y_true: np.ndarray, raw: np.ndarray
	) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
		"""Events, the rank of each time, and per distinct time the risk set and its sums."""
		events = y_true > 0
		times, codes = np.unique(np.abs(y_true), return_inverse=True)
		shift = float(raw.max())

		# The risk set of a time holds every sample that lasts at least as long.
		hazards = np.bincount(codes, np.exp(raw - shift), minlength=len(times))
		risks = np.cumsum(hazards[::-1])[::-1]
		n_events = np.bincount(codes, events, minlength=len(times))
		inverse = np.cumsum(n_events / risks)
		squared = np.cumsum(n_events / risks**2)

		return events, codes, (risks, inverse, squared, shift)
