"""Problem that the linear support vector machines solve."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IntervalProblem:
	"""Samples whose raw values are penalized by how far they are outside an interval."""

	rows: np.ndarray
	low: np.ndarray
	high: np.ndarray
	penalties: np.ndarray

	def excess(self, raw: np.ndarray) -> np.ndarray:
		"""Signed distance of each raw value from its interval."""
		return raw - np.clip(raw, self.low, self.high)
