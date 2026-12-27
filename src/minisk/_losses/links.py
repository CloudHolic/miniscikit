"""Links shared by several losses."""

import numpy as np

from minisk._core.numeric import sigmoid


class IdentityLink:
	"""Link of losses that predict their raw predictions themselves."""

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return np.asarray(prediction, dtype=np.float64)

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return np.asarray(raw, dtype=np.float64)


class LogLink:
	"""Link of losses that predict the exponential of their raw predictions."""

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return np.log(prediction)

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return np.exp(raw)


class LogitLink:
	"""Link of losses that predict the sigmoid of their raw predictions."""

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return np.log(prediction) - np.log1p(-prediction)

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return sigmoid(raw)


class HalfLogitLink:
	"""Link of losses that predict the sigmoid of twice their raw predictions."""

	def link(self, prediction: np.ndarray) -> np.ndarray:
		"""Raw prediction that gives each prediction."""
		return (np.log(prediction) - np.log1p(-prediction)) / 2

	def inverse_link(self, raw: np.ndarray) -> np.ndarray:
		"""Prediction given by each raw prediction."""
		return sigmoid(2 * raw)
