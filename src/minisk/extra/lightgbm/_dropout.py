"""Rounds of trees dropped while the next round is fitted, and the weights after it."""

import numpy as np

from minisk.extra.lightgbm._parameters import LGBMParams


class Dropout:
	"""Rounds left out of a round's gradients, and the rescaling of the rounds after it."""

	def __init__(self, params: LGBMParams, rng: np.random.Generator) -> None:
		self.params = params
		self.rng = rng
		# LightGBM weighs the rounds for the drop against a running sum of their weights.
		self.total = 0.0

	def choose(self, weights: np.ndarray) -> np.ndarray:
		"""Rounds dropped this round, given the weights of the rounds so far."""
		params = self.params
		n_rounds = len(weights)
		if not n_rounds or self.rng.random() < params.skip_drop:
			return np.zeros(0, dtype=np.intp)

		if params.uniform_drop:
			rate = params.drop_rate
			if params.max_drop > 0:
				rate = min(rate, params.max_drop / n_rounds)
			chances = np.full(n_rounds, rate)
		else:
			chances = np.minimum(1.0, params.drop_rate * n_rounds * weights / self.total)

		dropped = np.flatnonzero(self.rng.random(n_rounds) < chances)
		# LightGBM stops drawing at max_drop rounds, so the earlier rounds come first.
		return dropped[: params.max_drop] if params.max_drop > 0 else dropped

	def rescale(self, weights: np.ndarray, dropped: np.ndarray) -> tuple[float, float]:
		"""Weight of the new round and the factor of the ``dropped`` rounds among ``weights``."""
		n_dropped = len(dropped)
		if not n_dropped:
			self.total += 1.0
			return 1.0, 1.0

		total = n_dropped + (self.params.learning_rate if self.params.xgboost_dart_mode else 1.0)
		# LightGBM takes 1 / total of the dropped weights off its sum, more than they lose when
		# the total adds the learning rate instead of 1.
		self.total += (1 - weights[dropped].sum()) / total

		return 1 / total, n_dropped / total
