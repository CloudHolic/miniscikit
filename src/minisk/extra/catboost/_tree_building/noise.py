"""Random noise added to the scores of the questions."""

import numpy as np

from minisk.extra.catboost._parameters import CatBoostParams


class ScoreNoise:
	"""Noise in proportion to the size of the gradients."""

	def __init__(self, scale: float, kind: str, rng: np.random.Generator) -> None:
		self.scale = scale
		self.kind = kind
		self.rng = rng

	def added(self, scores: np.ndarray) -> np.ndarray:
		"""The ``scores`` with noise of their own for each."""
		if not self.scale:
			return scores
		if self.kind == "Gumbel":
			return scores - self.rng.gumbel(size=scores.shape) * self.scale

		return scores + self.rng.normal(size=scores.shape) * self.scale


def score_noise(
	params: CatBoostParams, gradients: np.ndarray, n_trees: int, rng: np.random.Generator
) -> ScoreNoise:
	"""Noise for the tree after ``n_trees`` others, given the weighted ``gradients``."""
	scale = params.random_strength
	if scale:
		n_rows = len(gradients)
		if params.langevin:
			deviation = langevin_deviation(params)
			gradients = gradients + rng.normal(size=gradients.shape) * deviation
		scale *= np.sqrt((gradients**2).sum() / n_rows)
		if params.random_score_type != "Gumbel":
			shrunk = n_rows * np.exp(-n_trees * params.learning_rate)
			scale *= shrunk / (1 + shrunk)

	return ScoreNoise(float(scale), params.random_score_type, rng)


def langevin_deviation(params: CatBoostParams) -> float:
	"""Deviation of the noise that langevin boosting adds to a gradient of unit weight."""
	if not params.langevin or not params.diffusion_temperature:
		return 0.0

	return float(np.sqrt(2 / (params.learning_rate * params.diffusion_temperature)))
