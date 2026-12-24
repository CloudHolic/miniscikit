"""Gradients and Hessians rounded to a few multiples of a scale set anew each round."""

import numpy as np


def quantized(values: np.ndarray, n_levels: float, rng: np.random.Generator | None) -> np.ndarray:
	"""``values`` rounded to multiples of their column's largest size over ``n_levels``."""
	scales = np.abs(values).max(axis=0) / n_levels
	steps = np.divide(values, scales, out=np.zeros_like(values), where=scales != 0)
	if rng is None:
		levels = np.sign(steps) * np.floor(np.abs(steps) + 0.5)
	else:
		# Rounding up with the chance of the remainder keeps the expected sums unchanged.
		lower = np.floor(steps)
		levels = lower + (rng.random(steps.shape) < steps - lower)

	return levels * scales
