"""Gradient descent with momentum and a gain for each coordinate."""

import numpy as np

from minisk.manifold._divergence import Divergence

# Steps for which the probabilities are exaggerated, which lets clusters move past each other.
EARLY_STEPS = 250
CHECK_INTERVAL = 50


def descend(
	divergence: Divergence,
	points: np.ndarray,
	*,
	learning_rate: float,
	exaggeration: float,
	max_iter: int,
	patience: int,
	min_norm: float,
) -> tuple[np.ndarray, int]:
	"""Points moved to where the divergence is low, and the number of steps taken."""
	points, n_early = _stage(
		divergence,
		points,
		EARLY_STEPS,
		learning_rate=learning_rate,
		momentum=0.5,
		exaggeration=exaggeration,
		patience=None,
		min_norm=min_norm,
	)
	points, n_late = _stage(
		divergence,
		points,
		max_iter - n_early,
		learning_rate=learning_rate,
		momentum=0.8,
		exaggeration=1,
		patience=patience,
		min_norm=min_norm,
	)

	return points, n_early + n_late


def _stage(
	divergence: Divergence,
	points: np.ndarray,
	n_steps: int,
	*,
	learning_rate: float,
	momentum: float,
	exaggeration: float,
	patience: int | None,
	min_norm: float,
) -> tuple[np.ndarray, int]:
	"""``patience`` is the number of steps without a lower divergence, or None for no limit."""
	step, gains = np.zeros_like(points), np.ones_like(points)
	lowest, lowest_at = np.inf, 0

	for i in range(n_steps):
		gradient = divergence.gradient(points, exaggeration)
		gains = np.where(step * gradient < 0, gains + 0.2, gains * 0.8).clip(min=0.01)
		gradient *= gains
		step = momentum * step - learning_rate * gradient
		moved = points + step

		if (i + 1) % CHECK_INTERVAL == 0:
			if patience is not None:
				value = divergence.value(points)
				if value < lowest:
					lowest, lowest_at = value, i
				elif i - lowest_at > patience:
					return moved, i + 1
			if np.linalg.norm(gradient) <= min_norm:
				return moved, i + 1

		points = moved

	return points, n_steps
