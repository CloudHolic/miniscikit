"""Samples to train on or to decide when to stop."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_matrix, as_nonnegative_weights


@dataclass(frozen=True)
class Samples:
	"""Samples as given, each with 1 target and, if any are given, 1 weight."""

	X: np.ndarray
	y: np.ndarray
	weights: np.ndarray | None

	def take(self, rows: np.ndarray | slice) -> Samples:
		"""Samples of these ``rows``."""
		return Samples(
			self.X[rows], self.y[rows], None if self.weights is None else self.weights[rows]
		)


def as_training_matrix(X: ArrayLike) -> np.ndarray:
	"""Convert the samples to train on, which may hold NaN and infinity."""
	return as_matrix(X, allow_nan=True, allow_infinity=True).astype(np.float64)


def as_validation_samples(
	X: ArrayLike | None,
	y: ArrayLike | None,
	sample_weight: ArrayLike | None,
	n_features: int,
	as_targets: Callable[[ArrayLike, int], np.ndarray],
) -> Samples | None:
	"""Samples given to decide when to stop, if any."""
	if X is None:
		if y is not None or sample_weight is not None:
			raise ValueError("y_val and sample_weight_val need X_val")
		return None
	if y is None:
		raise ValueError("X_val needs y_val")

	X = as_training_matrix(X)
	if X.shape[1] != n_features:
		raise ValueError(f"X_val has {X.shape[1]} features, but X has {n_features}")
	weights = None if sample_weight is None else as_nonnegative_weights(sample_weight, len(X))

	return Samples(X, as_targets(y, len(X)), weights)
