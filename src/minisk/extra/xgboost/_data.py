"""Conversion of the samples, targets and weights between the user's arrays and the training's."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_single


@dataclass(frozen=True)
class TrainingData:
	"""Samples with their targets, weights and starting raw scores."""

	samples: np.ndarray
	targets: np.ndarray
	weights: np.ndarray
	margins: np.ndarray


def as_samples(x: ArrayLike, missing: float, *, fitting: bool) -> np.ndarray:
	"""Samples as float32, with NaN in place of the missing values."""
	samples = np.asarray(x)
	if samples.dtype.kind not in "biuf":
		raise ValueError(f"x must hold numbers, got {samples.dtype}")
	if samples.ndim != 2:
		raise ValueError(f"Expected a 2D array, got {samples.ndim}D")
	if samples.shape[1] == 0:
		raise ValueError("x must have at least 1 column")

	samples = samples.astype(np.float32)
	if not np.isnan(missing):
		samples[samples == missing] = np.nan

	infinite = np.isinf(samples)
	if infinite.any():
		if fitting:
			raise ValueError("Input data contains inf while missing is not set to inf")

		# Every threshold is finite, so the largest float32 values go the same way as inf.
		samples[infinite] = np.copysign(np.finfo(np.float32).max, samples[infinite])

	return samples


def as_targets(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Targets as float32 values in float64, one row per sample."""
	targets = np.asarray(y)
	if targets.dtype.kind not in "biuf":
		raise ValueError(f"y must hold numbers, got {targets.dtype}")
	if targets.ndim not in (1, 2) or len(targets) != n_samples:
		raise ValueError(f"y must have {n_samples} rows in a 1D or 2D array, got {targets.shape}")

	targets = as_single(targets)
	if not np.isfinite(targets).all():
		raise ValueError("Label contains NaN, infinity or a value too large")

	return targets


def as_target_columns(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Targets as ``as_targets`` gives them, with one column per output."""
	targets = as_targets(y, n_samples)

	return targets[:, np.newaxis] if targets.ndim == 1 else targets


def as_sample_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray:
	"""Sample weights as float32 values in float64, 1 for every sample if there are none."""
	if sample_weight is None:
		return np.ones(n_samples)

	weights = np.asarray(sample_weight)
	if weights.dtype.kind not in "biuf" or weights.shape != (n_samples,):
		raise ValueError(f"sample_weight must be {n_samples} numbers, got shape {weights.shape}")

	weights = as_single(weights)
	if not np.isfinite(weights).all() or (weights < 0).any():
		raise ValueError("Weights must be finite and non-negative")
	if n_samples and not weights.any():
		raise ValueError("Weights must contain at least one non-zero value")

	return weights


def as_feature_weights(feature_weights: ArrayLike | None, n_features: int) -> np.ndarray | None:
	"""Weights by which the features are drawn, one per feature."""
	if feature_weights is None:
		return None

	weights = np.asarray(feature_weights, dtype=np.float64)
	if weights.shape != (n_features,):
		raise ValueError(f"feature_weights must have {n_features} values, got {weights.shape}")

	if not np.isfinite(weights).all() or (weights < 0).any():
		raise ValueError("Feature weight must be finite and non-negative")

	return weights


def as_margins(base_margin: ArrayLike | None, n_samples: int, n_outputs: int) -> np.ndarray | None:
	"""Starting raw scores of the samples, one column per output."""
	if base_margin is None:
		return None

	margins = np.asarray(base_margin, dtype=np.float64)
	if margins.ndim == 1 and n_outputs == 1:
		margins = margins[:, np.newaxis]
	if margins.shape != (n_samples, n_outputs) or not np.isfinite(margins).all():
		raise ValueError(
			f"base_margin must be finite with shape ({n_samples}, {n_outputs}), got {margins.shape}"
		)

	return as_single(margins)
