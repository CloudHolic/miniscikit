"""Checks of parameter values and of how arrays fit together."""

from collections.abc import Collection

import numpy as np


def check_choice(name: str, value: object, choices: Collection[str]) -> None:
	"""Raise an error if the argument ``name`` is not one of the ``choices``."""
	if not isinstance(value, str) or value not in choices:
		raise ValueError(f"{name} must be one of {', '.join(map(repr, choices))}, got {value!r}")


def check_enough_samples(n_samples: int, **counts: int) -> None:
	"""Raise an error naming the first count that is larger than the number of samples."""
	for name, value in counts.items():
		if value > n_samples:
			raise ValueError(f"{name}={value} needs at least {value} samples, got {n_samples}")


def check_probabilities(name: str, values: np.ndarray) -> None:
	"""Raise an error unless each row holds probabilities that sum to 1."""
	if (values < 0).any() or not np.allclose(values.sum(axis=-1), 1):
		raise ValueError(f"{name} must hold probabilities that sum to 1, got {values}")


def check_same_length(n_targets: int, n_samples: int) -> None:
	"""Raise an error unless there is a target for each sample."""
	if n_targets != n_samples:
		raise ValueError(f"y has {n_targets} samples, but x has {n_samples}")


def check_same_shape(truth: np.ndarray, predicted: np.ndarray) -> None:
	"""Raise an error if the true and predicted targets differ in shape."""
	if truth.shape != predicted.shape:
		raise ValueError(f"y_true has shape {truth.shape}, but y_pred has {predicted.shape}")
