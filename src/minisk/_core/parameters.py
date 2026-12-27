"""Checks of parameter values."""

from collections.abc import Collection

import numpy as np


def check_at_least(minimum: float, **arguments: float | np.number) -> None:
	"""Raise an error naming the first argument that is below the minimum."""
	for name, value in arguments.items():
		if not value >= minimum:
			raise ValueError(f"{name} must be at least {minimum}, got {value}")


def check_choice(name: str, value: object, choices: Collection[str]) -> None:
	"""Raise an error if the argument ``name`` is not one of the ``choices``."""
	if value not in choices:
		raise ValueError(f"{name} must be one of {', '.join(map(repr, choices))}, got {value!r}")


def check_counts(**counts: object) -> None:
	"""Raise an error naming the first argument that is not a positive integer."""
	for name, value in counts.items():
		if not isinstance(value, int | np.integer) or value < 1:
			raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_enough_samples(n_samples: int, **counts: int) -> None:
	"""Raise an error naming the first count that is larger than the number of samples."""
	for name, value in counts.items():
		if value > n_samples:
			raise ValueError(f"{name}={value} needs at least {value} samples, got {n_samples}")


def check_probabilities(name: str, values: np.ndarray) -> None:
	"""Raise an error unless each row holds probabilities that sum to 1."""
	if (values < 0).any() or not np.allclose(values.sum(axis=-1), 1):
		raise ValueError(f"{name} must hold probabilities that sum to 1, got {values}")
