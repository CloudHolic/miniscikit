"""Checks of parameter values."""

import numpy as np


def check_at_least(minimum: float, **arguments: float | np.number) -> None:
	"""Raise an error naming the first argument that is below the minimum."""
	for name, value in arguments.items():
		if not value >= minimum:
			raise ValueError(f"{name} must be at least {minimum}, got {value}")


def check_counts(**counts: object) -> None:
	"""Raise an error naming the first argument that is not a positive integer."""
	for name, value in counts.items():
		if not isinstance(value, int | np.integer) or value < 1:
			raise ValueError(f"{name} must be a positive integer, got {value!r}")
