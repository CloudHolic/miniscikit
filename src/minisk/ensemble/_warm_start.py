"""Checks that a fit can go on from the last one."""

import numpy as np


def check_n_trees(name: str, value: int, fitted_name: str, n_fitted: int) -> None:
	"""Raise an error if the last fit already has more trees than asked for."""
	if value < n_fitted:
		raise ValueError(
			f"{name}={value} must be at least {fitted_name}={n_fitted} when warm_start is True"
		)


def check_n_features(n_features: int, n_fitted: int) -> None:
	"""Raise an error if the samples have other features than those of the last fit."""
	if n_features != n_fitted:
		raise ValueError(
			f"warm_start needs the {n_fitted} features of the last fit, got {n_features}"
		)


def check_classes(classes: list[np.ndarray], fitted: np.ndarray | list[np.ndarray]) -> None:
	"""Raise an error if the classes of an output differ from those of the last fit."""
	expected = fitted if isinstance(fitted, list) else [fitted]
	if len(classes) != len(expected) or not all(
		np.array_equal(found, known) for found, known in zip(classes, expected, strict=True)
	):
		raise ValueError(f"warm_start needs the classes of the last fit, {fitted}")


def check_objective[T](objective: T, fitted: T) -> None:
	"""Raise an error if the objective is of another kind than that of the last fit."""
	if type(objective) is not type(fitted):
		raise ValueError("warm_start needs the loss of the last fit")
