"""Constraints on the splits read from their parameters, one value per feature or sets of them."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from minisk.extra.lightgbm._cegb import SplitCosts
from minisk.extra.lightgbm._parameters import LGBMParams

GROUP = re.compile(r"\[([^\[\]]*)\]")


@dataclass(frozen=True)
class SplitConstraints:
	"""Constraints on the splits of every tree, and the costs of the splits if any."""

	directions: np.ndarray
	thresholds: list[np.ndarray]
	method: str
	monotone_penalty: float
	gain_factors: np.ndarray
	interactions: list[frozenset[int]] | None
	costs: SplitCosts | None


def split_constraints(
	params: LGBMParams, categorical: np.ndarray, thresholds: list[np.ndarray], n_samples: int
) -> SplitConstraints:
	"""Constraints of ``params`` on the splits at ``thresholds`` of ``n_samples`` rows."""
	n_features = len(categorical)
	lazy = _feature_costs("cegb_penalty_feature_lazy", params.cegb_penalty_feature_lazy, n_features)
	coupled = _feature_costs(
		"cegb_penalty_feature_coupled", params.cegb_penalty_feature_coupled, n_features
	)
	costs = None
	if params.cegb_tradeoff > 0 and (params.cegb_penalty_split > 0 or lazy.any() or coupled.any()):
		costs = SplitCosts(
			params.cegb_tradeoff, params.cegb_penalty_split, lazy, coupled, n_samples
		)

	return SplitConstraints(
		_monotone_directions(params.monotone_constraints, categorical),
		thresholds,
		params.monotone_constraints_method,
		params.monotone_penalty,
		_gain_factors(params.feature_contri, n_features),
		_interaction_sets(params.interaction_constraints, n_features),
		costs,
	)


def _monotone_directions(value: object, categorical: np.ndarray) -> np.ndarray:
	"""Direction, -1, 0 or 1, in which the output follows each feature."""
	n_features = len(categorical)
	if value is None:
		return np.zeros(n_features, dtype=np.int64)

	values = _per_feature("monotone_constraints", value, n_features)
	if not np.isin(values, (-1, 0, 1)).all():
		raise ValueError(f"monotone_constraints must be -1, 0 or 1, got {value!r}")
	if (values[categorical] != 0).any():
		raise ValueError("The output cannot be monotone with respect to categorical features")

	return values.astype(np.int64)


def _gain_factors(value: object, n_features: int) -> np.ndarray:
	"""Factor of the gain of a split on each feature, a negative one taken as 0."""
	if value is None:
		return np.ones(n_features)

	return np.maximum(_per_feature("feature_contri", value, n_features), 0.0)


def _feature_costs(name: str, value: object, n_features: int) -> np.ndarray:
	"""Cost of each feature given by the parameter ``name``, 0 without it."""
	if value is None:
		return np.zeros(n_features)

	values = _per_feature(name, value, n_features)
	if (values < 0).any():
		raise ValueError(f"{name} must not be negative, got {value!r}")

	return values


def _interaction_sets(value: object, n_features: int) -> list[frozenset[int]] | None:
	"""Sets of features that may share a path of a tree, None for no constraint."""
	if value is None:
		return None

	expected = "sets of feature indices, such as [[0, 1], [2]] or '[0,1],[2]'"
	if isinstance(value, str):
		if GROUP.sub("", value).replace(",", "").strip():
			raise ValueError(f"interaction_constraints must be {expected}, got {value!r}")
		groups: list[object] = [
			[item for item in found.split(",") if item.strip()] for found in GROUP.findall(value)
		]
	elif isinstance(value, Iterable):
		groups = list(value)
	else:
		raise ValueError(f"interaction_constraints must be {expected}, got {value!r}")

	sets = []
	for group in groups:
		if isinstance(group, str) or not isinstance(group, Iterable):
			raise ValueError(f"interaction_constraints must be {expected}, got {value!r}")
		features = frozenset(_feature_index(item, n_features) for item in group)
		if features:
			sets.append(features)

	return sets or None


def _feature_index(item: object, n_features: int) -> int:
	number = item
	if isinstance(item, str):
		try:
			number = float(item)
		except ValueError:
			number = None
	valid = isinstance(number, int | float | np.integer | np.floating) and not isinstance(
		number, bool
	)
	if not valid or not float(number).is_integer() or not 0 <= float(number) < n_features:
		raise ValueError(
			f"interaction_constraints must hold feature indices in [0, {n_features}), got {item!r}"
		)

	return int(float(number))


def _per_feature(name: str, value: object, n_features: int) -> np.ndarray:
	"""Numbers of ``value``, given as a sequence or separated by commas, one per feature."""
	message = f"{name} must have one finite number for each of the {n_features} features"
	try:
		items = value.split(",") if isinstance(value, str) else value
		values = np.asarray(items, dtype=np.float64)
	except TypeError, ValueError:
		raise ValueError(f"{message}, got {value!r}") from None
	if values.shape != (n_features,) or not np.isfinite(values).all():
		raise ValueError(f"{message}, got {value!r}")

	return values
