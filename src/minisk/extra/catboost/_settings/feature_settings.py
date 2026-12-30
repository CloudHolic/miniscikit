"""Parameters that hold a setting for each feature or name some of the features."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from minisk._core.inputs import as_real
from minisk._core.parameters import check_choice
from minisk.extra.catboost._borders import BORDER_TYPES
from minisk.extra.catboost._settings.descriptions import as_number

type PerFeature = list[float] | dict[int, float] | np.ndarray | str

NAN_MODES = ("Min", "Max", "Forbidden")
MAX_BORDERS = 65535


@dataclass(frozen=True)
class BorderRule:
	"""How many borders a feature gets, how they are chosen and where NaN goes."""

	count: int
	kind: str
	nan_mode: str


def per_feature(name: str, value: object, n_features: int, default: float) -> np.ndarray:
	"""Setting of each feature from a list, a dict or a string, the ``default`` where not given."""
	if isinstance(value, str):
		pairs = _written_pairs(name, value)
	elif isinstance(value, Mapping):
		pairs = [(_index(name, key, n_features), number) for key, number in value.items()]
	elif isinstance(value, list | np.ndarray):
		pairs = list(enumerate(value))
	else:
		raise ValueError(f"{name} must be a string, a list of numbers or a dict, got {value!r}")

	settings = np.full(n_features, default, dtype=np.float64)
	for feature, number in pairs:
		_check_index(name, feature, n_features)
		settings[feature] = as_real(name, as_number(number) if isinstance(number, str) else number)

	return settings


def ignored_features(value: object, n_features: int) -> np.ndarray:
	"""Whether each feature is ignored, from indices and ranges such as ``"2-5"``."""
	ignored = np.zeros(n_features, dtype=bool)
	for item in _items(value):
		if isinstance(item, str) and (found := re.fullmatch(r"(\d+)-(\d+)", item)):
			first, last = int(found[1]), int(found[2])
			_check_index("ignored_features", last, n_features)
			if first > last:
				raise ValueError(f"ignored_features has an empty range {item!r}")
			ignored[first : last + 1] = True
		else:
			ignored[_index("ignored_features", item, n_features)] = True

	return ignored


def border_rules(value: object, common: BorderRule, categorical: np.ndarray) -> list[BorderRule]:
	"""Rule of each feature, the ``common`` one where ``value`` has no text for the feature."""
	name = "per_float_feature_quantization"
	rules = [common] * len(categorical)
	seen: set[int] = set()
	for item in _items(value):
		found = re.fullmatch(r"(\d+):(.+)", item) if isinstance(item, str) else None
		if found is None:
			raise ValueError(
				f'{name} must hold strings like "0:border_count=32,nan_mode=Max", got {item!r}'
			)

		feature = int(found[1])
		_check_index(name, feature, len(categorical))
		if categorical[feature] or feature in seen:
			problem = "is categorical" if categorical[feature] else "is given more than once"
			raise ValueError(f"Feature {feature} of {name} {problem}")
		seen.add(feature)
		for part in found[2].split(","):
			rules[feature] = _changed_rule(rules[feature], part)

	return rules


def _changed_rule(rule: BorderRule, part: str) -> BorderRule:
	option, _, value = part.partition("=")
	match option:
		case "border_count":
			if not value.isdecimal() or not 1 <= int(value) <= MAX_BORDERS:
				raise ValueError(f"border_count must be in [1, {MAX_BORDERS}], got {value!r}")
			return replace(rule, count=int(value))
		case "border_type":
			check_choice("border_type", value, BORDER_TYPES)
			return replace(rule, kind=value)
		case "nan_mode":
			check_choice("nan_mode", value, NAN_MODES)
			return replace(rule, nan_mode=value)
		case _:
			raise ValueError(
				f"Unsupported float feature binarization option: {option!r}, "
				"must be border_count, border_type or nan_mode"
			)


def _written_pairs(name: str, text: str) -> list[tuple[int, str]]:
	"""Feature and number of each part of ``"(1,0,-1)"`` or ``"0:1,3:-1"``."""
	if text.startswith("(") and text.endswith(")"):
		return list(enumerate(text[1:-1].split(",")))

	pairs = [part.rpartition(":") for part in text.split(",")]
	if not all(feature.isdecimal() for feature, _, _ in pairs):
		raise ValueError(
			f'Incorrect format of {name}. Possible formats: "(1,0,0,-1)", "0:1,3:-1", got {text!r}'
		)

	return [(int(feature), number) for feature, _, number in pairs]


def _items(value: object) -> Iterable[object]:
	return value if isinstance(value, list | tuple | np.ndarray) else [value]


def _index(name: str, value: object, n_features: int) -> int:
	"""Index of a feature given as a whole number or as its text."""
	if isinstance(value, str) and value.isdecimal():
		value = int(value)
	if isinstance(value, float | np.floating) and float(value).is_integer():
		value = int(value)
	if isinstance(value, bool) or not isinstance(value, int | np.integer):
		raise ValueError(f"{name} must refer to features by their indices, got {value!r}")
	_check_index(name, int(value), n_features)

	return int(value)


def _check_index(name: str, feature: int, n_features: int) -> None:
	if not 0 <= feature < n_features:
		raise ValueError(f"{name} refers to feature {feature}, but x has {n_features} features")
