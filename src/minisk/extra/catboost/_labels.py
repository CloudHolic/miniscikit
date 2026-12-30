"""Targets with their loss, the classes of the labels, and the weights of the classes."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_integer, as_real
from minisk._core.parameters import check_choice
from minisk.extra.catboost._data import as_target_array, as_targets
from minisk.extra.catboost._settings.descriptions import Description, name_of
from minisk.extra.catboost._settings.loss_traits import LOSSES, MULTICLASS, MULTILABEL, PROBABILITY

BINARY = [
	name for name, traits in LOSSES.items() if traits.binary_labels and name not in MULTILABEL
]
WITH_CLASS_WEIGHTS = ("Logloss", *MULTICLASS)


@dataclass(frozen=True)
class Labels:
	"""Targets as training takes them, with their loss and what they say about the classes."""

	loss: Description | object
	targets: np.ndarray
	n_outputs: int
	# The same conversion of the targets of other samples.
	convert: Callable[[ArrayLike, int], np.ndarray]
	classes: np.ndarray | None = None
	# Factor of the weights of the samples of each class.
	multipliers: np.ndarray | None = None

	@property
	def loss_name(self) -> str | None:
		"""Name of the loss, or None if the user defined it."""
		return name_of(self.loss)


@dataclass(frozen=True)
class Classes:
	"""Classes in the order of the outputs, and how labels are turned into them."""

	values: np.ndarray
	# Labels above the border, in single precision as they are, are the second class.
	border: float | None = None
	# Labels are already 0 and 1, or probabilities.
	coded: bool = False

	def codes(self, y: ArrayLike, n_samples: int) -> np.ndarray:
		"""Position of the class of each label, or the labels that are codes, in float64."""
		if self.border is not None:
			return (as_targets(y, n_samples) > self.border).astype(np.float64)
		if self.coded:
			return as_targets(y, n_samples)

		labels = _label_vector(y, n_samples)
		numeric = labels.dtype.kind != "O" or self.values.dtype.kind != "O"
		positions = {key: i for i, key in enumerate(_keys(self.values, numeric=numeric))}
		distinct, inverse = np.unique(labels, return_inverse=True)
		keys = _keys(distinct, numeric=numeric)
		for label, key in zip(distinct.tolist(), keys, strict=True):
			if key not in positions:
				raise ValueError(f'Unknown class label: "{label}"')

		found = np.array([positions[key] for key in keys], dtype=np.float64)

		return found[inverse][:, np.newaxis]


def find_classes(
	y: ArrayLike, n_samples: int, loss: str | None, given: Mapping[str, Any]
) -> Classes:
	"""Classes given by the parameters, or else those of the labels in ascending order."""
	border = given.get("target_border")
	named = given.get("class_names") is not None
	if border is not None:
		if loss not in (None, "CrossEntropy", *BINARY):
			raise ValueError(
				"targetBorder should be specified only for binary classification problems"
			)
		if named:
			raise ValueError(
				"Specifying target border is incompatible with specifying class labels"
			)
		return Classes(np.array([0, 1]), border=float(np.float32(as_real("target_border", border))))

	if loss in PROBABILITY or loss in MULTILABEL:
		return _coded_classes(y, n_samples, loss, given)

	names = _given_classes(loss, given)
	if names is None:
		names = _sorted_classes(_label_vector(y, n_samples))
		if len(names) < 2:
			raise ValueError(f"Target contains only one unique value: {names[0]!r}")
	if loss in BINARY and len(names) != 2:
		raise ValueError(
			"Target with classes must contain only 2 unique values for binary classification, "
			f"got {len(names)}"
		)

	return Classes(names)


def class_multipliers(
	given: Mapping[str, Any],
	loss: str | None,
	classes: np.ndarray,
	codes: np.ndarray,
	weights: np.ndarray | None,
) -> np.ndarray | None:
	"""Weight of each class, by which the weights of its samples are multiplied, if any."""
	names = [
		name
		for name in ("scale_pos_weight", "class_weights", "auto_class_weights")
		if given.get(name) is not None
	]
	if not names or given.get("auto_class_weights") == "None":
		return None
	if len(names) > 1:
		raise ValueError(
			"only one of the parameters scale_pos_weight, class_weights, auto_class_weights "
			"should be initialized."
		)

	# A loss without a name is one that the user defined.
	if loss is not None and loss not in WITH_CLASS_WEIGHTS:
		raise ValueError(
			"class weights takes effect only with Logloss, MultiClass, MultiClassOneVsAll and "
			"user-defined loss functions"
		)

	match names[0]:
		case "scale_pos_weight":
			if loss != "Logloss":
				raise ValueError(
					"scale_pos_weight is supported only for binary classification Logloss loss"
				)
			return np.array([1, as_real(names[0], given[names[0]], low=0)])
		case "class_weights":
			return _given_multipliers(given[names[0]], classes)
		case _:
			return _balancing(given[names[0]], len(classes), codes, weights)


def check_single_target(targets: np.ndarray) -> None:
	"""Raise an error if the ``targets`` have several columns."""
	if targets.shape[1] != 1:
		raise ValueError(
			"Currently only multi-regression, multilabel and survival objectives work with "
			"multidimensional target"
		)


def _given_multipliers(value: object, classes: np.ndarray) -> np.ndarray:
	if isinstance(value, Mapping):
		numbers = dict(zip(_keys_of(list(value), classes), value.values(), strict=True))
		keys = _keys_of(classes.tolist(), classes)
		if set(numbers) != set(keys):
			raise ValueError(
				f"class_weights must have a weight for each of the classes {classes.tolist()}, "
				f"got {value!r}"
			)
		listed = [numbers[key] for key in keys]
	elif isinstance(value, list | tuple | np.ndarray):
		listed = list(value)
	else:
		raise ValueError(f"class_weights must be a list or a dict of weights, got {value!r}")

	if len(listed) != len(classes):
		raise ValueError(
			f"class weights size data size ({len(listed)}) is not equal to class count "
			f"({len(classes)})"
		)
	multipliers = np.array([as_real("class_weights", number, low=0) for number in listed])
	if not multipliers.any():
		raise ValueError("At least one of class_weights must be positive")

	return multipliers


def _balancing(
	kind: object, n_classes: int, codes: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
	"""Weights that make up for the classes that are rarer than the most common one."""
	check_choice("auto_class_weights", kind, ("None", "Balanced", "SqrtBalanced"))
	totals = np.bincount(codes[:, 0].astype(np.intp), weights, minlength=n_classes)
	ratios = np.divide(totals.max(), totals, out=np.ones(n_classes), where=totals > 0)

	return ratios if kind == "Balanced" else np.sqrt(ratios)


def _coded_classes(
	y: ArrayLike, n_samples: int, loss: str | None, given: Mapping[str, Any]
) -> Classes:
	"""Classes of labels that are 0 and 1, or probabilities of 1, checked to be so."""
	targets = as_targets(y, n_samples)
	if loss in PROBABILITY:
		if targets.min() < 0 or targets.max() > 1:
			raise ValueError(
				f"Target of {loss} must be in range [0, 1], got values from {targets.min()} to "
				f"{targets.max()}"
			)
	elif not np.isin(targets, (0, 1)).all():
		raise ValueError(f"Target Labels for {loss} must be 0 or 1")

	names = _named_classes(given)
	if loss not in MULTILABEL:
		if names is not None:
			raise ValueError("Converted real target is incompatible with specifying class names")
		return Classes(np.array([0, 1]), coded=True)
	if names is None:
		names = np.arange(targets.shape[1])
	if len(names) != targets.shape[1]:
		raise ValueError(f"class_names has {len(names)} names for {targets.shape[1]} labels")

	return Classes(names, coded=True)


def _given_classes(loss: str | None, given: Mapping[str, Any]) -> np.ndarray | None:
	names = _named_classes(given)
	weights = given.get("class_weights")
	if names is None and isinstance(weights, Mapping):
		names = _as_names("class_weights", list(weights))

	count = given.get("classes_count")
	if count is None or count == 0:
		return names

	count = as_integer("classes_count", count, low=2)
	if loss in BINARY:
		raise ValueError(
			"classes_count parameter takes effect only with MultiClass/MultiClassOneVsAll and "
			"user-defined loss functions"
		)
	if names is None:
		return np.arange(count)
	if len(names) != count:
		raise ValueError(f"classes_count is {count}, but there are {len(names)} class names")

	return names


def _named_classes(given: Mapping[str, Any]) -> np.ndarray | None:
	names = given.get("class_names")
	if names is None:
		return None
	if not isinstance(names, list | tuple | np.ndarray):
		raise ValueError(f"class_names must be a list, got {names!r}")

	return _as_names("class_names", list(names)) if len(names) else None


def _as_names(parameter: str, names: list[object]) -> np.ndarray:
	array = _same_type(parameter, names)
	if len(np.unique(array)) < max(len(array), 2):
		raise ValueError(f"{parameter} must name at least 2 different classes, got {names!r}")

	return array


def _label_vector(y: ArrayLike, n_samples: int) -> np.ndarray:
	values = as_target_array(y, n_samples)
	check_single_target(values)

	return _same_type("Labels", values[:, 0].tolist())


def _same_type(name: str, labels: list[object]) -> np.ndarray:
	"""Finite numbers as an array of numbers, or strings as an array of objects."""
	labels = [label.decode() if isinstance(label, bytes) else label for label in labels]
	if all(isinstance(label, str) for label in labels):
		return np.array(labels, dtype=object)
	if any(label is None or isinstance(label, str) for label in labels):
		raise ValueError(f"{name} must be all numbers or all strings")

	numbers = np.array(labels)
	if numbers.ndim != 1 or numbers.dtype.kind not in "biuf" or not np.isfinite(numbers).all():
		raise ValueError(f"{name} must be finite numbers or strings")

	return numbers


def _sorted_classes(labels: np.ndarray) -> np.ndarray:
	"""Distinct labels in ascending order, where texts that are all numbers go by their value."""
	distinct = np.unique(labels)
	if distinct.dtype.kind != "O":
		return distinct

	numbers = [_written_number(label) for label in distinct]
	if None in numbers:
		return distinct

	return distinct[np.argsort(np.array(numbers), kind="stable")]


def _keys(labels: np.ndarray, *, numeric: bool) -> list[float | int | str]:
	"""Values by which labels and classes are matched, numbers unless both are strings."""
	if labels.dtype.kind != "O" or not numeric:
		return labels.tolist()

	numbers = [_written_number(label) for label in labels]
	if any(number is None for number in numbers):
		raise ValueError("Labels and class names must be both numeric, or both strings")

	return [number for number in numbers if number is not None]


def _keys_of(names: list[object], classes: np.ndarray) -> list[float | int | str]:
	"""Keys of the ``names`` that are given for the ``classes``."""
	array = _same_type("Keys of class_weights", names)

	return _keys(array, numeric=array.dtype.kind != "O" or classes.dtype.kind != "O")


def _written_number(label: str) -> float | None:
	try:
		return float(label)
	except ValueError:
		return None
