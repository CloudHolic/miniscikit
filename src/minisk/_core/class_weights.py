"""Sample weights that make up for how often each class occurs."""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

type OutputClassWeight = Mapping[Any, float] | Literal["balanced"] | None
type ClassWeight = OutputClassWeight | list[OutputClassWeight]


def class_sample_weights(
	class_weight: ClassWeight,
	classes: list[np.ndarray],
	codes: np.ndarray,
	repeats: np.ndarray | None = None,
) -> np.ndarray:
	"""Weight of each sample, the product of its class weights."""
	n_outputs = len(classes)
	if not isinstance(class_weight, list):
		if n_outputs > 1 and isinstance(class_weight, Mapping):
			raise ValueError(
				"class_weight must be a list with one dict per output for several outputs"
			)
		class_weight = [class_weight] * n_outputs
	elif n_outputs == 1:
		raise ValueError('class_weight must be a dict or "balanced" for a single output')
	elif len(class_weight) != n_outputs:
		raise ValueError(
			f"class_weight has {len(class_weight)} entries, but y has {n_outputs} outputs"
		)

	for weight in class_weight:
		_check_output_class_weight(weight)

	repeats = np.ones(len(codes)) if repeats is None else repeats
	weights = [
		_output_weights(weight, output_classes, column, repeats)
		for weight, output_classes, column in zip(class_weight, classes, codes.T, strict=True)
	]

	return np.prod(weights, axis=0)


def _output_weights(
	class_weight: OutputClassWeight, classes: np.ndarray, codes: np.ndarray, repeats: np.ndarray
) -> np.ndarray:
	if class_weight is None:
		return np.ones(len(codes))
	if class_weight == "balanced":
		# Classes without copies get no weight, and are not counted among the classes.
		counts = np.bincount(codes, repeats, minlength=len(classes))
		present = counts > 0
		balanced = np.divide(
			repeats.sum(), present.sum() * counts, out=np.zeros(len(classes)), where=present
		)
		return balanced[codes]

	labels = classes.tolist()
	unweighted = [label for label in labels if label not in class_weight]
	if unweighted and len(labels) - len(unweighted) < len(class_weight):
		raise ValueError(
			f"class_weight has labels that are not classes, and none for the classes {unweighted}"
		)

	weights = np.array([class_weight.get(label, 1.0) for label in labels], dtype=np.float64)
	if not (np.isfinite(weights) & (weights >= 0)).all():
		raise ValueError("Class weights must be finite and non-negative")

	return weights[codes]


def _check_output_class_weight(class_weight: object) -> None:
	if class_weight is None or class_weight == "balanced" or isinstance(class_weight, Mapping):
		return

	raise ValueError(
		f'class_weight must be None, "balanced", a dict or a list of them, got {class_weight!r}'
	)
