"""Checks and conversions of the samples, labels, weights, starting scores and feature names."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_whole_numbers
from minisk._ranking.groups import Groups
from minisk.exceptions import DataConversionWarning

AUTO = "auto"
JSON_CHARACTERS = set('"\\,:[]{}')
UNKNOWN_LABEL_HINT = (
	"Maybe you are trying to fit a classifier, which expects discrete classes on a "
	"regression target with continuous values."
)

type FeatureName = Sequence[str] | str
type CategoricalFeature = Sequence[int] | Sequence[str] | str


@dataclass(frozen=True)
class TrainingData:
	"""Samples and targets, with any weights, starting raw scores and groups."""

	samples: np.ndarray
	targets: np.ndarray
	weights: np.ndarray | None
	init_scores: np.ndarray | None
	groups: Groups | None


def as_single(values: np.ndarray) -> np.ndarray:
	"""``values`` rounded to single precision, still as float64."""
	return values.astype(np.float32).astype(np.float64)


def as_samples(X: ArrayLike, owner: str, *, fitting: bool) -> np.ndarray:
	"""Samples as float64, with at least two rows to fit or one to predict, and a column."""
	samples = np.asarray(X)
	if samples.dtype.kind in "SU":
		raise ValueError(
			"dtype='numeric' is not compatible with arrays of bytes/strings."
			"Convert your data to numeric values explicitly instead."
		)
	if samples.dtype.kind == "c":
		raise ValueError("Complex data not supported")
	if samples.ndim == 0:
		raise ValueError(
			f"Expected 2D array, got scalar array instead:\narray={samples}.\n"
			"Reshape your data either using array.reshape(-1, 1) if your data has a single "
			"feature or array.reshape(1, -1) if it contains a single sample."
		)
	if samples.ndim == 1:
		raise ValueError(
			f"Expected 2D array, got 1D array instead:\narray={samples}.\n"
			"Reshape your data either using array.reshape(-1, 1) if your data has a single "
			"feature or array.reshape(1, -1) if it contains a single sample."
		)
	if samples.ndim > 2:
		raise ValueError(
			f"Found array with dim {samples.ndim}, while dim <= 2 is required by {owner}."
		)

	samples = samples.astype(np.float64)
	n_samples, n_features = samples.shape
	minimum = 2 if fitting else 1
	if n_samples < minimum:
		raise ValueError(
			f"Found array with {n_samples} sample(s) (shape={samples.shape}) while a minimum "
			f"of {minimum} is required by {owner}."
		)
	if not n_features:
		raise ValueError(
			f"Found array with 0 feature(s) (shape={samples.shape}) while a minimum of 1 is "
			f"required by {owner}."
		)

	return samples


def as_targets(y: ArrayLike, n_samples: int) -> np.ndarray:
	"""Regression targets as a finite float64 vector."""
	targets = _as_vector(y, n_samples).astype(np.float64)
	if np.isnan(targets).any():
		raise ValueError("Input y contains NaN.")
	if np.isinf(targets).any():
		raise ValueError("Input y contains infinity or a value too large for dtype('float64').")

	return targets


def as_classes(y: ArrayLike, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
	"""Sorted classes of the labels and the position of each label among them."""
	labels = _as_vector(y, n_samples)
	if labels.dtype.kind == "O" and any(label is None for label in labels):
		raise ValueError(f"Unknown label type: unknown. {UNKNOWN_LABEL_HINT}")
	if labels.dtype.kind == "f":
		if np.isnan(labels).any():
			raise ValueError("Input contains NaN.")
		if not (labels == np.trunc(labels)).all():
			raise ValueError(f"Unknown label type: continuous. {UNKNOWN_LABEL_HINT}")

	classes, codes = np.unique(labels, return_inverse=True)
	if len(classes) < 2:
		raise ValueError(f"y has only one class ({classes[0]!r}), but at least 2 are needed")

	return classes, codes


def as_known_classes(y: ArrayLike, n_samples: int, classes: np.ndarray) -> np.ndarray:
	"""Position of each label among the ``classes`` seen in fitting."""
	positions = {label: position for position, label in enumerate(classes.tolist())}
	labels = _as_vector(y, n_samples).tolist()
	unseen = sorted({repr(label) for label in labels if label not in positions})
	if unseen:
		raise ValueError(f"y contains previously unseen labels: {', '.join(unseen)}")

	return np.array([positions[label] for label in labels], dtype=np.intp)


def as_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray | None:
	"""Non-negative sample weights, or None if there are none."""
	if sample_weight is None:
		return None

	weights = np.asarray(sample_weight, dtype=np.float64)
	if weights.ndim == 0:
		weights = np.full(n_samples, float(weights))
	if weights.ndim != 1:
		raise ValueError(
			f"Sample weights must be 1D array or scalar, got {weights.ndim}D array. Expected "
			f"either a scalar value or a 1D array of length {n_samples}."
		)
	if weights.shape != (n_samples,):
		raise ValueError(f"sample_weight.shape == {weights.shape}, expected ({n_samples},)!")
	if np.isnan(weights).any():
		raise ValueError("Input sample_weight contains NaN.")
	if np.isinf(weights).any():
		raise ValueError(
			"Input sample_weight contains infinity or a value too large for dtype('float64')."
		)
	if (weights < 0).any():
		raise ValueError(f"sample_weight must be non-negative, got {weights.min()!r}")

	return weights


def as_groups(group: ArrayLike | None, n_samples: int) -> Groups:
	"""Groups of neighboring samples given by their sizes."""
	if group is None:
		raise ValueError("Should set group for ranking task")

	sizes = as_whole_numbers("group", group, low=1).astype(np.int64)
	if sizes.sum() != n_samples:
		raise ValueError(
			f"Sum of query counts ({sizes.sum()}) differs from the length of #data ({n_samples})"
		)

	return Groups(np.repeat(np.arange(len(sizes)), sizes))


def as_init_scores(
	init_score: ArrayLike | None, n_samples: int, n_outputs: int
) -> np.ndarray | None:
	"""Starting raw scores of the samples, one column per output."""
	if init_score is None:
		return None

	scores = np.asarray(init_score, dtype=np.float64)
	if scores.ndim == 2 and scores.shape[1] != n_outputs:
		raise ValueError("Number of class for initial score error")
	if scores.size != n_samples * n_outputs:
		if scores.size % n_samples == 0:
			raise ValueError("Number of class for initial score error")
		raise ValueError("Initial score size doesn't match data size")

	# A flat array lists the samples of one class after another.
	if scores.ndim == 1:
		return scores.reshape(n_outputs, n_samples).T

	return scores.reshape(n_samples, n_outputs)


def feature_names(feature_name: FeatureName, n_features: int) -> tuple[list[str], bool]:
	"""Name of each feature, and whether the names were given."""
	if isinstance(feature_name, str) and feature_name == AUTO:
		return [f"Column_{i}" for i in range(n_features)], False

	names = [feature_name] if isinstance(feature_name, str) else list(feature_name)
	if len(names) != n_features:
		raise ValueError(
			f"Length of feature_name({len(names)}) and num_feature({n_features}) don't match"
		)
	if not all(isinstance(name, str) for name in names):
		raise ValueError(f"feature_name must be strings, got {names!r}")
	if any(JSON_CHARACTERS & set(name) for name in names):
		raise ValueError("Do not support special JSON characters in feature name.")

	names = [name.replace(" ", "_") for name in names]
	for name in names:
		if names.count(name) > 1:
			raise ValueError(f"Feature ({name}) appears more than one time.")

	return names, True


def categorical_mask(
	categorical_feature: CategoricalFeature,
	from_parameters: object,
	names: list[str],
	*,
	named: bool,
) -> np.ndarray:
	"""Whether each feature is categorical, from the argument of ``fit`` or the parameters."""
	chosen = from_parameters if isinstance(categorical_feature, str) else categorical_feature
	mask = np.zeros(len(names), dtype=bool)
	if chosen is None:
		return mask

	if isinstance(chosen, str) or not isinstance(chosen, Sequence | np.ndarray):
		raise ValueError(
			f"categorical_feature must be a list of feature indices or names, got {chosen!r}"
		)

	for feature in chosen:
		if isinstance(feature, str):
			if not named or feature not in names:
				raise TypeError(
					f"Wrong type(str) or unknown name({feature}) in categorical_feature"
				)
			mask[names.index(feature)] = True
		elif isinstance(feature, int | np.integer) and 0 <= feature < len(names):
			mask[int(feature)] = True
		else:
			raise ValueError(
				f"categorical_feature must be feature indices in [0, {len(names)}), got {feature!r}"
			)

	return mask


def warn_overridden(categorical_feature: CategoricalFeature, aliases: list[str]) -> None:
	"""Warn that the categorical features given to ``fit`` override those of the parameters."""
	if isinstance(categorical_feature, str):
		return

	for alias in aliases:
		warnings.warn(f"{alias} in param dict is overridden.", UserWarning, stacklevel=4)


def check_degrees(labels: np.ndarray, n_degrees: int) -> None:
	"""Raise an error if a label is not one of the first ``n_degrees`` degrees of relevance."""
	broken = np.flatnonzero(labels != np.floor(labels))
	if len(broken):
		raise ValueError(
			f"label should be int type (met {labels[broken[0]]:f}) for ranking task,\n"
			"for the gain of label, please set the label_gain parameter"
		)
	if (labels < 0).any():
		raise ValueError(f"Label should be non-negative (met {labels.min():f}) for ranking task")
	if (labels >= n_degrees).any():
		raise ValueError(
			f"Label {labels.max():g} is not less than the number of label mappings ({n_degrees})"
		)


def squeezed(values: np.ndarray) -> np.ndarray:
	"""Values of a single column as a 1D array, or every column as it is."""
	return values[:, 0] if values.shape[1] == 1 else values


def _as_vector(y: ArrayLike, n_samples: int) -> np.ndarray:
	values = np.asarray(y)
	if values.ndim == 2 and values.shape[1] == 1:
		warnings.warn(
			"A column-vector y was passed when a 1d array was expected. Please change the shape "
			"of y to (n_samples, ), for example using ravel().",
			DataConversionWarning,
			stacklevel=4,
		)
		values = values[:, 0]
	if values.ndim != 1:
		raise ValueError(f"y should be a 1d array, got an array of shape {values.shape} instead.")
	if len(values) != n_samples:
		raise ValueError(
			f"Found input variables with inconsistent numbers of samples: [{n_samples}, "
			f"{len(values)}]"
		)

	return values
