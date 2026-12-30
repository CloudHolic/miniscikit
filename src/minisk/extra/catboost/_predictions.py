"""Raw scores turned into the predictions that are asked for."""

import numpy as np

from minisk._core.numeric import logit, logsumexp
from minisk._core.parameters import check_choice
from minisk.extra.catboost._settings.loss_traits import MULTILABEL

PREDICTION_TYPES = (
	"Class",
	"RawFormulaVal",
	"Probability",
	"LogProbability",
	"Exponent",
	"RMSEWithUncertainty",
)
SEPARATE = ("MultiClassOneVsAll", *MULTILABEL)


def predictions(
	raw: np.ndarray,
	kind: str,
	loss: str | None,
	classes: np.ndarray | None,
	threshold: float = 0.5,
) -> np.ndarray:
	"""Predictions of this ``kind``, where one output has a dimension less than several."""
	check_choice("prediction_type", kind, PREDICTION_TYPES)
	single = raw.shape[1] == 1

	match kind:
		case "RawFormulaVal":
			return raw[:, 0] if single else raw
		case "Exponent":
			return np.exp(raw[:, 0] if single else raw[:, :1])
		case "RMSEWithUncertainty":
			if loss != "RMSEWithUncertainty":
				raise ValueError(f"{kind} predictions need a model trained with that loss")
			return np.column_stack([raw[:, 0], np.exp(2 * raw[:, 1])])
		case "Class":
			if classes is None:
				raise ValueError("Class predictions need a model that classifies")
			return _classes(raw, loss, classes, threshold)
		case _:
			logs = _log_chances(raw, loss)
			return logs if kind == "LogProbability" else np.exp(logs)


def chances(raw: np.ndarray, loss: str | None) -> np.ndarray:
	"""Probability of each output, which for a single one is that of the second class."""
	return np.exp(_log_chances(raw, loss))[:, -raw.shape[1] :]


def raw_border(threshold: float) -> float:
	"""Raw score at which the probability reaches the ``threshold``."""
	with np.errstate(divide="ignore"):
		return float(logit(np.asarray(threshold)))


def _classes(
	raw: np.ndarray, loss: str | None, classes: np.ndarray, threshold: float
) -> np.ndarray:
	if raw.shape[1] > 1 and loss not in MULTILABEL:
		return classes[np.argmax(raw, axis=1)][:, np.newaxis]

	positive = raw > raw_border(threshold)
	if loss in MULTILABEL:
		return positive[:, 0].astype(np.int64) if raw.shape[1] == 1 else positive.astype(np.int64)

	return classes[positive[:, 0].astype(np.intp)]


def _log_chances(raw: np.ndarray, loss: str | None) -> np.ndarray:
	if raw.shape[1] == 1:
		return -np.logaddexp(0, np.column_stack([raw, -raw]))
	if loss in SEPARATE:
		return -np.logaddexp(0, -raw)

	return raw - logsumexp(raw, axis=1, keepdims=True)
