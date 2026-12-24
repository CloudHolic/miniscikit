"""Uncertainty of the predictions, from the models that training passed on its way."""

import numpy as np

from minisk._core.numeric import sigmoid, softmax
from minisk._core.parameters import check_choice
from minisk.extra.catboost._data import Samples
from minisk.extra.catboost._trained_model import TrainedModel

KINDS = ("VirtEnsembles", "TotalUncertainty")
UNSUPPORTED = ("MultiRMSE", "MultiRMSEWithMissingValues", None)


def ensemble_predictions(
	model: TrainedModel,
	samples: Samples,
	stop: int,
	n_members: int,
	kind: str,
	loss: str | None,
	*,
	classifies: bool,
) -> np.ndarray:
	"""Predictions of each member, or the parts of the uncertainty that they show."""
	check_choice("prediction_type", kind, KINDS)
	if loss in UNSUPPORTED:
		raise ValueError(f"Uncertainty is not supported for {loss or 'custom losses'}")

	members = _members(model, samples, stop, n_members)
	if loss == "RMSEWithUncertainty":
		members[:, :, 1] = np.exp(2 * members[:, :, 1])
	if kind == "VirtEnsembles":
		return members
	if classifies:
		return _entropies(members, loss)
	if loss == "RMSEWithUncertainty":
		centers, variances = members[:, :, 0], members[:, :, 1]
		return np.column_stack([centers.mean(axis=1), centers.var(axis=1), variances.mean(axis=1)])
	if members.shape[2] > 1:
		raise ValueError(f"{kind} is not supported for {loss}")

	return np.column_stack([members.mean(axis=1), members.var(axis=1)])


def _members(model: TrainedModel, samples: Samples, stop: int, n_members: int) -> np.ndarray:
	"""Raw scores that the model gave at even steps through the last half of its training."""
	step = stop // 2 // n_members
	if not step:
		raise ValueError(f"{n_members} virtual ensembles need {2 * n_members} trees, got {stop}")

	matrix = model.matrix(samples)
	raw = np.zeros((len(samples), len(model.ensemble.base))) + model.ensemble.base
	members = np.empty((len(samples), n_members, raw.shape[1]))
	for index in range(stop):
		raw += model.added(index, matrix)
		later, rest = divmod(stop - 1 - index, step)
		if not rest and later < n_members:
			# What was learned by then has shrunk ahead of each of the later trees.
			members[:, n_members - 1 - later] = raw / model.factors[index + 1 : stop].prod()

	return members


def _entropies(members: np.ndarray, loss: str | None) -> np.ndarray:
	"""Mean entropy of the members, and the entropy of the mean of their probabilities."""
	if loss == "MultiClass":
		chances = softmax(members, axis=2)[:, :, np.newaxis]
	else:
		chances = np.stack([sigmoid(members), sigmoid(-members)], axis=3)

	return np.column_stack(
		[_entropy(chances).mean(axis=1), _entropy(chances.mean(axis=1, keepdims=True))[:, 0]]
	)


def _entropy(chances: np.ndarray) -> np.ndarray:
	"""Entropy of the choices on the last axis, summed over the independent ones before it."""
	return -(chances * np.log(np.where(chances > 0, chances, 1.0))).sum(axis=(2, 3))
