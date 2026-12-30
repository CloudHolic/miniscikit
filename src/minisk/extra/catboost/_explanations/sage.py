"""Part of each feature in what the model takes off the loss, by sampling."""

import numpy as np

from minisk.extra.catboost._data import Samples, TrainingData
from minisk.extra.catboost._metrics.metric import Metric
from minisk.extra.catboost._trained_model import TrainedModel

# Standard error at which the sampling stops, as a part of the range of the values.
PRECISION = 0.025
# Rounds before the first estimate of that error.
FIRST_ROUNDS = 16


def sage_values(
	model: TrainedModel,
	data: TrainingData,
	metric: Metric,
	*,
	n_rounds: int,
	batch_size: int,
	stops_early: bool,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Mean fall of the loss when a feature is revealed after others in a random order."""
	features = np.array(sorted(model.used_features()), dtype=np.int64)
	falls = np.zeros((n_rounds, data.samples.n_features))
	if not len(features):
		return falls[0]

	for done in range(n_rounds):
		order = rng.permutation(features)
		batch = data.rows(_drawn_rows(data, batch_size, rng))
		falls[done, order] = np.diff(_merits(model, data.samples, batch, metric, order, rng))
		if stops_early and done + 1 >= FIRST_ROUNDS and _is_settled(falls[: done + 1]):
			return falls[: done + 1].mean(axis=0)

	return falls.mean(axis=0)


def _drawn_rows(data: TrainingData, batch_size: int, rng: np.random.Generator) -> np.ndarray:
	"""Random rows, or all those of random groups if there are any."""
	groups, n_rows = data.targets.groups, len(data.samples)
	if groups is None:
		return rng.choice(n_rows, min(batch_size, n_rows), replace=False)

	order = rng.permutation(len(groups))
	n_drawn = np.searchsorted(np.cumsum(groups.sizes[order]), batch_size, side="right")
	drawn = np.zeros(len(groups), dtype=bool)
	drawn[order[: max(int(n_drawn), 1)]] = True

	return np.flatnonzero(drawn[groups.codes])


def _merits(
	model: TrainedModel,
	background: Samples,
	batch: TrainingData,
	metric: Metric,
	order: np.ndarray,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Merit of the ``batch`` with none, then one more and at last all features revealed."""
	size, n_stages = len(batch.samples), len(order) + 1
	stages = batch.samples.rows(np.tile(np.arange(size), n_stages))
	for place, feature in enumerate(order.tolist()):
		# A hidden feature takes the values of random rows, apart from the other features.
		hidden = np.arange((place + 1) * size)
		drawn = np.tile(rng.integers(len(background), size=size), place + 1)
		if feature in stages.categories:
			stages.categories[feature][hidden] = background.categories[feature][drawn]
		else:
			stages.numbers[hidden, feature] = background.numbers[drawn, feature]

	raw = model.raw(stages, 0, model.ensemble.n_rounds).reshape(n_stages, size, -1)
	if batch.baseline is not None:
		raw += batch.baseline

	return np.array([metric.merit(metric.value(batch.targets, scores)) for scores in raw])


def _is_settled(falls: np.ndarray) -> bool:
	"""Whether the means of the rounds are precise enough to tell the features apart."""
	errors = falls.std(axis=0, ddof=1) / np.sqrt(len(falls))

	return bool(errors.max() <= PRECISION * np.ptp(falls.mean(axis=0)))
