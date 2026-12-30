"""Samples that places in the embedding stand for."""

import numpy as np

from minisk._core.blocks import row_blocks
from minisk._distances.metric import Metric
from minisk._neighbors.nearest import nearest_among

# Fitted samples that a place takes after. More of them blur the samples and fewer keep noise.
N_NEAREST = 8


def samples_at(
	places: np.ndarray,
	positions: np.ndarray,
	samples: np.ndarray,
	metric: Metric,
	a: float,
	b: float,
) -> np.ndarray:
	"""Means of the samples with the nearest ``positions``, weighted like edges to them."""
	count = min(N_NEAREST, len(positions))
	nearest, distances = nearest_among(places, positions, count, metric)
	# Only the ratios matter, and those of places far away would vanish.
	logs = -np.logaddexp(0, np.log(a) + 2 * b * np.log(np.maximum(distances, 1e-300)))
	weights = np.exp(logs - logs.max(axis=1, keepdims=True))
	weights /= weights.sum(axis=1, keepdims=True)

	means = np.empty((len(places), samples.shape[1]))
	for rows in row_blocks(len(places), count * samples.shape[1]):
		means[rows] = (weights[rows, np.newaxis] @ samples[nearest[rows]])[:, 0]

	return means
