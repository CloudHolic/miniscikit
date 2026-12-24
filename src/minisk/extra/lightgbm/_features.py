"""Features that each tree and each node of a tree may split on."""

import numpy as np


def drawn(features: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
	"""The ``fraction`` of ``features``, rounded half up but at least one, drawn in their order."""
	count = max(1, int(np.floor(fraction * len(features) + 0.5)))
	if count >= len(features):
		return features

	return np.sort(rng.choice(features, count, replace=False))
