"""Features that the interaction constraints leave to a node."""

import numpy as np


def allowed_features(
	sets: list[frozenset[int]] | None, path: frozenset[int], features: np.ndarray
) -> np.ndarray:
	"""Those of ``features`` that some set, if any are given, holds together with the ``path``."""
	if sets is None:
		return features

	allowed = frozenset().union(*(members for members in sets if path <= members))

	return features[np.isin(features, list(allowed))]
