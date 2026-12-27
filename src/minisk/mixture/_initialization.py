"""Probabilities of the components for each sample to start from."""

import numpy as np

from minisk.cluster import KMeans, kmeans_plusplus

INITIALIZATIONS = ("kmeans", "k-means++", "random", "random_from_data")


def initial_responsibilities(
	x: np.ndarray, n_components: int, method: str, rng: np.random.Generator
) -> np.ndarray:
	"""Probability of each component for each sample, or zeros for samples left out."""
	n_samples = len(x)
	if method == "random":
		drawn = rng.random((n_samples, n_components))
		return drawn / drawn.sum(axis=1, keepdims=True)

	responsibilities = np.zeros((n_samples, n_components))
	seed = int(rng.integers(2**32))
	match method:
		case "kmeans":
			labels = KMeans(n_components, n_init=1, random_state=seed).fit(x).labels_
			responsibilities[np.arange(n_samples), labels] = 1
		case "k-means++":
			chosen = kmeans_plusplus(x, n_components, random_state=seed)[1]
			responsibilities[chosen, np.arange(n_components)] = 1
		case "random_from_data":
			chosen = rng.choice(n_samples, n_components, replace=False)
			responsibilities[chosen, np.arange(n_components)] = 1

	return responsibilities
