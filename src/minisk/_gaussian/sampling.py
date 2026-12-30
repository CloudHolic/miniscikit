"""Random samples of Gaussians."""

import numpy as np


def gaussian_samples(
	means: np.ndarray, matrices: np.ndarray, components: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
	"""One sample for each of the ``components``, from the Gaussian of that number."""
	factors = np.linalg.cholesky(matrices)
	noise = rng.standard_normal((len(components), means.shape[1]))

	return means[components] + np.einsum("nij,nj->ni", factors[components], noise)
