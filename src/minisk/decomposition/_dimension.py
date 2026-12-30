"""Number of principal components to keep."""

import math

import numpy as np


def count_components(
	n_components: float | str | None, variance: np.ndarray, ratio: np.ndarray, n_samples: int
) -> int:
	"""Number of components that the argument ``n_components`` asks for."""
	limit = len(ratio)
	if n_components is None:
		return limit

	if n_components == "mle":
		return _minka_dimension(variance.astype(np.float64), n_samples)

	if isinstance(n_components, float):
		if not 0 < n_components < 1:
			raise ValueError(f"A float n_components must be in (0, 1), got {n_components!r}")

		return min(int(np.searchsorted(ratio.cumsum(), n_components, side="right")) + 1, limit)

	if not isinstance(n_components, int | np.integer) or not 0 <= n_components <= limit:
		raise ValueError(
			f"n_components must be None, 'mle', a float in (0, 1) or an int from 0 to {limit}, "
			f"got {n_components!r}"
		)

	return int(n_components)


def _minka_dimension(spectrum: np.ndarray, n_samples: int) -> int:
	"""The dimension whose Laplace-approximated evidence is the largest (Minka, 2000)."""
	evidence = [_log_evidence(spectrum, n_samples, rank) for rank in range(1, len(spectrum))]

	return int(np.argmax([-np.inf, *evidence]))


def _log_evidence(spectrum: np.ndarray, n_samples: int, rank: int) -> float:
	n_features = len(spectrum)
	# An exactly low-rank spectrum would otherwise give a zero noise variance.
	noise = max(float(spectrum[rank:].mean()), 1e-15)
	if spectrum[rank - 1] <= noise:
		return -math.inf

	kept = spectrum[:rank]
	sizes = n_features - np.arange(rank)
	log_prior = -rank * math.log(2) + sum(
		math.lgamma(size / 2) - size / 2 * math.log(math.pi) for size in sizes
	)
	log_likelihood = -n_samples / 2 * (np.log(kept).sum() + (n_features - rank) * math.log(noise))

	inverse = 1 / np.concatenate([kept, np.full(n_features - rank, noise)])
	rows, cols = np.triu_indices(n_features, 1)
	rows, cols = rows[rows < rank], cols[rows < rank]
	curvature = (inverse[cols] - inverse[rows]) * (spectrum[rows] - spectrum[cols]) * n_samples
	n_parameters = n_features * rank - rank * (rank + 1) / 2

	return float(
		log_prior
		+ log_likelihood
		+ (n_parameters + rank) / 2 * math.log(2 * math.pi)
		- np.log(curvature).sum() / 2
		- rank / 2 * math.log(n_samples)
	)
