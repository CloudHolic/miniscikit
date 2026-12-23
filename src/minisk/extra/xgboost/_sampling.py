"""Rows that each tree is grown on."""

import numpy as np

HESSIAN_SHARE = 0.1


def sample_rows(
	gradients: np.ndarray,
	hessians: np.ndarray,
	subsample: float,
	gradient_based: bool,
	rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
	"""Rows drawn for a tree, and the factor of their gradients and Hessians if not 1."""
	n_rows = len(gradients)
	if subsample == 1:
		return np.arange(n_rows), None
	if not gradient_based:
		return np.flatnonzero(rng.random(n_rows) < subsample), None

	# Each row is drawn with a chance in proportion to the size of its gradient, capped at 1,
	# and then counts for the rows that it stands for.
	scores = np.sqrt((gradients**2 + HESSIAN_SHARE * hessians**2).sum(axis=1))
	chances = np.minimum(1.0, _scale(scores, subsample * n_rows) * scores)
	drawn = np.flatnonzero(rng.random(n_rows) < chances)

	return drawn, 1 / chances[drawn]


def _scale(scores: np.ndarray, expected: float) -> float:
	"""Factor of the scores whose chances, capped at 1, add up to ``expected``."""
	ordered = np.sort(scores)[::-1]
	remaining = np.cumsum(ordered[::-1])[::-1]

	for n_capped in range(len(ordered)):
		if remaining[n_capped] <= 0:
			break
		scale = (expected - n_capped) / remaining[n_capped]
		if scale * ordered[n_capped] <= 1:
			return float(scale)

	return np.inf
