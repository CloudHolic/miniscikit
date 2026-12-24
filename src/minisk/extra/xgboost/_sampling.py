"""Rows that each tree is grown on."""

import numpy as np

from minisk._boosting.gradient_sampling import capped_chances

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

	# Each row drawn counts for the rows that it stands for.
	scores = np.sqrt((gradients**2 + HESSIAN_SHARE * hessians**2).sum(axis=1))
	chances = capped_chances(scores, subsample * n_rows)
	drawn = np.flatnonzero(rng.random(n_rows) < chances)

	return drawn, 1 / chances[drawn]
