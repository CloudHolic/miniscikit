"""Values of leaves that are found together from the pairs of samples between them."""

import numpy as np

from minisk._ranking.pairs import WeightedPairs

# Pull of the values of the leaves toward their average.
CENTERING = float(np.float32(0.1))


def between_leaves(pairs: WeightedPairs, leaves: np.ndarray, n_leaves: int) -> np.ndarray:
	"""Weight of the pairs between each two leaves."""
	places = leaves[pairs.winners] * n_leaves + leaves[pairs.losers]
	weights = np.bincount(places, pairs.weights, n_leaves**2)

	return _symmetric(weights.reshape(n_leaves, n_leaves))


def between_sides(
	pairs: WeightedPairs, leaves: np.ndarray, n_leaves: int, codes: np.ndarray, n_questions: int
) -> np.ndarray:
	"""Weight of the pairs between each two leaves of each question, where those of yes are last."""
	upper, lower = pairs.by_place(-codes)
	places = (leaves[upper] * n_leaves + leaves[lower]) * (n_questions + 1)
	shape = (n_leaves, n_leaves, n_questions + 1)

	def below(rows: np.ndarray) -> np.ndarray:
		"""Weight of the pairs whose one of the ``rows`` answers no."""
		weights = np.bincount(places + codes[rows], pairs.weights, np.prod(shape))
		return np.cumsum(weights.reshape(shape), axis=2)

	no_upper, no_lower = below(upper), below(lower)
	sides = np.zeros((n_questions, 2, n_leaves, 2, n_leaves))
	sides[:, 0, :, 0] = np.moveaxis(no_upper[..., :-1], 2, 0)
	sides[:, 1, :, 0] = np.moveaxis((no_lower - no_upper)[..., :-1], 2, 0)
	sides[:, 1, :, 1] = np.moveaxis(no_lower[..., -1:] - no_lower[..., :-1], 2, 0)

	return _symmetric(sides.reshape(n_questions, 2 * n_leaves, 2 * n_leaves))


def joint_values(weights: np.ndarray, gradients: np.ndarray, l2: float) -> np.ndarray:
	"""Values that the ``gradients`` of the leaves and the ``weights`` between them lead to."""
	n_leaves = gradients.shape[-1]
	values = np.zeros(gradients.shape)
	if n_leaves == 1:
		return values

	matrices = _spread(weights) - CENTERING / n_leaves
	diagonal = np.arange(n_leaves)
	matrices[..., diagonal, diagonal] += l2 + CENTERING
	# Only the differences between the values matter, so that of the last leaf stays at 0.
	found = np.linalg.solve(matrices[..., :-1, :-1], gradients[..., :-1, np.newaxis])
	values[..., :-1] = found[..., 0]

	return values


def joint_scores(weights: np.ndarray, gradients: np.ndarray, l2: float) -> np.ndarray:
	"""Decrease of the loss that the values of the leaves are expected to lead to."""
	values = joint_values(weights, gradients, l2)
	values -= values.mean(axis=-1, keepdims=True)
	pulls = (_spread(weights) @ values[..., np.newaxis])[..., 0]

	return (values * (gradients - pulls / 2)).sum(axis=-1)


def _symmetric(weights: np.ndarray) -> np.ndarray:
	"""Weights in both directions, without those inside a leaf."""
	both = weights + np.swapaxes(weights, -1, -2)
	diagonal = np.arange(both.shape[-1])
	both[..., diagonal, diagonal] = 0

	return both


def _spread(weights: np.ndarray) -> np.ndarray:
	"""Matrices whose quadratic forms add up the weighted squares of the differences."""
	matrices = -weights
	diagonal = np.arange(weights.shape[-1])
	matrices[..., diagonal, diagonal] = weights.sum(axis=-1)

	return matrices
