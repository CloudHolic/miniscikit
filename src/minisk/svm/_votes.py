"""Decisions between two classes at a time, joined into one for all classes."""

import numpy as np


def pair_coefficients(dual: np.ndarray, n_support: np.ndarray) -> np.ndarray:
	"""Coefficients of all support vectors in the decision of each pair of classes."""
	n_classes = len(n_support)
	owners = np.repeat(np.arange(n_classes), n_support)
	firsts, seconds = np.triu_indices(n_classes, 1)

	return np.stack(
		[
			np.where(owners == i, dual[j - 1], 0) + np.where(owners == j, dual[i], 0)
			for i, j in zip(firsts, seconds, strict=True)
		]
	)


def count_votes(decisions: np.ndarray, n_classes: int) -> np.ndarray:
	"""Number of pairs that each class wins, which the first of the pair does if positive."""
	firsts, seconds = np.triu_indices(n_classes, 1)
	votes = np.zeros((len(decisions), n_classes))
	for column, i, j in zip(decisions.T, firsts, seconds, strict=True):
		votes[:, i] += column > 0
		votes[:, j] += column <= 0

	return votes


def class_scores(decisions: np.ndarray, n_classes: int) -> np.ndarray:
	"""Votes of each class, with the sums of its decisions to break ties."""
	firsts, seconds = np.triu_indices(n_classes, 1)
	sums = np.zeros((len(decisions), n_classes))
	for column, i, j in zip(decisions.T, firsts, seconds, strict=True):
		sums[:, i] += column
		sums[:, j] -= column

	# Dividing leaves the sums less than the half of a vote.
	return count_votes(decisions, n_classes) + sums / (3 * (np.abs(sums) + 1))
