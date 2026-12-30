"""Scores of the questions that a tree may ask."""

from typing import NamedTuple

import numpy as np

from minisk.extra.catboost._tree_building.monotone import Isotonic


class Sums(NamedTuple):
	"""Sums by the parts that a question makes, output, column and question of the column."""

	gradients: np.ndarray
	weights: np.ndarray


class JudgedSums(NamedTuple):
	"""Sums that give the averages of the parts, and those by which the averages are judged."""

	averaged: Sums
	judged: Sums
	l2: float


def scores(sums: list[JudgedSums], kind: str, isotonic: Isotonic) -> np.ndarray:
	"""Agreement of the gradients with their averages in the parts that each question makes."""
	numerators = np.zeros(sums[0].averaged.gradients.shape[2:])
	squares = np.zeros(numerators.shape)
	for averaged, judged, l2 in sums:
		scales = averaged.weights + l2
		averages = np.divide(
			averaged.gradients,
			scales,
			out=np.zeros(averaged.gradients.shape),
			where=averaged.weights > 0,
		)
		averages = isotonic.fit(averages, np.broadcast_to(scales, averages.shape))
		_add(averages * judged.gradients, numerators)
		if kind != "L2":
			_add(averages**2 * judged.weights, squares)

	if kind == "L2":
		return numerators

	lengths = np.sqrt(squares)

	return np.divide(numerators, lengths, out=np.zeros(numerators.shape), where=lengths > 0)


def _add(terms: np.ndarray, total: np.ndarray) -> None:
	"""Add up the parts and their outputs, in this order as it settles near ties."""
	for part in terms.reshape(-1, *total.shape):
		total += part
