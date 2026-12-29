"""Layout that pulls the ends of edges together and pushes other samples apart."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from minisk.extra.umap._graph import Edges

# Parts of an epoch, after each of which the points move. With all the edges at once, those
# of a sample with many of them would move it too far.
N_PARTS = 16
# Largest move of a point in one dimension by one edge at a learning rate of 1.
MAX_PULL = 4.0


@dataclass(frozen=True)
class Forces:
	"""How strongly points move, where edges have the weight 1 / (1 + a d^(2b)) at distance d."""

	a: float
	b: float
	learning_rate: float
	repulsion: float
	negative_rate: int


def train(
	points: np.ndarray,
	edges: Edges,
	forces: Forces,
	*,
	epochs: Sequence[int],
	rng: np.random.Generator,
	fixed: np.ndarray | None = None,
) -> list[np.ndarray]:
	"""Points after each number of ``epochs``, drawn to each other or to ``fixed`` ones."""
	points = points.astype(np.float32)
	others = points if fixed is None else fixed.astype(np.float32)
	n_epochs = max(epochs)
	periods = edges.weights.max(initial=0) / edges.weights
	upcoming = periods.copy()
	layouts = {}

	for epoch in range(n_epochs):
		if epoch in epochs:
			layouts[epoch] = points.copy()

		due = np.flatnonzero(upcoming <= epoch)
		upcoming[due] += periods[due]
		rate = forces.learning_rate * (1 - (epoch - 1) / n_epochs)

		for part in np.array_split(rng.permutation(due), N_PARTS):
			rows, columns = edges.rows[part], edges.columns[part]
			sources = np.repeat(rows, forces.negative_rate)
			pushers = rng.integers(len(others), size=len(sources))

			pulls = _pulls(points[rows] - others[columns], forces)
			pushes = forces.repulsion * _pushes(points[sources] - others[pushers], forces)
			places, moves = [rows, sources], [pulls, np.clip(pushes, -MAX_PULL, MAX_PULL)]
			if fixed is None:
				places.append(columns)
				moves.append(-pulls)
			_move(points, np.concatenate(places), rate * np.concatenate(moves))

	layouts[n_epochs] = points

	return [layouts[epoch] for epoch in epochs]


def _pulls(differences: np.ndarray, forces: Forces) -> np.ndarray:
	"""Moves up the logarithm of the weight of each edge."""
	a, b = forces.a, forces.b
	squares = np.vecdot(differences, differences)
	with np.errstate(divide="ignore", over="ignore"):
		factors = -2 * b / (squares + squares ** (1 - b) / a)

	return np.clip(_scaled(differences, factors), -MAX_PULL, MAX_PULL)


def _pushes(differences: np.ndarray, forces: Forces) -> np.ndarray:
	"""Moves up the logarithm of 1 less the weight between each pair."""
	a, b = forces.a, forces.b
	squares = np.vecdot(differences, differences)
	with np.errstate(over="ignore"):
		factors = 2 * b / ((1e-3 + squares) * (1 + a * squares**b))

	return _scaled(differences, factors)


def _scaled(differences: np.ndarray, factors: np.ndarray) -> np.ndarray:
	# Points at the same place have no direction to move in, however large the factor.
	return np.where(np.isfinite(factors), factors, 0)[:, np.newaxis] * differences


def _move(points: np.ndarray, places: np.ndarray, moves: np.ndarray) -> None:
	for dimension in range(points.shape[1]):
		total = np.bincount(places, moves[:, dimension], minlength=len(points))
		points[:, dimension] += total.astype(points.dtype)
