"""Growth of a tree with one question for every leaf of a level."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from minisk._trees.structure import Tree


@dataclass(frozen=True)
class Question:
	"""Question ``x[feature] > threshold`` asked of every leaf, and the rows that answer yes."""

	feature: int
	threshold: float
	missing_go_to_left: bool
	goes_right: np.ndarray


class LevelSearch(Protocol):
	"""Finder of the best question for all the leaves of a level at once."""

	def best(self, leaves: np.ndarray, questions: list[Question]) -> Question | None:
		"""Best question for the leaves that ``questions`` led to, given for each row, if any."""
		...


def grow_oblivious(search: LevelSearch, n_rows: int, max_depth: int) -> Tree:
	"""Tree with one question for each level, whose leaves have a bit for each answer."""
	questions: list[Question] = []
	leaves = np.zeros(n_rows, dtype=np.int64)

	while len(questions) < max_depth:
		question = search.best(leaves, questions)
		if question is None:
			break

		questions.append(question)
		leaves = leaves | question.goes_right.astype(np.int64) << (len(questions) - 1)

		# A question that no longer tells rows apart leaves the tree and ends its growth.
		redundant = _redundant(leaves, len(questions))
		if redundant is not None:
			del questions[redundant]
			break

	return _as_oblivious_tree(questions)


def _redundant(leaves: np.ndarray, depth: int) -> int | None:
	"""First question whose two answers never both occur among rows alike in all the others."""
	occupied = np.bincount(leaves, minlength=1 << depth) > 0
	numbers = np.arange(1 << depth)
	for index in range(depth):
		if not (occupied & occupied[numbers ^ (1 << index)]).any():
			return index

	return None


def _as_oblivious_tree(questions: list[Question]) -> Tree:
	"""Tree that asks the last question first, so that its leaves stand in their order."""
	n_leaves = 1 << len(questions)
	nodes = np.arange(n_leaves - 1)
	asked = [
		question for level, question in enumerate(reversed(questions)) for _ in range(1 << level)
	]

	return Tree(
		[*(2 * nodes + 1), *([-1] * n_leaves)],
		[*(2 * nodes + 2), *([-1] * n_leaves)],
		[*(question.feature for question in asked), *([-2] * n_leaves)],
		[*(question.threshold for question in asked), *([-2.0] * n_leaves)],
		np.zeros((2 * n_leaves - 1, 1, 1)),
		missing_go_to_left=[
			*(question.missing_go_to_left for question in asked),
			*([False] * n_leaves),
		],
	)
