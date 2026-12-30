"""Best question of each group by the scores that the rows or the pairs give."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from minisk.extra.catboost._columns.column import Column
from minisk.extra.catboost._tree_building.candidates import Block
from minisk.extra.catboost._tree_building.evidence import PairEvidence, RowEvidence
from minisk.extra.catboost._tree_building.monotone import Isotonic, direction
from minisk.extra.catboost._tree_building.noise import ScoreNoise
from minisk.extra.catboost._tree_building.pair_matrices import between_sides, joint_scores
from minisk.extra.catboost._tree_building.scores import JudgedSums, Sums, scores


class GroupBests(NamedTuple):
	"""Score without noise of the best question of each group, and its place in the group."""

	scores: np.ndarray
	questions: np.ndarray


@dataclass(frozen=True)
class QuestionScorer:
	"""Best question of each group for some rows."""

	kind: str
	# Direction in which predictions must follow each feature, or 0 if in none.
	directions: np.ndarray
	noise: ScoreNoise

	def bests(
		self,
		block: Block,
		evidences: list[RowEvidence],
		leaves: np.ndarray,
		n_leaves: int,
		path: list[Column],
	) -> GroupBests:
		"""Best question of each group of the ``block`` for the leaves that ``path`` led to."""
		found = np.empty((len(block), block.exists().shape[1]))
		directions = np.array([direction(column, self.directions) for column in block.columns])
		for way in np.unique(directions).tolist():
			groups = np.flatnonzero(directions == way)
			part = block.take(groups)
			isotonic = Isotonic(
				[
					(level + 1, direction(column, self.directions))
					for level, column in enumerate(path)
				]
				+ [(0, way)]
			)
			sums = [_sums(part, evidence, leaves, n_leaves) for evidence in evidences]
			found[groups, : part.exists().shape[1]] = scores(sums, self.kind, isotonic)

		return _group_bests(found, block, self.noise)

	def whole(self, evidence: RowEvidence) -> float:
		"""Score of the rows when nothing is asked of them."""
		sums = evidence.averaged.values.sum(axis=0)[np.newaxis, :, np.newaxis, np.newaxis]
		whole = Sums(sums[:, :-1], sums[:, -1:])

		return scores([JudgedSums(whole, whole, evidence.l2)], self.kind, Isotonic([])).item()


@dataclass(frozen=True)
class PairScorer:
	"""Best question of each group for losses whose leaves are given their values together."""

	l2: float
	noise: ScoreNoise

	def bests(
		self,
		block: Block,
		evidences: list[PairEvidence],
		leaves: np.ndarray,
		n_leaves: int,
		path: list[Column],
	) -> GroupBests:
		"""Best question of each group of the ``block`` for the ``leaves``."""
		exists = block.exists()
		found = np.zeros(exists.shape)
		for gradients, pairs in evidences:
			sums = block.sums(gradients, leaves, n_leaves).weights[:, 0]
			for group, n_questions in enumerate(exists.sum(axis=1).tolist()):
				codes = block.codes[:, group]
				weights = between_sides(pairs, leaves, n_leaves, codes, n_questions)
				# The sums alternate between the two answers in each leaf.
				sides = sums[:, group, :n_questions].reshape(n_leaves, 2, n_questions)
				inside = sides.transpose(2, 1, 0).reshape(n_questions, 2 * n_leaves)
				found[group, :n_questions] += joint_scores(weights, inside, self.l2)

		return _group_bests(found, block, self.noise)


def _group_bests(found: np.ndarray, block: Block, noise: ScoreNoise) -> GroupBests:
	noisy = np.where(block.exists(), noise.added(found), -np.inf)
	questions = np.argmax(noisy, axis=1)

	return GroupBests(found[np.arange(len(block)), questions], questions)


def _sums(block: Block, evidence: RowEvidence, leaves: np.ndarray, n_leaves: int) -> JudgedSums:
	averaged = block.sums(evidence.averaged, leaves, n_leaves)
	same = evidence.judged is evidence.averaged
	judged = averaged if same else block.sums(evidence.judged, leaves, n_leaves)

	return JudgedSums(averaged, judged, evidence.l2)
