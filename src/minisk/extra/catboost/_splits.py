"""Search for the best question of a tree with the scores of the gradients."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from minisk._trees.growth import FeatureBests, NodeSummary, Question, Split
from minisk._trees.monotonic import Bounds
from minisk.extra.catboost._candidates import Block, QuestionPool
from minisk.extra.catboost._columns import Column, ModelColumns
from minisk.extra.catboost._evidence import RowEvidence, TreeEvidence
from minisk.extra.catboost._monotone import Isotonic, direction
from minisk.extra.catboost._noise import ScoreNoise
from minisk.extra.catboost._penalties import Selection
from minisk.extra.catboost._scores import Evidence, Sums, scores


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

		noisy = np.where(block.exists(), self.noise.added(found), -np.inf)
		questions = np.argmax(noisy, axis=1)

		return GroupBests(found[np.arange(len(block)), questions], questions)

	def whole(self, evidence: RowEvidence) -> float:
		"""Score of the rows when nothing is asked of them."""
		sums = evidence.averaged.values.sum(axis=0)[np.newaxis, :, np.newaxis, np.newaxis]
		whole = Sums(sums[:, :-1], sums[:, -1:])

		return scores([Evidence(whole, whole, evidence.l2)], self.kind, Isotonic([])).item()


class SymmetricSearch:
	"""Search for one question for all the leaves of a level."""

	def __init__(
		self,
		pool: QuestionPool,
		evidence: TreeEvidence,
		scorer: QuestionScorer,
		selection: Selection,
		columns: ModelColumns,
	) -> None:
		self.pool = pool
		self.evidence = evidence
		self.scorer = scorer
		self.selection = selection
		self.columns = columns
		self._previous = 0.0

	def best(self, leaves: np.ndarray, questions: list[Question]) -> Question | None:
		"""Best question for the leaves that ``questions`` led to, given for each row, if any."""
		level = len(questions)
		evidences = self.evidence.at(level)
		path = [(self.columns.columns[asked.feature], asked.threshold) for asked in questions]
		blocks = self.pool.drawn(path)
		if not evidences or not blocks:
			return None

		asked = [column for column, _ in path]
		found = [self.scorer.bests(block, evidences, leaves, 1 << level, asked) for block in blocks]
		columns = [column for block in blocks for column in block.columns]
		every_row = np.arange(len(leaves))
		values = self.scorer.noise.added(np.concatenate([bests.scores for bests in found]))
		values = self.selection.penalized(values, columns, every_row)
		best = self.selection.best(values - self._previous, columns)

		self._previous = float(values[best])
		self.selection.use(columns[best], every_row)
		block, group = located(blocks, best)
		question = int(np.concatenate([bests.questions for bests in found])[best])
		column, threshold = block.questions[group][question]

		return Question(
			self.columns.number(column),
			threshold,
			column.missing_go_to_left,
			block.goes_right(group, question),
		)


@dataclass(frozen=True)
class NodeDepth(Bounds):
	"""Condition of a node that is only its depth."""

	depth: int = 0


class NodeSearch:
	"""Search for the best question of each group for the rows of one node."""

	def __init__(
		self,
		blocks: list[Block],
		evidence: TreeEvidence,
		scorer: QuestionScorer,
		columns: ModelColumns,
	) -> None:
		self.blocks = blocks
		self.evidence = evidence
		self.scorer = scorer
		self.columns = columns
		self.n_groups = sum(len(block) for block in blocks)

	def root(self) -> NodeDepth:
		"""Condition of the root."""
		return NodeDepth()

	def summary(self, rows: np.ndarray, bounds: Bounds) -> NodeSummary:
		"""Score of the node holding ``rows`` with their number."""
		evidence = self.evidence.within(node_depth(bounds), rows)
		score = self.scorer.whole(evidence)
		weight = float(evidence.averaged.values[:, -1].sum())

		return NodeSummary(np.zeros((1, 1)), 0.0, score, weight, len(rows))

	def varying(self, rows: np.ndarray) -> np.ndarray:
		"""Every group, as even those with questions that all rows answer alike may be chosen."""
		return np.ones(self.n_groups, dtype=bool)

	def bests(self, rows: np.ndarray, features: np.ndarray, bounds: Bounds) -> FeatureBests:
		"""Best question of each of the groups numbered ``features``."""
		evidence = self.evidence.within(node_depth(bounds), rows)
		nowhere = np.zeros(len(self.blocks[0].codes), dtype=np.intp)
		values, questions = np.empty(len(features)), np.empty(len(features), dtype=np.intp)
		start = 0
		for block in self.blocks:
			inside = (features >= start) & (features < start + len(block))
			if inside.any():
				part = block.take(features[inside] - start)
				bests = self.scorer.bests(part, [evidence], nowhere, 1, [])
				values[inside], questions[inside] = bests.scores, bests.questions
			start += len(block)

		def make(position: int) -> Split:
			block, group = located(self.blocks, int(features[position]))
			question = int(questions[position])
			column, threshold = block.questions[group][question]
			goes_right = block.goes_right(group, question)[rows]
			below = NodeDepth(depth=node_depth(bounds) + 1)

			return Split(
				self.columns.number(column),
				threshold,
				column.missing_go_to_left,
				rows[~goes_right],
				rows[goes_right],
				(below, below),
				float(values[position]),
			)

		return FeatureBests(features, self.scorer.noise.added(values), make)


def located(blocks: list[Block], position: int) -> tuple[Block, int]:
	"""Block that holds the group at ``position`` of all the groups, and its place in it."""
	for block in blocks:
		if position < len(block):
			return block, position
		position -= len(block)

	raise IndexError(f"There is no group at position {position}")


def node_depth(bounds: Bounds) -> int:
	"""Depth of the node with this condition."""
	return bounds.depth if isinstance(bounds, NodeDepth) else 0


def _sums(block: Block, evidence: RowEvidence, leaves: np.ndarray, n_leaves: int) -> Evidence:
	averaged = block.sums(evidence.averaged, leaves, n_leaves)
	same = evidence.judged is evidence.averaged
	judged = averaged if same else block.sums(evidence.judged, leaves, n_leaves)

	return Evidence(averaged, judged, evidence.l2)
