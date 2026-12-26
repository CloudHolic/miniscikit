"""Targets of some rows, with the groups and the pairs that the rows are in."""

from dataclasses import dataclass, replace

import numpy as np

from minisk._ranking.groups import Groups
from minisk._ranking.pairs import WeightedPairs


@dataclass(frozen=True)
class TargetRows:
	"""Targets of some rows, with all that a loss or a metric reads next to them."""

	y: np.ndarray
	weights: np.ndarray
	groups: Groups | None = None
	pairs: WeightedPairs | None = None
	# Whether the weights were given for the groups, rather than for the samples.
	weighs_groups: bool = False
	# Samples of a group with the same number say the same.
	subgroups: np.ndarray | None = None
	# Places of the samples in the order in which they were given, if the loss reads it.
	given_places: np.ndarray | None = None
	# Random numbers that the loss drew for each sample.
	noise: np.ndarray | None = None

	def __len__(self) -> int:
		return len(self.y)

	def rows(self, chosen: np.ndarray | slice) -> TargetRows:
		"""Targets at the ``chosen`` positions with all that belongs to them."""
		groups = None if self.groups is None else self.groups.rows(chosen)
		pairs = None if self.pairs is None else self.pairs.rows(chosen, len(self))

		subgroups, given_places, noise = (
			None if values is None else values[chosen]
			for values in (self.subgroups, self.given_places, self.noise)
		)

		return TargetRows(
			self.y[chosen],
			self.weights[chosen],
			groups,
			pairs,
			self.weighs_groups,
			subgroups,
			given_places,
			noise,
		)

	def unweighted(self) -> TargetRows:
		"""The same targets, all of which count alike."""
		pairs = self.pairs
		if pairs is not None:
			pairs = replace(pairs, weights=np.ones(len(pairs)))

		return replace(self, weights=np.ones(len(self)), pairs=pairs)


@dataclass(frozen=True)
class GroupData:
	"""What is known of the groups of the samples."""

	groups: Groups | None = None
	pairs: WeightedPairs | None = None
	# Weight of the group of each sample.
	weights: np.ndarray | None = None
	subgroups: np.ndarray | None = None


def groups_of(targets: TargetRows) -> Groups:
	"""Groups of the ``targets``, which must have them."""
	if targets.groups is None:
		raise ValueError("Groupwise loss/metrics require nontrivial groups")

	return targets.groups


def pairs_of(targets: TargetRows) -> WeightedPairs:
	"""Pairs of the ``targets``, which must have them."""
	if targets.pairs is None:
		raise ValueError("Pairwise loss/metrics require pairs")

	return targets.pairs


def noise_of(targets: TargetRows) -> np.ndarray:
	"""Random numbers of the ``targets``, which must have been drawn."""
	if targets.noise is None:
		raise ValueError("The loss has not drawn its random numbers")

	return targets.noise
