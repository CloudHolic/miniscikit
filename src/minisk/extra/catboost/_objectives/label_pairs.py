"""Pairs of the samples of a group that their labels tell apart."""

from dataclasses import replace

import numpy as np

from minisk._ranking.groups import Groups
from minisk._ranking.pairs import WeightedPairs, top_pairs
from minisk.extra.catboost._settings.descriptions import Description
from minisk.extra.catboost._target_rows import TargetRows


def with_pairs(targets: TargetRows, limit: float, rng: np.random.Generator) -> TargetRows:
	"""The ``targets`` with their pairs, or at most ``limit`` of each group by their labels."""
	if targets.groups is None:
		raise ValueError("Cannot generate pairs for data without groups")
	check_group_weights(targets, targets.groups)
	if targets.pairs is not None:
		return targets

	return replace(targets, pairs=_label_pairs(targets.groups, targets, limit, rng))


def max_pairs_of(description: Description) -> float:
	"""Largest number of pairs of each group in the ``description`` of a loss or metric."""
	if "max_pairs" not in description.options:
		return np.inf

	return description.integer("max_pairs", 1, low=1)


def check_group_weights(targets: TargetRows, groups: Groups) -> None:
	"""Raise an error if the samples of a group do not all have the same weight."""
	if groups.varying(targets.weights).any():
		raise ValueError(
			"Pairwise losses don't support object weights, which differ inside a group"
		)


def _label_pairs(
	groups: Groups, targets: TargetRows, limit: float, rng: np.random.Generator
) -> WeightedPairs:
	"""Pairs of samples of a group with different labels, at most ``limit`` random ones of each."""
	labels = targets.y[:, 0]
	pairs = top_pairs(groups, labels, groups.order(labels), np.inf)
	winners, losers = pairs.winners, pairs.losers
	if np.isfinite(limit):
		codes = groups.codes[winners]
		order = np.lexsort((rng.random(len(codes)), codes))
		counts = np.bincount(codes)
		places = np.arange(len(codes)) - np.repeat(np.cumsum(counts) - counts, counts)
		kept = np.sort(order[places < limit])
		winners, losers = winners[kept], losers[kept]

	return WeightedPairs(winners, losers, targets.weights[winners])
