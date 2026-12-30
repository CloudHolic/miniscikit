"""Measures of a ranking that losses move toward, with the options that define them."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minisk._ranking.gains import Discount, discounts, exponential_gains, ideal_gains, reciprocals
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import Pairs
from minisk._ranking.swaps import gain_changes, precision_changes, stopping_changes
from minisk.extra.catboost._settings.descriptions import Description


def _same(labels: np.ndarray) -> np.ndarray:
	return labels


GAINS = {"Base": _same, "Exp": exponential_gains}
DISCOUNTS = {"LogPosition": discounts, "Position": reciprocals}
# Measures that only tell whether a label is positive, and those that take it as a chance.
BY_RELEVANCE = ("MRR", "MAP")
BY_CHANCE = ("ERR", "PFound")


@dataclass(frozen=True)
class GainRule:
	"""Gain of each label and part of it that counts at each of the first places."""

	top: float
	gains: Callable[[np.ndarray], np.ndarray]
	discount: Discount

	def shares(self, places: np.ndarray) -> np.ndarray:
		"""Part of the gain that counts at each of the ``places``, none past the first ones."""
		return np.where(places < self.top, self.discount(places), 0.0)

	def ideal(self, groups: Groups, gains: np.ndarray) -> np.ndarray:
		"""Largest sum of discounted ``gains`` that an order of each group can have."""
		return ideal_gains(groups, gains, self.top, self.discount)


def gain_rule(
	description: Description, *, prefix: str = "", denominator: str = "LogPosition"
) -> GainRule:
	"""Rule in the options of a loss or metric, whose names may start with a ``prefix``."""
	return GainRule(
		description.limit("top"),
		GAINS[description.choice(f"{prefix}type", "Base", GAINS)],
		DISCOUNTS[description.choice(f"{prefix}denominator", denominator, DISCOUNTS)],
	)


@dataclass(frozen=True)
class SwapMeasure:
	"""Measure whose changes when two samples swap places are the weights of their pairs."""

	name: str
	rule: GainRule
	# Whether gains past the first places are taken as 0, rather than to go on falling.
	cuts: bool

	def check(self, y: np.ndarray) -> None:
		"""Raise an error if the measure has no meaning for some of the targets."""
		if self.name in BY_CHANCE:
			check_chances(self.name, y)

	def labels(self, y: np.ndarray) -> np.ndarray:
		"""What the measure tells apart in the labels."""
		return (y > 0).astype(np.float64) if self.name in BY_RELEVANCE else y

	def changes(
		self, groups: Groups, pairs: Pairs, labels: np.ndarray, order: np.ndarray
	) -> np.ndarray:
		"""Change with the swap of each pair in the ``order``, given what ``labels`` returned."""
		if self.name == "MAP":
			return precision_changes(groups, pairs, labels, order)
		if self.name != "NDCG" and self.name != "DCG":
			return stopping_changes(groups, pairs, labels, order)

		gains, places = self.rule.gains(labels), groups.places(order)
		shares = self.rule.shares(places) if self.cuts else self.rule.discount(places)
		changes = gain_changes(pairs, gains, shares)
		if self.name == "DCG":
			return changes

		ideal = self.rule.ideal(groups, gains)[groups.codes[pairs.winners]]

		return np.divide(changes, ideal, out=np.zeros(len(pairs)), where=ideal > 0)


def check_chances(name: str, y: np.ndarray) -> None:
	"""Raise an error if a target of the loss or metric of this ``name`` is not a chance."""
	if ((y < 0) | (y > 1)).any():
		raise ValueError(f"Targets of {name} must be in the segment [0, 1]")
