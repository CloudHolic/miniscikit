"""How much a measure of the ranking changes when the rows of a pair swap places."""

import numpy as np

from minisk._ranking.cascades import Cascade
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import Pairs


def gain_changes(pairs: Pairs, gains: np.ndarray, shares: np.ndarray) -> np.ndarray:
	"""Change of the sum of the ``gains``, of which the place of each row lets a share count."""
	return np.abs(pairs.gaps(gains) * pairs.gaps(shares))


def precision_changes(
	groups: Groups, pairs: Pairs, relevant: np.ndarray, order: np.ndarray
) -> np.ndarray:
	"""Change of the average precision of the group with each swap."""
	places = groups.places(order)
	shares = relevant / (places + 1)
	counts = groups.running_sums(relevant, order)
	upper, lower = pairs.by_place(places)

	# The precision at the relevant row of the pair moves, and each relevant row between the
	# two has one relevant row more or fewer before it.
	moved = (counts[upper] + (upper == pairs.losers)) / (places[upper] + 1)
	moved -= counts[lower] / (places[lower] + 1)
	between = groups.sums_between(shares, order, upper, lower)

	return np.abs(moved + between) / groups.sums(relevant)[groups.codes[pairs.winners]]


def stopping_changes(
	groups: Groups, pairs: Pairs, chances: np.ndarray, order: np.ndarray
) -> np.ndarray:
	"""Change with each swap of the expected reciprocal of the place where a reader stops."""
	places = groups.places(order)
	upper, lower = pairs.by_place(places)
	cascade, shares = Cascade(groups, 1 - chances, order), 1 / (places + 1)

	changes = cascade.reaches[upper] * shares[upper]
	changes -= cascade.between(chances * shares, upper, lower)
	changes -= cascade.without(upper, lower) * shares[lower]

	return np.abs(pairs.gaps(chances) * changes)
