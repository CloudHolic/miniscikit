"""How much a measure of the ranking changes when the rows of a pair swap places."""

import numpy as np

from minisk._ranking.gains import discounts
from minisk._ranking.groups import Groups
from minisk._ranking.pairs import Pairs


def gain_changes(pairs: Pairs, gains: np.ndarray, places: np.ndarray) -> np.ndarray:
	"""Change of the discounted cumulative gain of the group with each swap."""
	return np.abs(pairs.gaps(gains) * pairs.gaps(discounts(places)))


def precision_changes(
	groups: Groups, pairs: Pairs, relevant: np.ndarray, order: np.ndarray
) -> np.ndarray:
	"""Change of the average precision of the group with each swap."""
	places = groups.places(order)
	shares = relevant / (places + 1)
	counts, sums = groups.running_sums(relevant, order), groups.running_sums(shares, order)

	loses_ahead = pairs.gaps(places) > 0
	upper = np.where(loses_ahead, pairs.losers, pairs.winners)
	lower = np.where(loses_ahead, pairs.winners, pairs.losers)

	# The precision at the relevant row of the pair moves, and each relevant row between the
	# two has one relevant row more or fewer before it.
	moved = (counts[upper] + loses_ahead) / (places[upper] + 1)
	moved -= counts[lower] / (places[lower] + 1)
	between = sums[lower] - shares[lower] - sums[upper]

	return np.abs(moved + between) / groups.sums(relevant)[groups.codes[pairs.winners]]
