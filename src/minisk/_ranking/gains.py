"""Measures of how well each group is ranked."""

from collections.abc import Callable

import numpy as np

from minisk._ranking.groups import Groups

type Discount = Callable[[np.ndarray], np.ndarray]


def exponential_gains(labels: np.ndarray) -> np.ndarray:
	"""Gain of each relevance degree, which doubles with each degree."""
	return np.exp2(labels) - 1


def discounts(places: np.ndarray) -> np.ndarray:
	"""Part of the gain that counts at each of the ``places``."""
	return 1 / np.log2(places + 2)


def reciprocals(places: np.ndarray) -> np.ndarray:
	"""Part of the gain that counts at each of the ``places``, which falls faster."""
	return 1 / (places + 1)


def discounted_gains(
	groups: Groups,
	gains: np.ndarray,
	places: np.ndarray,
	top: float,
	discount: Discount = discounts,
) -> np.ndarray:
	"""Discounted cumulative gain of the first ``top`` rows of each group."""
	return groups.sums(np.where(places < top, gains * discount(places), 0.0))


def ideal_gains(
	groups: Groups, gains: np.ndarray, top: float, discount: Discount = discounts
) -> np.ndarray:
	"""Largest discounted cumulative gain that an order of each group can have."""
	return discounted_gains(groups, gains, groups.places(groups.order(gains)), top, discount)


def average_precisions(
	groups: Groups, relevant: np.ndarray, order: np.ndarray, top: float
) -> np.ndarray:
	"""Mean precision at the relevant rows among the first ``top``, 0 in groups with none."""
	places = groups.places(order)
	precisions = groups.running_sums(relevant, order) / (places + 1)
	totals = groups.sums(np.where(places < top, relevant * precisions, 0.0))
	counts = np.minimum(groups.sums(relevant), top)

	return np.divide(totals, counts, out=np.zeros(len(groups)), where=counts > 0)
