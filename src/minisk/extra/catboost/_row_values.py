"""Values that the rows of a segment take from the leaves of the rows before them."""

import numpy as np

from minisk.extra.catboost._leaf_estimation import (
	LeafRule,
	LeafSamples,
	Slopes,
	descended,
	leaf_slopes,
	row_slopes,
	solved,
)
from minisk.extra.catboost._objectives import Objective


def row_values(
	objective: Objective,
	body: LeafSamples,
	tail: LeafSamples,
	rule: LeafRule,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Value of each row, where one of the ``tail`` sees the ``body`` and the tail up to it."""
	n_body = len(body.targets)

	def step(values: np.ndarray) -> np.ndarray:
		drawn = objective.drawn(tail.targets, tail.raw, rng)
		slopes = row_slopes(objective, drawn, tail.raw + values[n_body:], rule)
		raw = body.raw + values[:n_body]
		if rule.method == "Exact":
			found = objective.exact_leaves(body.targets, raw, body.leaves, body.n_leaves)
			# What the body was solved for has no sums that the tail could go on with.
			before = Slopes(*(np.zeros((body.n_leaves, *part.shape[1:])) for part in slopes))
		else:
			own = row_slopes(objective, objective.drawn(body.targets, body.raw, rng), raw, rule)
			before = leaf_slopes(own, body, rule, rng)
			found = solved(before, body.l2, rule)[0]

		running = Slopes(
			*(
				start[tail.leaves] + _running_sums(part, tail.leaves)
				for start, part in zip(before, slopes, strict=True)
			)
		)

		return np.concatenate([found[body.leaves], solved(running, tail.l2, rule)[0]])

	def total(values: np.ndarray) -> float:
		return objective.total(body.targets, body.raw + values[:n_body])

	return descended(np.zeros((n_body + len(tail.targets), objective.n_outputs)), step, total, rule)


def _running_sums(statistics: np.ndarray, leaves: np.ndarray) -> np.ndarray:
	"""Sum for each row over the rows of its leaf up to itself."""
	order = np.argsort(leaves, kind="stable")
	grouped = statistics[order]
	sums = np.cumsum(grouped, axis=0)
	starts = np.searchsorted(leaves[order], leaves[order])
	running = np.empty(sums.shape)
	running[order] = sums - sums[starts] + grouped[starts]

	return running
