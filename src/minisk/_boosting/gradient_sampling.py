"""Chances of drawing each row in proportion to the size of its gradient."""

import numpy as np


def capped_chances(scores: np.ndarray, expected: float) -> np.ndarray:
	"""Chances in proportion to ``scores``, capped at 1, that draw ``expected`` rows on average."""
	positive = scores > 0
	ordered = np.sort(scores[positive])[::-1]
	remaining = np.cumsum(ordered[::-1])[::-1]

	# The factor for each number of capped rows, of which the first that caps no other row holds.
	factors = (expected - np.arange(len(ordered))) / remaining
	holding = np.flatnonzero(factors * ordered <= 1)
	factor = factors[holding[0]] if len(holding) else np.inf

	chances = np.zeros(len(scores))
	chances[positive] = np.minimum(1.0, factor * scores[positive])

	return chances
