"""Result of a minimization."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Minimum:
	"""Point where a minimization ended, and whether it met the tolerance there."""

	x: np.ndarray
	n_iter: int
	converged: bool
