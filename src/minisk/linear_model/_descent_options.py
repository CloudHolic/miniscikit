"""Options of coordinate descent."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_shaped
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator

type Selection = Literal["cyclic", "random"]


def gram_matrix(precompute: bool | Literal["auto"] | ArrayLike, x: np.ndarray) -> np.ndarray | None:
	"""Products of the features, computed or given, or None to work on the samples."""
	if isinstance(precompute, str):
		check_choice("precompute", precompute, ("auto",))
		precompute = x.shape[0] > x.shape[1]
	if isinstance(precompute, bool | np.bool):
		return x.T @ x if precompute else None

	n_features = x.shape[1]
	gram = as_shaped("precompute", precompute, (n_features, n_features), x.dtype)
	expected = x.T @ x.sum(axis=1)
	tolerance = np.sqrt(np.finfo(x.dtype).eps) * float(np.abs(gram).sum(axis=1).max())
	if np.abs(gram.sum(axis=1) - expected).max() > tolerance:
		raise ValueError("The Gram matrix given by precompute is not the one of x")

	return gram


def order_generator(selection: Selection, random_state: Seed) -> np.random.Generator | None:
	"""Generator of the order of the features, or None to go through them in turn."""
	check_choice("selection", selection, ("cyclic", "random"))
	rng = as_generator(random_state)

	return rng if selection == "random" else None
