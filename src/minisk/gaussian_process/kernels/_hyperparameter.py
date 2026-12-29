"""Description of the values of a kernel that fitting may change."""

from typing import Literal, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

type Bounds = ArrayLike | Literal["fixed"]

DEFAULT_BOUNDS = (1e-5, 1e5)


class _Fields(NamedTuple):
	name: str
	value_type: str
	bounds: np.ndarray | Literal["fixed"]
	n_elements: int
	fixed: bool


class Hyperparameter(_Fields):
	"""Name, bounds and number of elements of a value that fitting may change."""

	__slots__ = ()

	def __new__(
		cls,
		name: str,
		value_type: str,
		bounds: Bounds,
		n_elements: int = 1,
		fixed: bool | None = None,
	) -> Self:
		"""Check the bounds and repeat a single pair for every element."""
		if isinstance(bounds, str):
			if bounds != "fixed":
				raise ValueError(f'The bounds of {name} must be pairs or "fixed", got {bounds!r}')
			return super().__new__(cls, name, value_type, "fixed", n_elements, fixed is not False)

		pairs = _as_pairs(name, bounds, n_elements)

		return super().__new__(cls, name, value_type, pairs, n_elements, bool(fixed))

	def __eq__(self, other: object) -> bool:
		return isinstance(other, Hyperparameter) and all(
			np.array_equal(mine, theirs) for mine, theirs in zip(self, other, strict=True)
		)

	# Tuples compare their elements on their own, which fails for arrays.
	def __ne__(self, other: object) -> bool:
		return not self == other

	__hash__ = None


def _as_pairs(name: str, bounds: ArrayLike, n_elements: int) -> np.ndarray:
	pairs = np.atleast_2d(np.asarray(bounds, dtype=np.float64))
	if pairs.shape not in {(1, 2), (n_elements, 2)}:
		raise ValueError(
			f"The bounds of {name} must be one pair or {n_elements}, got shape {pairs.shape}"
		)

	low, high = pairs.T
	if not ((low >= 0) & (low <= high) & np.isfinite(low)).all():
		raise ValueError(f"The bounds of {name} must be 0 <= low <= high, got {bounds}")

	return np.repeat(pairs, n_elements, axis=0) if len(pairs) < n_elements else pairs
