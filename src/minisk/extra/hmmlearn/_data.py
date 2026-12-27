"""Sequences stored one after another in the rows of a matrix."""

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.inputs import as_whole_numbers


def sequences_of(lengths: ArrayLike | None, n_samples: int) -> list[slice]:
	"""Rows of each sequence, or of a single one if there are no lengths."""
	if lengths is None:
		return [slice(0, n_samples)]

	sizes = as_whole_numbers("lengths", lengths, low=1).astype(np.int64)
	if sizes.sum() != n_samples:
		raise ValueError(f"lengths add up to {sizes.sum()}, but X has {n_samples} samples")
	ends = np.cumsum(sizes)

	return [slice(end - size, end) for size, end in zip(sizes.tolist(), ends.tolist(), strict=True)]
