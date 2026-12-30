"""Two interleaving half circles."""

import numpy as np

from minisk._core.inputs import as_integer, as_real, as_whole_numbers
from minisk._core.random import Seed, as_generator


def make_moons(
	n_samples: int | tuple[int, int] = 100,
	*,
	shuffle: bool = True,
	noise: float | None = None,
	random_state: Seed = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Samples on 2 interleaving half circles, with their moon labels."""
	rng = as_generator(random_state)

	if np.ndim(n_samples) == 0:
		total = as_integer("n_samples", n_samples, low=1)
		sizes = [total // 2, total - total // 2]
	else:
		sizes = as_whole_numbers("n_samples", n_samples, low=0).astype(np.intp).tolist()
		if len(sizes) != 2:
			raise ValueError(f"n_samples must have the sizes of 2 moons, got {len(sizes)}")

	upper, lower = (np.linspace(0, np.pi, size) for size in sizes)
	x = np.append(np.cos(upper), 1 - np.cos(lower))
	y = np.append(np.sin(upper), 0.5 - np.sin(lower))
	samples, labels = np.column_stack([x, y]), np.repeat([0, 1], [len(upper), len(lower)])

	if shuffle:
		order = rng.permutation(len(samples))
		samples, labels = samples[order], labels[order]
	if noise is not None:
		scale = as_real("noise", noise, low=0)
		samples += rng.normal(scale=scale, size=samples.shape)

	return samples, labels
