"""Two interleaving half circles."""

import numpy as np

from minisk._core.parameters import check_at_least
from minisk._core.random import Seed, as_generator


def make_moons(
	n_samples: int | tuple[int, int] = 100,
	*,
	shuffle: bool = True,
	noise: float | None = None,
	random_state: Seed = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Place samples on 2 interleaving half circles, returning them with their moon labels."""
	rng = as_generator(random_state)

	if isinstance(n_samples, int | np.integer):
		check_at_least(1, n_samples=n_samples)
		sizes = [n_samples // 2, n_samples - n_samples // 2]
	else:
		sizes = list(n_samples)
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
		check_at_least(0, noise=noise)
		samples += rng.normal(scale=noise, size=samples.shape)

	return samples, labels
