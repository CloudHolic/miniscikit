"""Random number generation."""

import numpy as np

type Seed = int | np.integer | np.random.RandomState | None

MAX_SEED = np.iinfo(np.int32).max


def as_generator(random_state: Seed) -> np.random.Generator:
	"""The generator that a ``random_state`` argument stands for."""
	if isinstance(random_state, int | np.integer):
		return np.random.default_rng(int(random_state))
	if random_state is not None and not isinstance(random_state, np.random.RandomState):
		raise ValueError(f"random_state must be an integer, RandomState or None: {random_state!r}")

	source = np.random if random_state is None else random_state

	return np.random.default_rng(source.randint(2**32, size=4, dtype=np.uint32))
