"""Linear regression."""

import numpy as np

from minisk._core.inputs import as_integer, as_real
from minisk._core.random import Seed, as_generator


def make_regression(
	n_samples: int = 100,
	n_features: int = 100,
	*,
	n_informative: int = 10,
	n_targets: int = 1,
	bias: float = 0.0,
	effective_rank: int | None = None,
	tail_strength: float = 0.5,
	noise: float = 0.0,
	shuffle: bool = True,
	coef: bool = False,
	random_state: Seed = None,
) -> tuple[np.ndarray, ...]:
	"""Random samples, with their targets under a random linear model."""
	n_samples = as_integer("n_samples", n_samples, low=1)
	n_features = as_integer("n_features", n_features, low=1)
	n_targets = as_integer("n_targets", n_targets, low=1)
	n_informative = as_integer("n_informative", n_informative, low=0)
	tail_strength = as_real("tail_strength", tail_strength, low=0, high=1)
	noise = as_real("noise", noise, low=0)
	rng = as_generator(random_state)

	if effective_rank is None:
		samples = rng.standard_normal((n_samples, n_features))
	else:
		effective_rank = as_integer("effective_rank", effective_rank, low=1)
		samples = _low_rank_matrix(n_samples, n_features, effective_rank, tail_strength, rng)

	# The samples are in random order already, so only the features need shuffling.
	features = rng.permutation(n_features) if shuffle else np.arange(n_features)
	informative = features[:n_informative]

	coefficients = np.zeros((n_features, n_targets))
	coefficients[informative] = rng.uniform(0, 100, (len(informative), n_targets))

	targets = samples @ coefficients + bias
	targets += rng.normal(scale=noise, size=targets.shape)

	if n_targets == 1:
		targets, coefficients = targets[:, 0], coefficients[:, 0]

	return (samples, targets, coefficients) if coef else (samples, targets)


def _low_rank_matrix(
	n_rows: int, n_columns: int, rank: int, tail_strength: float, rng: np.random.Generator
) -> np.ndarray:
	full_rank = rng.standard_normal((n_rows, n_columns))
	left, values, right = np.linalg.svd(full_rank, full_matrices=False)
	position = np.arange(len(values)) / rank
	main, tail = np.exp(-(position**2)), np.exp(-0.1 * position)

	return left * ((1 - tail_strength) * main + tail_strength * tail) @ right
