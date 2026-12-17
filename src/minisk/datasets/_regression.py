"""Linear regression."""

import numpy as np

from minisk._core.inputs import check_at_least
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
	"""Draw samples and compute their targets with a random linear model."""
	check_at_least(1, n_samples=n_samples, n_features=n_features, n_targets=n_targets)
	check_at_least(0, n_informative=n_informative, noise=noise)
	
	if not 0 <= tail_strength <= 1:
		raise ValueError(f"tail_strength must be in [0, 1], got {tail_strength}")

	rng = as_generator(random_state)
	
	if effective_rank is None:
		samples = rng.standard_normal((n_samples, n_features))
	else:
		check_at_least(1, effective_rank=effective_rank)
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
	"""Draw a matrix whose singular values drop quickly after ``rank``, except for a slow tail."""
	full_rank = rng.standard_normal((n_rows, n_columns))
	left, values, right = np.linalg.svd(full_rank, full_matrices=False)
	position = np.arange(len(values)) / rank
	main, tail = np.exp(-(position**2)), np.exp(-0.1 * position)

	return left * ((1 - tail_strength) * main + tail_strength * tail) @ right
