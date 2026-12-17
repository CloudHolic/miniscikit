"""Single split into training and test samples."""

from collections.abc import Callable
from math import ceil, floor
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.random import Seed, as_generator


def train_test_split(
	*arrays: Any,
	test_size: float | None = None,
	train_size: float | None = None,
	random_state: Seed = None,
	shuffle: bool = True,
	stratify: ArrayLike | None = None,
) -> list[Any]:
	"""Split every array into training and test samples, returned as alternating list items."""
	if not arrays:
		raise ValueError("Expected at least one array")

	n_samples = len(arrays[0])
	groups = None if stratify is None else np.asarray(stratify)
	given = arrays if groups is None else (*arrays, groups)
	if any(len(array) != n_samples for array in given):
		raise ValueError(f"Arrays differ in length: {[len(array) for array in given]}")

	n_train, n_test = _split_sizes(n_samples, train_size, test_size)
	rng = as_generator(random_state)

	if groups is None:
		order = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
		train, test = order[:n_train], order[n_train : n_train + n_test]
	elif shuffle:
		train, test = _stratified_split(groups, n_train, n_test, rng)
	else:
		raise ValueError("stratify needs shuffle=True")

	return [_take(array, rows) for array in arrays for rows in (train, test)]


def _split_sizes(
	n_samples: int, train_size: float | None, test_size: float | None
) -> tuple[int, int]:
	"""Return the numbers of training and test samples."""
	if train_size is None:
		n_test = _count(0.25 if test_size is None else test_size, n_samples, ceil)
		n_train = n_samples - n_test
	else:
		n_train = _count(train_size, n_samples, floor)
		n_test = n_samples - n_train if test_size is None else _count(test_size, n_samples, ceil)

	if n_train < 1 or n_test < 1 or n_train + n_test > n_samples:
		raise ValueError(f"Cannot split {n_samples} samples into {n_train} and {n_test}")

	return n_train, n_test


def _count(size: float, n_samples: int, rounding: Callable[[float], int]) -> int:
	"""Convert a size, given as a count or a fraction, to a number of samples."""
	if isinstance(size, int | np.integer):
		return int(size)

	if not 0 < size < 1:
		raise ValueError(f"A fraction of the samples must be between 0 and 1, got {size}")

	return rounding(size * n_samples)


def _stratified_split(
	groups: np.ndarray, n_train: int, n_test: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
	"""Draw the rows of both parts so that each has about the same class proportions."""
	if groups.ndim not in {1, 2}:
		raise ValueError(f"stratify must be a 1D or 2D array, got {groups.ndim}D")
	if groups.dtype.kind == "f" and not np.isfinite(groups).all():
		raise ValueError("stratify contains NaN or infinity")

	axis = None if groups.ndim == 1 else 0
	_, classes, sizes = np.unique(groups, axis=axis, return_inverse=True, return_counts=True)

	if sizes.min() < 2:
		raise ValueError("stratify needs at least 2 samples of each class")
	if min(n_train, n_test) < len(sizes):
		raise ValueError(f"Cannot split {len(sizes)} classes into {n_train} and {n_test} samples")

	train_sizes = _allocate(sizes, n_train, rng)
	test_sizes = _allocate(sizes - train_sizes, n_test, rng)

	order = rng.permutation(len(groups))
	by_class = order[np.argsort(classes[order], kind="stable")]
	train, test = [], []

	for rows, a, b in zip(
		np.split(by_class, np.cumsum(sizes)[:-1]), train_sizes, test_sizes, strict=True
	):
		train.append(rows[:a])
		test.append(rows[a : a + b])

	return rng.permutation(np.concatenate(train)), rng.permutation(np.concatenate(test))


def _allocate(class_sizes: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
	"""Divide the draws among the classes in proportion, rounding up the largest remainders."""
	counts, remainders = np.divmod(class_sizes * n_draws, class_sizes.sum())
	ties = rng.random(len(counts))
	largest_first = np.lexsort([ties, -remainders])
	counts[largest_first[: n_draws - counts.sum()]] += 1

	return counts


def _take(array: Any, rows: np.ndarray) -> Any:
	"""Select rows of an array, or of any other sequence as a list."""
	return array[rows] if isinstance(array, np.ndarray) else [array[row] for row in rows]
