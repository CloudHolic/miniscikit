"""Classes of the targets, whose frequencies are the statistics of the categories."""

import numpy as np

from minisk.extra.catboost._borders import select_borders
from minisk.extra.catboost._settings.loss_traits import LOSSES, MULTICLASS


class TargetClasses:
	"""Classes that borders make of each column of the targets."""

	def __init__(self, targets: np.ndarray, loss_name: str | None) -> None:
		self.targets = targets
		self.n_targets = targets.shape[1]
		self._loss_name = loss_name
		self._found: dict[tuple[int, int | None, str], tuple[np.ndarray, int]] = {}

	def split(self, target: int, n_borders: int | None, kind: str) -> tuple[np.ndarray, int]:
		"""Class of each row by a column of the targets, and the number of the borders."""
		key = (target, n_borders, kind)
		if key not in self._found:
			values = self.targets[:, target]
			borders = self._borders(values, n_borders, kind)
			# Missing targets are in the lowest class.
			classes = np.where(np.isnan(values), 0, np.searchsorted(borders, values))
			self._found[key] = (classes, len(borders))

		return self._found[key]

	def _borders(self, values: np.ndarray, n_borders: int | None, kind: str) -> np.ndarray:
		if self._loss_name in MULTICLASS:
			between = np.arange(values.max()) + 0.5
			return between[:n_borders]
		if self._loss_name in LOSSES and LOSSES[self._loss_name].binary_labels:
			return np.array([0.5])

		return select_borders(values[~np.isnan(values)], n_borders or 1, kind)
