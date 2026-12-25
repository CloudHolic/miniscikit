"""Rows that each round of trees is fitted to, by bagging or by the size of their gradients."""

import numpy as np

from minisk._ranking.groups import Groups
from minisk.extra.lightgbm._parameters import LGBMParams


class RowSampler:
	"""Rows of each round, with the factor that scales the gradients of each one."""

	def __init__(
		self,
		params: LGBMParams,
		positive: np.ndarray | None,
		groups: Groups | None,
		rng: np.random.Generator,
	) -> None:
		self.params = params
		self.positive = positive
		self.groups = groups
		self.rng = rng
		self.bag: np.ndarray | None = None

	def rows(
		self, iteration: int, gradients: np.ndarray, hessians: np.ndarray
	) -> tuple[np.ndarray, np.ndarray | None]:
		"""Rows of round ``iteration`` and the factor of each sample's gradients, None if all 1."""
		params = self.params
		n_samples = len(gradients)
		if params.goss:
			# LightGBM fits the first 1 / learning_rate rounds to every row.
			if iteration < int(np.floor(1 / params.learning_rate)):
				return np.arange(n_samples), None

			return self._by_gradients(np.abs(gradients * hessians).sum(axis=1))

		if params.bagging_freq <= 0:
			return np.arange(n_samples), None
		if self.bag is None or iteration % params.bagging_freq == 0:
			self.bag = np.flatnonzero(self._drawn(n_samples))

		return self.bag, None

	def _drawn(self, n_samples: int) -> np.ndarray:
		"""Whether each row is in the bag, on its own or together with its group."""
		if self.params.bagging_by_query and self.groups is not None:
			drawn = self.rng.random(len(self.groups)) < self.params.bagging_fraction
			return drawn[self.groups.codes]

		return self.rng.random(n_samples) < self._chances(n_samples)

	def _chances(self, n_samples: int) -> np.ndarray | float:
		params = self.params
		balanced = params.pos_bagging_fraction < 1 or params.neg_bagging_fraction < 1
		if self.positive is None or not balanced:
			return params.bagging_fraction

		return np.where(self.positive, params.pos_bagging_fraction, params.neg_bagging_fraction)

	def _by_gradients(self, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
		n_samples = len(sizes)
		# LightGBM counts the rows in single precision.
		n_top = int(np.float32(self.params.top_rate) * np.float32(n_samples))
		n_other = int(np.float32(self.params.other_rate) * np.float32(n_samples))
		top = np.zeros(n_samples, dtype=bool)
		if n_top > 0:
			top = sizes >= np.sort(sizes)[-n_top]

		# The rest are drawn as if they filled the n - n_top places left by the top rows, which
		# ties at the top leave partly empty.
		rest = np.flatnonzero(~top)
		places = self.rng.choice(n_samples - n_top, n_other, replace=False)
		others = rest[places[places < len(rest)]]
		factors = np.ones(n_samples)
		factors[others] = (n_samples - n_top) / n_other if n_other else 1.0

		return np.sort(np.concatenate([np.flatnonzero(top), others])), factors
