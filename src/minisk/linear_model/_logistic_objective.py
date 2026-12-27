"""Penalized logistic loss of a linear model as a function of all its coefficients."""

import math

import numpy as np

from minisk._core.numeric import softmax
from minisk._losses.logistic import Logistic
from minisk._losses.softmax import Softmax


class Curvature:
	"""Second derivatives of the objective at one point."""

	def __init__(
		self, rows: np.ndarray, blocks: np.ndarray, l2: np.ndarray, *, fit_intercept: bool
	) -> None:
		self.rows = rows
		self.blocks = blocks
		self.l2 = l2
		self.fit_intercept = fit_intercept
		self.n_outputs = blocks.shape[1]

	def product(self, vector: np.ndarray) -> np.ndarray:
		"""Product of the Hessian with a vector."""
		raw = self.rows @ vector.reshape(self.n_outputs, -1).T
		curved = np.einsum("iab,ib->ia", self.blocks, raw)

		return (curved.T @ self.rows).ravel() + self.l2 * vector

	def matrix(self) -> np.ndarray:
		"""The Hessian itself."""
		blocks = [
			[(self.rows.T * self.blocks[:, a, b]) @ self.rows for b in range(self.n_outputs)]
			for a in range(self.n_outputs)
		]

		return np.block(blocks) + np.diag(self.l2)

	def diagonal(self) -> np.ndarray:
		"""Diagonal of the Hessian."""
		variances = np.diagonal(self.blocks, axis1=1, axis2=2)

		return (variances.T @ self.rows**2).ravel() + self.l2


class LogisticObjective:
	"""Mean loss and penalties, where the coefficients of each output end with its intercept."""

	def __init__(
		self,
		X: np.ndarray,
		codes: np.ndarray,
		weights: np.ndarray,
		*,
		n_classes: int,
		l1: float,
		l2: float,
		fit_intercept: bool,
	) -> None:
		self.rows = np.column_stack([X, np.ones(len(X))]) if fit_intercept else X
		self.n_outputs = 1 if n_classes == 2 else n_classes
		penalized = np.ones(self.rows.shape[1])
		penalized[X.shape[1] :] = 0
		self.l1 = np.tile(l1 * penalized, self.n_outputs)
		self.l2 = np.tile(l2 * penalized, self.n_outputs)
		self._fit_intercept = fit_intercept
		self._codes = codes
		self._shares = weights / weights.sum()
		self._loss = Logistic() if n_classes == 2 else Softmax()

	def value_and_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
		"""Value and gradient without the absolute penalty."""
		raw = self._raw(x)
		value = self._shares @ self._loss.loss(self._codes, raw) + self.l2 @ x**2 / 2
		slopes = (self._loss.gradient(self._codes, raw).T * self._shares) @ self.rows

		return float(value), slopes.ravel() + self.l2 * x

	def curvature(self, x: np.ndarray) -> Curvature:
		"""Second derivatives without the absolute penalty."""
		raw = self._raw(x)
		if self.n_outputs == 1:
			blocks = self._loss.hessian(self._codes, raw)[:, np.newaxis, np.newaxis]
		else:
			p = softmax(raw, axis=1)
			blocks = p[:, :, np.newaxis] * (np.eye(self.n_outputs) - p[:, np.newaxis, :])

		blocks = blocks * self._shares[:, np.newaxis, np.newaxis]

		return Curvature(self.rows, blocks, self.l2, fit_intercept=self._fit_intercept)

	def row_derivative(self, i: int, raw: np.ndarray) -> np.ndarray | float:
		"""Derivative by the raw values of a row, as if the value were the mean over the rows."""
		weight = float(self._shares[i]) * len(self.rows)
		if self.n_outputs == 1:
			value = float(raw)
			probability = math.exp(min(value, 0.0)) / (1 + math.exp(-abs(value)))
			return weight * (probability - float(self._codes[i]))

		exponentials = np.exp(raw - raw.max())
		probabilities = exponentials / exponentials.sum()
		probabilities[self._codes[i]] -= 1

		return weight * probabilities

	def row_curvatures(self) -> np.ndarray:
		"""Largest second derivative by the raw values of each row, weighted in the same way."""
		return self._shares * len(self.rows) * (0.25 if self.n_outputs == 1 else 0.5)

	def _raw(self, x: np.ndarray) -> np.ndarray:
		if self.n_outputs == 1:
			return self.rows @ x

		return self.rows @ x.reshape(self.n_outputs, -1).T
