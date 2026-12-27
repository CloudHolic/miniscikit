"""Kernels between the samples of a problem, computed when they are needed."""

from dataclasses import dataclass
from typing import Literal, Protocol, Self

import numpy as np

from minisk._kernels.formulas import gaussian, polynomial, sigmoid

type FormulaName = Literal["linear", "poly", "rbf", "sigmoid"]


@dataclass(frozen=True)
class Formula:
	"""A kernel of the features, with all its parameters."""

	name: FormulaName
	gamma: float
	coef0: float
	degree: int

	def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
		"""Kernel of each sample of ``a`` with each of ``b``."""
		return self.of_products(a @ b.T, np.vecdot(a, a)[:, np.newaxis], np.vecdot(b, b))

	def of_products(
		self, products: np.ndarray, a_squares: np.ndarray, b_squares: np.ndarray | float
	) -> np.ndarray:
		"""Kernels from products of samples, which it overwrites, and their squared norms."""
		match self.name:
			case "linear":
				return products
			case "poly":
				return polynomial(products, gamma=self.gamma, coef0=self.coef0, degree=self.degree)
			case "sigmoid":
				return sigmoid(products, gamma=self.gamma, coef0=self.coef0)
			case "rbf":
				squared_distances = np.maximum(a_squares + b_squares - 2 * products, 0)
				return gaussian(squared_distances, gamma=self.gamma)


class KernelTable(Protocol):
	"""The symmetric matrix of the kernels between all samples."""

	def __len__(self) -> int: ...

	def diagonal(self) -> np.ndarray:
		"""Kernel of each sample with itself."""
		...

	def column(self, i: int) -> np.ndarray:
		"""Kernel of each sample with one of them."""
		...

	def block(self, rows: slice, columns: np.ndarray) -> np.ndarray:
		"""Kernels of some samples with others."""
		...

	def take(self, rows: np.ndarray) -> Self:
		"""The table of some of the samples."""
		...


class FormulaTable:
	"""Kernels computed from the features."""

	def __init__(self, formula: Formula, x: np.ndarray) -> None:
		self._formula = formula
		self._x = x
		self._squares = np.vecdot(x, x)

	def __len__(self) -> int:
		return len(self._x)

	def diagonal(self) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return self._formula.of_products(self._squares.copy(), self._squares, self._squares)

	def column(self, i: int) -> np.ndarray:
		"""Kernel of each sample with one of them."""
		return self._formula.of_products(self._x @ self._x[i], self._squares, self._squares[i])

	def block(self, rows: slice, columns: np.ndarray) -> np.ndarray:
		"""Kernels of some samples with others."""
		return self._formula.between(self._x[rows], self._x[columns])

	def take(self, rows: np.ndarray) -> Self:
		"""The table of some of the samples."""
		return type(self)(self._formula, self._x[rows])


class MatrixTable:
	"""Kernels given as a matrix."""

	def __init__(self, matrix: np.ndarray) -> None:
		self._matrix = matrix

	def __len__(self) -> int:
		return len(self._matrix)

	def diagonal(self) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return self._matrix.diagonal()

	def column(self, i: int) -> np.ndarray:
		"""Kernel of each sample with one of them."""
		return self._matrix[i]

	def block(self, rows: slice, columns: np.ndarray) -> np.ndarray:
		"""Kernels of some samples with others."""
		return self._matrix[rows, columns]

	def take(self, rows: np.ndarray) -> Self:
		"""The table of some of the samples."""
		return type(self)(self._matrix[np.ix_(rows, rows)])
