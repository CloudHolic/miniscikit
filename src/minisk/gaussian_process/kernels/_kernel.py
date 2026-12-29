"""Kernels of Gaussian processes, and what their arithmetic makes."""

import copy
from abc import ABC, abstractmethod
from typing import Any, Literal, Self, overload

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.configurable import Configurable
from minisk._core.inputs import as_real
from minisk.gaussian_process.kernels._hyperparameter import DEFAULT_BOUNDS, Bounds, Hyperparameter


class Kernel(Configurable, ABC):
	"""Covariance of a function at two samples."""

	# How tightly the text of the kernel binds: sums 0, products 1, powers 2, single kernels 3.
	_binding = 3

	@overload
	def __call__(
		self, x: ArrayLike, y: ArrayLike | None = None, eval_gradient: Literal[False] = False
	) -> np.ndarray: ...

	@overload
	def __call__(
		self, x: ArrayLike, y: ArrayLike | None = None, *, eval_gradient: Literal[True]
	) -> tuple[np.ndarray, np.ndarray]: ...

	@abstractmethod
	def __call__(
		self, x: ArrayLike, y: ArrayLike | None = None, eval_gradient: bool = False
	) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
		"""Kernels between the samples, and their derivatives by ``theta`` if asked for."""

	@abstractmethod
	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""

	@abstractmethod
	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""

	@property
	def requires_vector_input(self) -> bool:
		"""Whether the samples must be vectors of numbers."""
		return True

	@property
	def hyperparameters(self) -> list[Hyperparameter]:
		"""All hyperparameters, including the fixed ones."""
		names = [name for name in dir(self) if name.startswith("hyperparameter_")]

		return [getattr(self, name) for name in names]

	@property
	def n_dims(self) -> int:
		"""Number of values that fitting may change."""
		return len(self.theta)

	@property
	def theta(self) -> np.ndarray:
		"""Logarithms of the values that fitting may change."""
		params = self.get_params()
		values = [np.empty(0)]
		for hyperparameter in self._free_hyperparameters():
			value = np.atleast_1d(np.asarray(params[hyperparameter.name], dtype=np.float64))
			if not (value >= 0).all():
				raise ValueError(f"{hyperparameter.name} must be non-negative, got {value}")
			values.append(value)

		with np.errstate(divide="ignore"):
			return np.log(np.concatenate(values))

	@theta.setter
	def theta(self, theta: ArrayLike) -> None:
		free = self._free_hyperparameters()
		sizes = [hyperparameter.n_elements for hyperparameter in free]
		values = np.exp(as_theta(theta, sum(sizes)))

		params = {}
		for hyperparameter, end in zip(free, np.cumsum(sizes), strict=True):
			value = values[end - hyperparameter.n_elements : end]
			params[hyperparameter.name] = value if len(value) > 1 else float(value[0])

		self.set_params(**params)

	@property
	def bounds(self) -> np.ndarray:
		"""Logarithms of the bounds on ``theta``."""
		pairs = [hyperparameter.bounds for hyperparameter in self._free_hyperparameters()]
		if not pairs:
			return np.empty((0, 2))

		with np.errstate(divide="ignore"):
			return np.log(np.vstack(pairs))

	def clone_with_theta(self, theta: ArrayLike) -> Self:
		"""Copy of the kernel with other values of ``theta``."""
		clone = copy.deepcopy(self)
		clone.theta = theta

		return clone

	def __add__(self, other: Kernel | float) -> Kernel:
		return Sum(self, _as_kernel(other)) if _is_operand(other) else NotImplemented

	def __radd__(self, other: float) -> Kernel:
		return Sum(_as_kernel(other), self) if _is_operand(other) else NotImplemented

	def __mul__(self, other: Kernel | float) -> Kernel:
		return Product(self, _as_kernel(other)) if _is_operand(other) else NotImplemented

	def __rmul__(self, other: float) -> Kernel:
		return Product(_as_kernel(other), self) if _is_operand(other) else NotImplemented

	def __pow__(self, exponent: float) -> Kernel:
		return Exponentiation(self, exponent) if _is_number(exponent) else NotImplemented

	def __eq__(self, other: object) -> bool:
		if type(self) is not type(other) or not isinstance(other, Kernel):
			return False

		mine, theirs = self.get_params(deep=False), other.get_params(deep=False)
		return all(np.array_equal(mine[name], theirs[name]) for name in mine)

	__hash__ = None

	def __repr__(self) -> str:
		return f"{type(self).__name__}({', '.join(f'{value:.3g}' for value in self.theta)})"

	def _free_hyperparameters(self) -> list[Hyperparameter]:
		return [each for each in self.hyperparameters if not each.fixed]


class StationaryKernelMixin:
	"""Marks a kernel that depends only on the difference of the samples."""

	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""
		return True


class NormalizedKernelMixin:
	"""Marks a kernel that is 1 between a sample and itself."""

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return np.ones(len(np.asarray(x)))


class GenericKernelMixin:
	"""Marks a kernel of samples that need not be vectors."""

	@property
	def requires_vector_input(self) -> bool:
		"""Whether the samples must be vectors of numbers."""
		return False


class DifferentiableKernel(Kernel):
	"""A kernel that computes its values and its derivatives in separate methods."""

	def __call__(
		self, x: ArrayLike, y: ArrayLike | None = None, eval_gradient: bool = False
	) -> Any:
		"""Kernels between the samples, and their derivatives by ``theta`` if asked for."""
		if not eval_gradient:
			return self._values(x, y)
		if y is not None:
			raise ValueError("The gradient exists only between the samples of x, without y")

		return self._with_gradient(x)

	@abstractmethod
	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		"""Kernels between the samples of ``x`` and ``y``, or of ``x`` alone."""

	@abstractmethod
	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		"""Kernels between the samples, and their derivatives along the last axis."""


class ConstantKernel(StationaryKernelMixin, GenericKernelMixin, DifferentiableKernel):
	"""The same covariance for all samples."""

	_binding = 2

	def __init__(
		self, constant_value: float = 1.0, constant_value_bounds: Bounds = DEFAULT_BOUNDS
	) -> None:
		self.constant_value = constant_value
		self.constant_value_bounds = constant_value_bounds

	@property
	def hyperparameter_constant_value(self) -> Hyperparameter:
		"""Bounds of the constant."""
		return Hyperparameter("constant_value", "numeric", self.constant_value_bounds)

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return np.full(len(np.asarray(x)), self._constant())

	def __repr__(self) -> str:
		return f"{np.sqrt(self.constant_value):.3g}**2"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		n_rows = len(np.asarray(x))
		n_columns = n_rows if y is None else len(np.asarray(y))

		return np.full((n_rows, n_columns), self._constant())

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		values = self._values(x, None)

		return values, stack_free([(self.hyperparameter_constant_value, values)], len(values))

	def _constant(self) -> float:
		return as_real("constant_value", self.constant_value, low=0)


class KernelOperator(DifferentiableKernel):
	"""Two kernels joined into one."""

	def __init__(self, k1: Kernel, k2: Kernel) -> None:
		self.k1 = k1
		self.k2 = k2

	@property
	def hyperparameters(self) -> list[Hyperparameter]:
		"""All hyperparameters, those of the first kernel before those of the second."""
		return [*_nested("k1", self.k1), *_nested("k2", self.k2)]

	@property
	def requires_vector_input(self) -> bool:
		"""Whether the samples must be vectors of numbers."""
		return self.k1.requires_vector_input or self.k2.requires_vector_input

	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""
		return self.k1.is_stationary() and self.k2.is_stationary()


class Sum(KernelOperator):
	"""Sum of two kernels."""

	_binding = 0

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return self.k1.diag(x) + self.k2.diag(x)

	def __repr__(self) -> str:
		return f"{self.k1} + {self.k2}"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return self.k1(x, y) + self.k2(x, y)

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		first, first_gradient = self.k1(x, eval_gradient=True)
		second, second_gradient = self.k2(x, eval_gradient=True)

		return first + second, np.concatenate([first_gradient, second_gradient], axis=2)


class Product(KernelOperator):
	"""Product of two kernels."""

	_binding = 1

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return self.k1.diag(x) * self.k2.diag(x)

	def __repr__(self) -> str:
		return f"{_enclosed(self.k1, self._binding)} * {_enclosed(self.k2, self._binding)}"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return self.k1(x, y) * self.k2(x, y)

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		first, first_gradient = self.k1(x, eval_gradient=True)
		second, second_gradient = self.k2(x, eval_gradient=True)
		gradients = [
			first_gradient * second[..., np.newaxis],
			second_gradient * first[..., np.newaxis],
		]

		return first * second, np.concatenate(gradients, axis=2)


class Exponentiation(DifferentiableKernel):
	"""A kernel raised to a power."""

	_binding = 2

	def __init__(self, kernel: Kernel, exponent: float) -> None:
		self.kernel = kernel
		self.exponent = exponent

	@property
	def hyperparameters(self) -> list[Hyperparameter]:
		"""All hyperparameters of the kernel that is raised."""
		return _nested("kernel", self.kernel)

	@property
	def requires_vector_input(self) -> bool:
		"""Whether the samples must be vectors of numbers."""
		return self.kernel.requires_vector_input

	def diag(self, x: ArrayLike) -> np.ndarray:
		"""Kernel of each sample with itself."""
		return self.kernel.diag(x) ** self._power()

	def is_stationary(self) -> bool:
		"""Whether the kernel depends only on the difference of the samples."""
		return self.kernel.is_stationary()

	def __repr__(self) -> str:
		return f"{_enclosed(self.kernel, self._binding + 1)} ** {self.exponent}"

	def _values(self, x: ArrayLike, y: ArrayLike | None) -> np.ndarray:
		return self.kernel(x, y) ** self._power()

	def _with_gradient(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
		values, gradient = self.kernel(x, eval_gradient=True)
		power = self._power()

		return values**power, gradient * (power * values ** (power - 1))[..., np.newaxis]

	def _power(self) -> float:
		return as_real("exponent", self.exponent)


def as_theta(theta: ArrayLike, size: int) -> np.ndarray:
	"""Convert the input to a vector of ``size`` logarithms, which may be infinite."""
	values = np.asarray(theta, dtype=np.float64)
	if values.shape != (size,):
		raise ValueError(f"theta must have {size} values, got shape {values.shape}")
	if np.isnan(values).any():
		raise ValueError("theta contains NaN")

	return values


def stack_free(derivatives: list[tuple[Hyperparameter, np.ndarray]], n_samples: int) -> np.ndarray:
	"""Derivatives by the hyperparameters that are not fixed, along the last axis."""
	free = [values for hyperparameter, values in derivatives if not hyperparameter.fixed]

	return np.stack(free, axis=2) if free else np.empty((n_samples, n_samples, 0))


def _nested(name: str, kernel: Kernel) -> list[Hyperparameter]:
	return [each._replace(name=f"{name}__{each.name}") for each in kernel.hyperparameters]


def _enclosed(kernel: Kernel, binding: int) -> str:
	return f"({kernel})" if kernel._binding < binding else f"{kernel}"


def _is_number(value: object) -> bool:
	return isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool)


def _is_operand(value: object) -> bool:
	return isinstance(value, Kernel) or _is_number(value)


def _as_kernel(value: Kernel | float) -> Kernel:
	return value if isinstance(value, Kernel) else ConstantKernel(value)
