"""Objects configured by the parameters of their constructor."""

import inspect
from typing import Any, Self


class Configurable:
	"""An object that keeps each constructor parameter in the attribute of its name."""

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Parameters including those of nested objects if ``deep`` is True."""
		params = {name: getattr(self, name) for name in constructor_parameters(self)}

		if deep:
			for name, value in list(params.items()):
				if isinstance(value, Configurable):
					params |= {f"{name}__{key}": inner for key, inner in value.get_params().items()}

		return params

	def set_params(self, **params: Any) -> Self:
		"""Set parameters, addressing those of nested objects as ``<name>__<parameter>``."""
		# Sorting puts a nested object before its own parameters.
		for key in sorted(params):
			name, separator, inner_key = key.partition("__")
			if name not in constructor_parameters(self):
				raise ValueError(f"{type(self).__name__} has no parameter {name!r}")

			if separator:
				getattr(self, name).set_params(**{inner_key: params[key]})
			else:
				setattr(self, name, params[key])

		return self


def constructor_parameters(configurable: Configurable) -> dict[str, inspect.Parameter]:
	"""Parameters of the constructor, sorted by name."""
	return dict(sorted(inspect.signature(type(configurable)).parameters.items()))
