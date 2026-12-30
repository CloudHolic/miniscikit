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


class OpenConfigurable(Configurable):
	"""An object that takes any other keyword argument as a parameter too."""

	kwargs: dict[str, Any]

	def __repr__(self) -> str:
		defaults = {name: parameter.default for name, parameter in self._own_parameters().items()}
		changed = [
			f"{name}={value!r}"
			for name, value in sorted(self.get_params().items())
			if name not in defaults or repr(value) != repr(defaults[name])
		]

		return f"{type(self).__name__}({', '.join(changed)})"

	def get_params(self, deep: bool = True) -> dict[str, Any]:
		"""Parameters, with the extra keyword arguments among them."""
		return self._own_values() | self.kwargs

	def set_params(self, **params: Any) -> Self:
		"""Set parameters, keeping unknown names as extra keyword arguments."""
		own = self._own_parameters()
		for name, value in params.items():
			if name in own:
				setattr(self, name, value)
			else:
				self.kwargs[name] = value

		return self

	def _own_values(self) -> dict[str, Any]:
		return {name: getattr(self, name) for name in self._own_parameters()}

	def _own_parameters(self) -> dict[str, inspect.Parameter]:
		"""Parameters named by the constructors of the class and of its bases."""
		return {
			name: parameter
			for cls in reversed(type(self).__mro__)
			for name, parameter in inspect.signature(cls).parameters.items()
			if parameter.kind is inspect.Parameter.KEYWORD_ONLY
		}


def constructor_parameters(configurable: Configurable) -> dict[str, inspect.Parameter]:
	"""Parameters of the constructor, sorted by name."""
	return dict(sorted(inspect.signature(type(configurable)).parameters.items()))
