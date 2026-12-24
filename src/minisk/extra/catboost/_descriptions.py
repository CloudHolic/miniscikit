"""Losses and metrics written as ``name:option=value;option=value``."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from minisk._core.inputs import as_real

type Loss = str | object


@dataclass(frozen=True)
class Description:
	"""Name of a loss or metric, and the text of each option given with it."""

	name: str
	options: Mapping[str, str]

	def __str__(self) -> str:
		options = ";".join(f"{option}={value}" for option, value in self.options.items())

		return f"{self.name}:{options}" if options else self.name

	def check_options(self, known: Collection[str]) -> None:
		"""Raise an error naming the first option that is not among the ``known`` ones."""
		for option in self.options:
			if option not in known:
				raise ValueError(
					f"{self.name} metric shouldn't have {option} parameter. "
					f"Valid parameters are {', '.join(sorted(known))}."
				)

	def with_options(self, **changes: str | None) -> Description:
		"""Description with some options changed, or dropped where they are None."""
		options = {**self.options, **changes}

		return Description(
			self.name, {name: text for name, text in options.items() if text is not None}
		)

	def real(
		self,
		option: str,
		default: float | None = None,
		*,
		low: float | None = None,
		high: float | None = None,
		open_low: bool = False,
		open_high: bool = False,
	) -> float:
		"""Number given for the ``option``, which is mandatory if there is no default."""
		if option not in self.options:
			if default is None:
				raise ValueError(f"Param {option} is mandatory for {self.name} loss")
			return default

		return as_real(
			f"{option} of {self.name}",
			as_number(self.options[option]),
			low=low,
			high=high,
			open_low=open_low,
			open_high=open_high,
		)


def parse(text: object) -> Description:
	"""Name and options of the loss or metric written in ``text``."""
	if not isinstance(text, str):
		raise ValueError(f"A loss or metric must be a string or an object, got {text!r}")

	name, colon, rest = text.partition(":")
	options: dict[str, str] = {}
	for part in rest.split(";") if colon else []:
		option, equals, value = part.partition("=")
		if not (option and equals and value) or option in options:
			raise ValueError(
				"Invalid metric description, it should be in the form "
				f'"metric_name:param1=value1;...;paramN=valueN", got {text!r}'
			)
		options[option] = value

	return Description(name, options)


def as_number(text: str) -> float | str:
	"""Number written in ``text``, or the text itself if it is not one."""
	try:
		return float(text)
	except ValueError:
		return text


def loss_of(value: object) -> Description | object:
	"""Loss written as a string with its options, or the object that defines one."""
	if isinstance(value, str):
		return parse(value)
	if not (hasattr(value, "calc_ders_range") or hasattr(value, "calc_ders_multi")):
		raise ValueError(
			"loss_function must be a string or an object with calc_ders_range or "
			f"calc_ders_multi, got {value!r}"
		)

	return value
