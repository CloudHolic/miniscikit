"""Dictionary whose keys can also be used as attributes."""

from typing import Any


class Bunch(dict[str, Any]):
	"""A dictionary whose keys can also be used as attributes."""

	def __getattr__(self, name: str) -> Any:
		try:
			return self[name]
		except KeyError:
			raise AttributeError(name) from None

	def __setattr__(self, name: str, value: Any) -> None:
		self[name] = value
