"""Statistics of the categories written as ``type:option=value:option=value``."""

from dataclasses import dataclass

from minisk._core.inputs import as_integer, as_real
from minisk._core.parameters import check_choice
from minisk.extra.catboost._borders import BORDER_TYPES
from minisk.extra.catboost._settings.descriptions import as_number

DEFAULT_CTRS = ("Borders", "Counter")
CTR_TYPES = ("Borders", "Buckets", "BinarizedTargetMeanValue", "Counter")
OPTIONS = ("CtrBorderCount", "CtrBorderType", "TargetBorderCount", "TargetBorderType", "Prior")
MAX_BINS = 255
MAX_TARGET_BORDERS = 255
DEFAULT_BINS = 15


@dataclass(frozen=True)
class CtrRule:
	"""Statistics of one type to make of the categories."""

	kind: str
	n_bins: int
	priors: tuple[float, ...]
	# Number of borders that split the targets into classes, None for the default of the loss.
	target_borders: int | None = None
	target_border_type: str = "MinEntropy"


def ctr_rules(name: str, value: object, target_borders: int | None) -> tuple[CtrRule, ...]:
	"""Rules in the parameter ``name``, which use ``target_borders`` where they set none."""
	texts = [value] if isinstance(value, str) else value
	if not isinstance(texts, list | tuple) or not texts:
		raise ValueError(f"{name} must be a string or a list of strings, got {value!r}")

	return tuple(_rule(name, text, target_borders) for text in texts)


def ctr_rules_by_feature(
	name: str, value: object, n_features: int, target_borders: int | None
) -> dict[int, tuple[CtrRule, ...]]:
	"""Rules of each feature that is written as ``feature:rule,rule`` in ``value``."""
	if not isinstance(value, list | tuple):
		raise ValueError(f"{name} must be a list of strings, got {value!r}")

	rules = {}
	for text in value:
		written, colon, rest = text.partition(":") if isinstance(text, str) else ("", "", "")
		if not (written.isdecimal() and colon):
			raise ValueError(f'{name} must hold strings like "0:Borders:Prior=0.5", got {text!r}')
		feature = as_integer(f"A feature in {name}", int(written), low=0, high=n_features - 1)
		rules[feature] = ctr_rules(name, rest.split(","), target_borders)

	return rules


def _rule(name: str, text: object, target_borders: int | None) -> CtrRule:
	if not isinstance(text, str):
		raise ValueError(f"{name} must hold strings, got {text!r}")

	kind, *parts = text.split(":")
	check_choice(f"The type of a ctr in {name}", kind, CTR_TYPES)
	options: dict[str, str] = {}
	priors = []
	for part in parts:
		option, _, written = part.partition("=")
		check_choice(f"An option of a ctr in {name}", option, OPTIONS)
		if option == "Prior":
			priors.append(_prior(name, written))
		elif option in options:
			raise ValueError(f"{option} is given twice in {name}: {text!r}")
		else:
			options[option] = written

	n_bins = DEFAULT_BINS
	if "CtrBorderCount" in options:
		n_bins = _count(name, "CtrBorderCount", options["CtrBorderCount"], MAX_BINS)
	check_choice(f"CtrBorderType in {name}", options.get("CtrBorderType", "Uniform"), ("Uniform",))
	if kind == "Counter":
		if "TargetBorderCount" in options or "TargetBorderType" in options:
			raise ValueError("Target borders options are unsupported for counter ctr")
		return CtrRule(kind, n_bins, tuple(dict.fromkeys(priors)) or (0.0,))

	if "TargetBorderCount" in options:
		target_borders = _count(
			name, "TargetBorderCount", options["TargetBorderCount"], MAX_TARGET_BORDERS
		)
	border_type = options.get("TargetBorderType", "MinEntropy")
	check_choice(f"TargetBorderType in {name}", border_type, BORDER_TYPES)

	return CtrRule(
		kind,
		n_bins,
		tuple(dict.fromkeys(priors)) or (0.0, 0.5, 1.0),
		target_borders,
		border_type,
	)


def _count(name: str, option: str, written: str, high: int) -> int:
	value = int(written) if written.isdecimal() else written

	return as_integer(f"{option} in {name}", value, low=1, high=high)


def _prior(name: str, written: str) -> float:
	numerator, slash, denominator = written.partition("/")
	if slash and as_number(denominator) != 1:
		raise ValueError(f"The denominator of a prior in {name} must be 1, got {written!r}")

	return as_real(f"Prior in {name}", as_number(numerator))
