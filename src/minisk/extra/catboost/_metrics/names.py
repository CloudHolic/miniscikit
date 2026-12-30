"""Names under which metrics are recorded."""

from collections.abc import Mapping

from minisk.extra.catboost._metrics.traits import ALWAYS_WEIGHTED
from minisk.extra.catboost._settings.descriptions import TRUTHS, Description, as_number

# Metrics whose names are recorded with the options in one order and their numbers shortened.
REWRITTEN = (
	"Quantile",
	"MultiQuantile",
	"GroupQuantile",
	"AUC",
	"Precision",
	"Recall",
	"F1",
	"F",
	"Kappa",
	"WKappa",
	"NDCG",
	"DCG",
)


def recorded_name(description: Description, kind: str, number: int | None) -> str:
	"""Name under which the values of a metric are recorded."""
	name = description.name
	if name in REWRITTEN or number is not None:
		return str(Description(name, _rewritten(name, description.options, kind, number)))

	return str(description.with_options(hints=None))


def _rewritten(
	name: str, options: Mapping[str, str], kind: str, number: int | None
) -> dict[str, str]:
	found = {}
	if "use_weights" in options and name not in ALWAYS_WEIGHTED:
		found["use_weights"] = str(TRUTHS[options["use_weights"].lower()]).lower()
	if name in ("NDCG", "DCG"):
		return found | _rewritten_gains(options)
	if name == "AUC" and number is None:
		form = options.get("type", "Mu" if kind == "multiclass" else "Classic")
		found |= {} if form == "Classic" else {"type": form}
	if "misclass_cost_matrix" in options:
		found["misclass_cost_matrix"] = options["misclass_cost_matrix"]
	if name in ("Quantile", "GroupQuantile"):
		options = {"alpha": "0.5", **options}
	for option in ("alpha", "delta", "beta", "proba_border"):
		# The class with the highest score is predicted whatever the border.
		if option in options and (option != "proba_border" or kind != "multiclass"):
			texts = options[option].split(",")
			found[option] = ",".join(f"{as_number(text):g}" for text in texts)
	if found.get("proba_border") == "0.5":
		del found["proba_border"]
	if number is not None:
		found["class"] = str(number)

	return found


def _rewritten_gains(options: Mapping[str, str]) -> dict[str, str]:
	found = {}
	if options.get("top", "-1") != "-1":
		found["top"] = str(int(options["top"]))
	found["type"] = options.get("type", "Base")
	if options.get("denominator", "LogPosition") != "LogPosition":
		found["denominator"] = options["denominator"]

	return found
