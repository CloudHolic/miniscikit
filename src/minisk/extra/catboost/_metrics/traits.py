"""Options of each metric, the losses that it goes with, and how it is computed by default."""

from dataclasses import dataclass

from minisk.extra.catboost._settings.descriptions import Description
from minisk.extra.catboost._settings.loss_traits import LOSSES, MULTICLASS, MULTILABEL

REGRESSION = (
	*("RMSE", "MAE", "Quantile", "LogLinQuantile", "Expectile", "MAPE", "RMSPE", "SMAPE", "MSLE"),
	*("Poisson", "Tweedie", "Huber", "Lq", "FairLoss", "LogCosh", "NumErrors", "R2"),
	*("MedianAbsoluteError", "Cox", "AUC", "NormalizedGini"),
)
RANKING = (
	*("DCG", "NDCG", "FilteredDCG", "PrecisionAt", "RecallAt", "MAP", "MRR", "ERR"),
	*("AverageGain", "PFound", "QueryAUC"),
)
BY_LABEL = ("Accuracy", "HammingLoss", "Precision", "Recall", "F1", "F")
BY_CLASS = ("ZeroOneLoss", *BY_LABEL, "MCC", "Kappa", "WKappa", "TotalF1", "AUC", "PRAUC")
# Metrics for each kind of targets, besides the loss that is trained.
METRICS = {
	"regression": REGRESSION,
	"binary": (
		*("Logloss", "CrossEntropy", "Focal", *BY_CLASS, "BalancedAccuracy", "BalancedErrorRate"),
		*("NormalizedGini", "BrierScore", "HingeLoss", "LogLikelihoodOfPrediction", "CtrFactor"),
	),
	"multiclass": (*BY_CLASS, "NormalizedGini", "HingeLoss"),
	"multilabel": (*MULTILABEL, *BY_LABEL),
	"multitarget": ("MultiRMSE", "MultiRMSEWithMissingValues"),
	"ranking": (*RANKING, "AUC", "NormalizedGini"),
	"residuals": ("QueryRMSE", "GroupQuantile"),
	"pairs": ("PairLogit", "PairAccuracy", "QuerySoftMax", "QueryCrossEntropy"),
}
# Kinds of metrics that go with each loss, and those that go with the losses of numbers.
KINDS = {
	**dict.fromkeys(("Logloss", "CrossEntropy", "Focal"), ("binary",)),
	**dict.fromkeys(MULTICLASS, ("multiclass",)),
	**dict.fromkeys(MULTILABEL, ("multilabel",)),
	"MultiRMSE": ("multitarget",),
	# Other metrics take no missing targets, and none knows of times within an interval.
	**dict.fromkeys(("MultiRMSEWithMissingValues", "SurvivalAft"), ()),
	**dict.fromkeys(("QueryRMSE", "GroupQuantile"), ("ranking", "residuals", "regression")),
	**dict.fromkeys(("LambdaMart", "StochasticRank"), ("ranking", "residuals")),
	**dict.fromkeys(
		("YetiRank", "YetiRankPairwise", "StochasticFilter"),
		("ranking", "residuals", "pairs", "binary"),
	),
	**dict.fromkeys(
		("PairLogit", "PairLogitPairwise", "QuerySoftMax"), ("ranking", "pairs", "binary")
	),
}
OF_NUMBERS = ("regression", "ranking", "residuals", "pairs")
# Losses that are not metrics themselves.
UNMEASURED = (
	*("YetiRank", "YetiRankPairwise", "PairLogitPairwise"),
	*("StochasticFilter", "StochasticRank", "LambdaMart"),
)
WITH_BORDER = (
	*(*BY_LABEL, "ZeroOneLoss", "MCC", "Kappa", "WKappa", "TotalF1"),
	*("BalancedAccuracy", "BalancedErrorRate"),
)
OPTIONS = {
	**{name: traits.options for name, traits in LOSSES.items()},
	**dict.fromkeys(("Logloss", "CrossEntropy"), ()),
	**dict.fromkeys(WITH_BORDER, ("proba_border",)),
	"Accuracy": ("proba_border", "type"),
	"F": ("beta", "proba_border"),
	"TotalF1": ("average", "proba_border"),
	"AUC": ("type", "misclass_cost_matrix"),
	"PRAUC": ("type",),
	"NumErrors": ("greater_than",),
	"FairLoss": ("smoothness",),
	**dict.fromkeys(("DCG", "NDCG"), ("top", "type", "denominator", "proba_border")),
	"FilteredDCG": ("sort", "type", "denominator"),
	**dict.fromkeys(("PrecisionAt", "RecallAt", "MAP", "MRR"), ("top", "border")),
	**dict.fromkeys(("ERR", "AverageGain"), ("top",)),
	"PFound": ("top", "decay"),
	"QueryAUC": ("type",),
	"QueryCrossEntropy": ("alpha", "raw_values_scale"),
}
MAXIMIZED = {
	*RANKING,
	"PairAccuracy",
	*("R2", "Cox", "AUC", "NormalizedGini", "PRAUC", "Accuracy", "Precision", "Recall", "F1", "F"),
	*("BalancedAccuracy", "MCC", "Kappa", "WKappa", "TotalF1", "LogLikelihoodOfPrediction"),
}
# Metrics that are not computed on the training set unless they are asked to be.
SKIPPED = (
	*("AUC", "NormalizedGini", "MedianAbsoluteError"),
	*("NDCG", "DCG", "FilteredDCG", "PFound", "QueryAUC"),
)
ALWAYS_WEIGHTED = ("Kappa", "WKappa")
NEVER_WEIGHTED = ("MedianAbsoluteError", "FilteredDCG")


def options_of(name: str) -> tuple[str, ...]:
	"""Options that the metric of this ``name`` takes."""
	options = (*OPTIONS.get(name, ()), "hints")

	return options if name in NEVER_WEIGHTED else (*options, "use_weights")


def compares_groups(name: str) -> bool:
	"""Whether the metric of this ``name`` compares the samples inside their groups."""
	return name in (*RANKING, *METRICS["residuals"], *METRICS["pairs"])


def loss_metric(loss: Description, *, by_chance: bool) -> Description:
	"""Metric recorded for a ``loss``, where the targets may all be chances."""
	options = loss.options
	match loss.name:
		case "YetiRank" | "YetiRankPairwise":
			name, kept = "PFound" if by_chance else "NDCG", ()
		case "PairLogit" | "PairLogitPairwise":
			name, kept = "PairLogit", ("max_pairs",)
		case "StochasticFilter":
			name, kept = "FilteredDCG", ()
		case "StochasticRank":
			name, kept = options["metric"], ("top", "type", "denominator", "decay")
		case "LambdaMart":
			name = options.get("metric", "NDCG")
			kept = ("top", "type", "denominator") if name in ("NDCG", "DCG") else ()
		case _:
			return loss

	return Description(
		name, {option: text for option, text in options.items() if option in (*kept, "hints")}
	)


def is_by_class(description: Description, kind: str) -> bool:
	"""Whether the metric has a value for each class."""
	name, form = description.name, description.options.get("type")
	match kind, name:
		case "multiclass", "AUC":
			return form == "OneVsAll"
		case "multiclass", "NormalizedGini" | "PRAUC":
			return True
		case "multiclass" | "multilabel", "Precision" | "Recall" | "F1" | "F":
			return True
		case "multilabel", "Accuracy":
			return form == "PerClass"

	return False


@dataclass(frozen=True)
class Task:
	"""What metrics must fit."""

	loss: Description | object
	# Metric that stands for the loss, if it has a name.
	measure: Description | None
	n_outputs: int
	n_targets: int
	has_classes: bool
	has_weights: bool
	has_groups: bool

	@property
	def kinds(self) -> tuple[str, ...]:
		"""Kinds of targets that the raw scores may be taken to predict."""
		if isinstance(self.loss, Description):
			return KINDS.get(self.loss.name, OF_NUMBERS)
		if self.n_targets > 1:
			return ("multitarget", "multilabel")
		if self.n_outputs > 1:
			return ("multiclass",) if self.has_classes else ()

		return ("regression", "binary", "multitarget")

	def kind_for(self, name: str) -> str:
		"""Kind of targets for which the metric of this ``name`` is computed."""
		if name in UNMEASURED:
			raise ValueError(f"Unsupported metric: {name}")
		for kind in self.kinds:
			if name in METRICS[kind]:
				return kind
		if isinstance(self.loss, Description):
			if name == self.loss.name:
				return (*self.kinds, "")[0]
			raise ValueError(f"metric [{name}] is incompatible with loss [{self.loss.name}]")
		for kind in KINDS.get(name, ()):
			if kind in self.kinds:
				return kind

		raise ValueError(f"The loss defined by the user is incompatible with metric [{name}]")
