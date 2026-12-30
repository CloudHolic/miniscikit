"""Leaf estimation, starting value and sampling that each loss allows and uses by default."""

from dataclasses import dataclass, replace

from minisk.extra.catboost._settings.ctr_descriptions import DEFAULT_CTRS
from minisk.extra.catboost._settings.descriptions import Description


@dataclass(frozen=True)
class LossTraits:
	"""What the parameters may be and are by default when a loss is trained."""

	classifies: bool = False
	# Whether there is an output for each class.
	by_class: bool = False
	# Whether the labels are 0 and 1, rather than probabilities or numbers of the classes.
	binary_labels: bool = False
	# Default number of steps of a long training, None where the method can't be used.
	newton_steps: int | None = 1
	gradient_steps: int | None = 1
	has_exact_leaves: bool = False
	# Whether training starts from the average by default, None where it can't.
	starts_from_average: bool | None = None
	samples_by_bayesian: bool = False
	multiple_targets: bool = False
	# Whether the samples are compared inside their groups.
	ranks: bool = False
	# Whether the pairs between the leaves settle the values of all of them together.
	joins_leaves: bool = False
	prefers_gradient: bool = False
	# Whether steps for the leaves can be judged by whether they lower the loss.
	backtracks: bool = True
	l2_leaf_reg: float = 3.0
	one_hot_max_size: int = 2
	ctrs: tuple[str, ...] = DEFAULT_CTRS
	options: tuple[str, ...] = ()

	@property
	def method(self) -> str:
		"""Default leaf estimation method."""
		if self.has_exact_leaves:
			return "Exact"

		return "Gradient" if self.prefers_gradient or self.newton_steps is None else "Newton"


MEDIAN = LossTraits(newton_steps=None, has_exact_leaves=True, starts_from_average=True)
QUANTILE = replace(MEDIAN, options=("alpha", "delta"))
SQUARED = LossTraits(starts_from_average=True, samples_by_bayesian=True, multiple_targets=True)
LABELS = LossTraits(classifies=True, newton_steps=10, gradient_steps=40, multiple_targets=True)
BINARY = replace(
	LABELS, multiple_targets=False, starts_from_average=False, options=("proba_border",)
)
CLASSES = LossTraits(classifies=True, by_class=True, gradient_steps=10, samples_by_bayesian=True)
RANKING = LossTraits(ranks=True, one_hot_max_size=10)
# The step of a loss with a regularization of about 0 is settled by its second derivatives.
UNREGULARIZED = replace(RANKING, backtracks=False, l2_leaf_reg=1e-20)
JOINED = replace(
	RANKING, joins_leaves=True, newton_steps=None, gradient_steps=50, one_hot_max_size=1
)
YETI_OPTIONS = (
	*("mode", "permutations", "decay", "top", "dcg_type", "dcg_denominator"),
	*("noise", "noise_power", "num_neighbors"),
)

LOSSES = {
	"RMSE": LossTraits(starts_from_average=True),
	"MAE": MEDIAN,
	"Quantile": QUANTILE,
	"MultiQuantile": QUANTILE,
	"MAPE": MEDIAN,
	"RMSPE": LossTraits(has_exact_leaves=True, starts_from_average=False),
	"LogCosh": LossTraits(has_exact_leaves=True),
	"LogLinQuantile": LossTraits(newton_steps=None, options=("alpha",)),
	"Lq": LossTraits(options=("q",)),
	"Huber": LossTraits(options=("delta",)),
	"Expectile": LossTraits(newton_steps=5, gradient_steps=10, options=("alpha",)),
	"Poisson": LossTraits(newton_steps=10),
	"Tweedie": LossTraits(options=("variance_power",)),
	"RMSEWithUncertainty": LossTraits(),
	"Cox": LossTraits(),
	"SurvivalAft": LossTraits(multiple_targets=True, options=("dist", "scale")),
	"MultiRMSE": SQUARED,
	"MultiRMSEWithMissingValues": SQUARED,
	"Logloss": replace(BINARY, binary_labels=True),
	"CrossEntropy": BINARY,
	"Focal": LossTraits(
		classifies=True, binary_labels=True, options=("focal_alpha", "focal_gamma")
	),
	"MultiClass": CLASSES,
	"MultiClassOneVsAll": CLASSES,
	"MultiLogloss": replace(LABELS, binary_labels=True),
	"MultiCrossEntropy": LABELS,
	"QueryRMSE": RANKING,
	"QuerySoftMax": replace(
		RANKING,
		newton_steps=10,
		gradient_steps=100,
		prefers_gradient=True,
		options=("beta", "lambda"),
	),
	"GroupQuantile": replace(
		RANKING, newton_steps=None, has_exact_leaves=True, options=("alpha", "delta")
	),
	"PairLogit": replace(
		RANKING,
		newton_steps=10,
		gradient_steps=40,
		ctrs=("Counter",),
		options=("max_pairs",),
	),
	"YetiRank": replace(UNREGULARIZED, gradient_steps=None, options=YETI_OPTIONS),
	"PairLogitPairwise": replace(
		JOINED, l2_leaf_reg=5.0, ctrs=("Counter",), options=("max_pairs",)
	),
	"YetiRankPairwise": replace(
		JOINED, gradient_steps=1, backtracks=False, l2_leaf_reg=1e-20, options=YETI_OPTIONS
	),
	"LambdaMart": replace(
		UNREGULARIZED, options=("metric", "sigma", "norm", "top", "type", "denominator")
	),
	"StochasticFilter": replace(
		RANKING, newton_steps=None, gradient_steps=100, options=("sigma", "num_estimations")
	),
	"StochasticRank": replace(
		RANKING,
		newton_steps=None,
		backtracks=False,
		options=(
			*("metric", "sigma", "mu", "nu", "num_estimations"),
			*("top", "type", "denominator", "decay"),
		),
	),
}

CLASSIFYING = {name: traits for name, traits in LOSSES.items() if traits.classifies}
MULTICLASS = [name for name, traits in CLASSIFYING.items() if traits.by_class]
MULTILABEL = [name for name, traits in CLASSIFYING.items() if traits.multiple_targets]
# Losses whose labels are probabilities.
PROBABILITY = [
	name for name, traits in CLASSIFYING.items() if not traits.binary_labels and not traits.by_class
]


def is_ranking(loss_name: str | None) -> bool:
	"""Whether the loss of this name compares the samples of each group."""
	return loss_name in LOSSES and LOSSES[loss_name].ranks


def traits_of(loss: Description) -> LossTraits:
	"""Traits of the ``loss``, after a check of its name and the names of its options."""
	if loss.name == "QueryCrossEntropy":
		raise ValueError("QueryCrossEntropy loss function is not supported for CPU learning")
	if loss.name not in LOSSES:
		raise ValueError(f"{loss.name} loss is not supported")

	traits = LOSSES[loss.name]
	loss.check_options((*traits.options, "hints"))
	if loss.name == "Lq" and loss.real("q", low=1) < 2:
		return replace(traits, newton_steps=None)

	return traits
