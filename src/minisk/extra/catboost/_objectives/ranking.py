"""Losses of rankings by their names."""

from dataclasses import replace

import numpy as np

from minisk._ranking.gains import reciprocals
from minisk.extra.catboost._objectives.groupwise import (
	GroupQuantile,
	GroupSoftmax,
	GroupSquaredError,
	RankingObjective,
)
from minisk.extra.catboost._objectives.label_pairs import max_pairs_of
from minisk.extra.catboost._objectives.objective import MARGIN, WIDEST_MARGIN
from minisk.extra.catboost._objectives.pairwise import LambdaMart, PairLogit, YetiRank
from minisk.extra.catboost._objectives.rank_measures import SwapMeasure, gain_rule
from minisk.extra.catboost._objectives.stochastic import (
	StepMeasure,
	StochasticFilter,
	StochasticRank,
)
from minisk.extra.catboost._settings.descriptions import Description


def ranking_objective_for(loss: Description) -> RankingObjective:
	"""Objective of the ``loss`` of groups, whose options are checked here."""
	match loss.name:
		case "QueryRMSE":
			return GroupSquaredError()
		case "QuerySoftMax":
			return GroupSoftmax(
				loss.real("beta", 1.0, low=0, open_low=True), loss.real("lambda", 0.01, low=0)
			)
		case "GroupQuantile":
			return GroupQuantile(
				loss.real("alpha", 0.5, low=0, high=1),
				loss.real("delta", MARGIN, low=0, high=WIDEST_MARGIN),
			)
		case "PairLogit" | "PairLogitPairwise":
			return PairLogit(max_pairs_of(loss), joins_leaves=loss.name == "PairLogitPairwise")
		case "YetiRank" | "YetiRankPairwise":
			return _yeti_rank(loss)
		case "LambdaMart":
			name = loss.choice("metric", "NDCG", ("NDCG", "DCG", "MRR", "ERR", "MAP"))
			return LambdaMart(
				SwapMeasure(name, gain_rule(loss), cuts=False),
				loss.real("sigma", 1.0, low=0, open_low=True),
				normalizes=loss.flag("norm", default=True),
			)
		case "StochasticFilter":
			return StochasticFilter(
				loss.real("sigma", 1.0, low=0, open_low=True),
				loss.integer("num_estimations", 1, low=1),
			)
		case "StochasticRank":
			return _stochastic_rank(loss)
		case _:
			raise ValueError(f"{loss.name} loss is not supported")


def _yeti_rank(loss: Description) -> YetiRank:
	modes = ("Classic", "DCG", "NDCG", "MRR", "ERR", "MAP")
	mode = loss.choice("mode", "Classic", modes)
	measure = SwapMeasure(mode, gain_rule(loss, prefix="dcg_"), cuts=True)

	return YetiRank(
		None if mode == "Classic" else measure,
		loss.integer("permutations", 10, low=1),
		loss.choice("noise", "Gumbel", ("Gumbel", "Gauss", "No")),
		loss.real("noise_power", 1.0),
		loss.limit("num_neighbors", 1),
		loss.real("decay", 0.85, low=0, high=1),
		joins_leaves=loss.name == "YetiRankPairwise",
	)


def _stochastic_rank(loss: Description) -> StochasticRank:
	if "metric" not in loss.options:
		raise ValueError("StochasticRank requires metric param")

	name = loss.choice("metric", "", ("NDCG", "DCG", "PFound", "ERR", "MRR", "FilteredDCG"))
	rule = gain_rule(loss, denominator="Position" if name == "FilteredDCG" else "LogPosition")
	if name in ("ERR", "MRR"):
		rule = replace(rule, discount=reciprocals)
	elif name == "PFound":
		rule = replace(rule, discount=np.ones_like)
	decay = loss.real("decay", 0.85, low=0, high=1)

	return StochasticRank(
		StepMeasure(name, rule, decay if name == "PFound" else 1.0),
		loss.real("sigma", 1.0, low=0, open_low=True),
		loss.real("mu", 0.0, low=0),
		loss.real("nu", 0.01, low=0, open_low=True),
		loss.integer("num_estimations", 1, low=1),
	)
