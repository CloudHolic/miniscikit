"""Choice of the way to find every neighbor within a radius."""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from minisk._core.caller import warn_caller
from minisk._core.parameters import check_choice
from minisk._distances.choice import MetricName, as_metric
from minisk._distances.metric import DifferenceMetric
from minisk._neighbors.bounds import Balls, Boxes, NoBounds
from minisk._neighbors.brute import search_all
from minisk._neighbors.nodes import Nodes
from minisk._neighbors.pairs import NeighborPairs, neighbor_pairs
from minisk._neighbors.tree import search_nodes

type Algorithm = Literal["auto", "ball_tree", "kd_tree", "brute"]

BOX_METRICS = ("chebyshev", "cityblock", "euclidean", "l1", "l2", "manhattan", "minkowski")
BALL_METRICS = (
	*BOX_METRICS,
	"braycurtis",
	"canberra",
	"dice",
	"hamming",
	"haversine",
	"jaccard",
	"mahalanobis",
	"rogerstanimoto",
	"russellrao",
	"seuclidean",
	"sokalsneath",
)
# With more features most nodes are near every sample, and comparing all pairs is faster.
MAX_FEATURES = {"kd_tree": 6, "ball_tree": 3}


def neighbors_within(
	X: np.ndarray,
	radius: float,
	metric: MetricName,
	parameters: Mapping[str, Any],
	algorithm: Algorithm,
	leaf_size: int,
) -> NeighborPairs:
	"""Every sample with those at most ``radius`` away from it."""
	check_choice("algorithm", algorithm, ("auto", "ball_tree", "kd_tree", "brute"))
	measure = as_metric(metric, parameters, X.shape[1], X)
	trees = _possible_trees(metric, parameters)

	if algorithm == "auto":
		# A given function may break the triangle inequality that a ball tree relies on.
		safe = trees and measure.obeys_triangle and not callable(metric)
		fast = safe and X.shape[1] <= MAX_FEATURES[trees[0]]
		algorithm = trees[0] if fast else "brute"
	elif algorithm != "brute" and algorithm not in trees:
		raise ValueError(f"algorithm={algorithm!r} does not support metric={metric!r} as given")

	prepared = measure.prepare(X)
	if algorithm == "brute":
		return neighbor_pairs(search_all(measure, prepared, radius), len(X))

	nodes = Nodes(prepared.astype(np.float64, copy=False), leaf_size)
	if algorithm == "kd_tree" and isinstance(measure, DifferenceMetric):
		bounds = Boxes(measure, prepared, nodes)
	else:
		bounds = Balls(measure, prepared, nodes) if measure.obeys_triangle else NoBounds()

	return neighbor_pairs(search_nodes(measure, prepared, radius, nodes, bounds), len(X))


def _possible_trees(
	metric: MetricName, parameters: Mapping[str, Any]
) -> tuple[Literal["ball_tree", "kd_tree"], ...]:
	"""Trees that support the metric, the fastest first."""
	if callable(metric):
		return ("ball_tree",)
	if metric == "minkowski" and parameters.get("p", 2) < 1:
		warn_caller(
			"The Minkowski distance breaks the triangle inequality if p < 1, "
			"so every pair of samples is compared",
			UserWarning,
		)
		return ()
	if metric in BOX_METRICS and "w" not in parameters:
		return ("kd_tree", "ball_tree")

	return ("ball_tree",) if metric in BALL_METRICS else ()
