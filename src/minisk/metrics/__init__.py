"""Evaluation metrics and pairwise functions."""

from minisk.metrics._roc import roc_auc_score
from minisk.metrics._scores import accuracy_score, mean_squared_error
from minisk.metrics.pairwise import (
	euclidean_distances,
	nan_euclidean_distances,
	pairwise_distances,
	pairwise_kernels,
)

__all__ = [
	"accuracy_score",
	"euclidean_distances",
	"mean_squared_error",
	"nan_euclidean_distances",
	"pairwise_distances",
	"pairwise_kernels",
	"roc_auc_score",
]
