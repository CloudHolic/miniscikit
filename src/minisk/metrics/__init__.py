"""Evaluation metrics and pairwise functions."""

from minisk.metrics._scores import accuracy_score, mean_squared_error
from minisk.metrics.pairwise import euclidean_distances

__all__ = ["accuracy_score", "euclidean_distances", "mean_squared_error"]
