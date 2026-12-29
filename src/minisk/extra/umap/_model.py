"""Embedding by the layout of a graph of neighbors."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from minisk._core.caller import warn_caller
from minisk._core.estimator import Estimator
from minisk._core.inputs import (
	as_columns,
	as_distances,
	as_feature_names,
	as_flag,
	as_flat,
	as_integer,
	as_mapping,
	as_matrix,
	as_real,
	as_shaped,
	as_vector,
)
from minisk._core.parameters import check_choice
from minisk._core.random import Seed, as_generator
from minisk._distances.choice import MetricName
from minisk._distances.metric import Metric
from minisk._neighbors.nearest import nearest_among, nearest_in_table, nearest_neighbors
from minisk.decomposition import PCA
from minisk.extra.umap._curve import fit_curve
from minisk.extra.umap._graph import Edges, neighbor_edges, symmetrized
from minisk.extra.umap._metrics import as_named_metric, farthest
from minisk.extra.umap._start import spectral_start, stretched
from minisk.extra.umap._targets import with_labels, with_targets
from minisk.extra.umap._training import Forces, train

# Epochs for up to this many samples and for more of them, in fitting and in transforming.
MANY_SAMPLES = 10_000
FIT_EPOCHS = 500, 200
TRANSFORM_EPOCHS = 100, 30
# With no more epochs than this, faint edges are kept as with the default number.
FEW_EPOCHS = 10

INITS = "auto", "spectral", "tswspectral", "pca", "random"

type Finite = bool | Literal["allow-nan"]
type Knn = Sequence[ArrayLike | None]


class UMAP(Estimator):
	"""Place samples in a few dimensions so that their graph of neighbors is kept."""

	embedding_: np.ndarray
	embedding_list_: list[np.ndarray]

	def __init__(
		self,
		n_neighbors: int = 15,
		n_components: int = 2,
		metric: MetricName = "euclidean",
		metric_kwds: Mapping[str, Any] | None = None,
		n_epochs: int | Sequence[int] | None = None,
		learning_rate: float = 1.0,
		init: Literal["auto", "spectral", "tswspectral", "pca", "random"] | np.ndarray = "auto",
		min_dist: float = 0.1,
		spread: float = 1.0,
		set_op_mix_ratio: float = 1.0,
		local_connectivity: float = 1.0,
		repulsion_strength: float = 1.0,
		negative_sample_rate: int = 5,
		a: float | None = None,
		b: float | None = None,
		random_state: Seed = None,
		target_n_neighbors: int = -1,
		target_metric: MetricName = "categorical",
		target_metric_kwds: Mapping[str, Any] | None = None,
		target_weight: float = 0.5,
		transform_seed: Seed = 42,
		unique: bool = False,
		disconnection_distance: float | None = None,
		precomputed_knn: Knn = (None, None, None),
	) -> None:
		self.n_neighbors = n_neighbors
		self.n_components = n_components
		self.metric = metric
		self.metric_kwds = metric_kwds
		self.n_epochs = n_epochs
		self.learning_rate = learning_rate
		self.init = init
		self.min_dist = min_dist
		self.spread = spread
		self.set_op_mix_ratio = set_op_mix_ratio
		self.local_connectivity = local_connectivity
		self.repulsion_strength = repulsion_strength
		self.negative_sample_rate = negative_sample_rate
		self.a = a
		self.b = b
		self.random_state = random_state
		self.target_n_neighbors = target_n_neighbors
		self.target_metric = target_metric
		self.target_metric_kwds = target_metric_kwds
		self.target_weight = target_weight
		self.transform_seed = transform_seed
		self.unique = unique
		self.disconnection_distance = disconnection_distance
		self.precomputed_knn = precomputed_knn

	def fit(
		self, x: ArrayLike, y: ArrayLike | None = None, ensure_all_finite: Finite = True
	) -> Self:
		"""Find the positions of the samples, near those of similar targets if there are any."""
		x = as_matrix(x, copy=True, **_allowed(ensure_all_finite))

		return self._fit(x, y, self._as_init(len(x)))

	def fit_transform(
		self, x: ArrayLike, y: ArrayLike | None = None, ensure_all_finite: Finite = True
	) -> np.ndarray:
		"""Fit to the samples and return their positions."""
		return self.fit(x, y, ensure_all_finite).embedding_

	def transform(self, x: ArrayLike, ensure_all_finite: Finite = True) -> np.ndarray:
		"""Positions of new samples among those of the fitted ones, which stay in place."""
		x = self._as_new_samples(x, **_allowed(ensure_all_finite))
		if np.array_equal(x, self._given, equal_nan=True):
			return self.embedding_

		forces = self._as_forces()
		n_epochs = self._as_epochs(len(x), TRANSFORM_EPOCHS)[-1]
		if self.n_epochs is not None:
			n_epochs //= 3

		start, edges = self._surroundings(x)
		placed, rows = np.unique(edges.rows, return_inverse=True)
		points = np.full(start.shape, np.nan, dtype=np.float32)
		points[placed] = train(
			start[placed],
			replace(edges, rows=rows).without_faint(max(n_epochs, 1)),
			replace(forces, learning_rate=forces.learning_rate / 4),
			epochs=[n_epochs],
			rng=as_generator(self.transform_seed),
			fixed=self.embedding_[self._placed],
		)[0]

		return points

	def update(self, x: ArrayLike, ensure_all_finite: Finite = True) -> None:
		"""Add samples to the fitted ones and continue the layout with all of them."""
		x = self._as_new_samples(x, **_allowed(ensure_all_finite))
		if self._supervised:
			raise ValueError("A model fitted with targets cannot be updated without them")
		if self.metric == "precomputed" or self.precomputed_knn[0] is not None:
			raise ValueError("Precomputed distances do not cover the samples to add")

		start = np.concatenate([self.embedding_, self._surroundings(x)[0]])
		# A sample that had no neighbors may have some among the new ones.
		missing = np.isnan(start)
		start[missing] = as_generator(self.random_state).uniform(
			np.nanmin(start), np.nanmax(start), np.count_nonzero(missing)
		)
		self._fit(np.concatenate([self._given, x]), None, start)

	def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
		"""Output feature names, which are ``umap0``, ``umap1``, ..."""
		self._check_fitted()
		as_feature_names(input_features, self.n_features_in_)

		return np.array([f"umap{i}" for i in range(self.embedding_.shape[1])], dtype=object)

	def _fit(self, given: np.ndarray, y: ArrayLike | None, init: str | np.ndarray) -> Self:
		n_components = as_integer("n_components", self.n_components, low=1)
		forces = self._as_forces()
		rng = as_generator(self.random_state)

		x, first, copies = given, np.arange(len(given)), np.arange(len(given))
		if as_flag("unique", self.unique):
			if self.metric == "precomputed":
				raise ValueError('unique=True needs samples, but metric="precomputed" has none')
			x, first, copies = np.unique(given, axis=0, return_index=True, return_inverse=True)

		epochs = self._as_epochs(len(x), FIT_EPOCHS)
		edges = self._sample_edges(x)
		if y is not None:
			edges = self._with_targets(edges, y, first, len(given))
		n_drawn = epochs[-1] if epochs[-1] > FEW_EPOCHS else _by_size(len(x), FIT_EPOCHS)
		edges = edges.without_faint(n_drawn)

		# A sample without neighbors has no place, unless it is the only one.
		placed = np.unique(edges.rows) if len(x) > 1 else np.zeros(1, dtype=np.intp)
		if len(placed) < len(x):
			warn_caller(
				f"{len(x) - len(placed)} samples have no neighbors, so their positions are NaN",
				RuntimeWarning,
			)

		embeddings = np.full((len(epochs), len(x), n_components), np.nan, dtype=np.float32)
		if len(placed) > 0:
			edges, origins = edges.among(placed), first[placed]
			if isinstance(init, str):
				points = self._start(init, given, origins, edges, n_components, rng)
			else:
				points = init[origins]
			embeddings[:, placed] = train(
				stretched(points, rng), edges, forces, epochs=epochs, rng=rng
			)

		self.embedding_list_ = list(embeddings[:, copies])
		self.embedding_ = self.embedding_list_[-1]
		self.n_features_in_ = given.shape[1]
		self._given = given
		self._placed = first[placed]
		self._supervised = y is not None

		return self

	def _sample_edges(self, x: np.ndarray) -> Edges:
		n_neighbors = as_integer("n_neighbors", self.n_neighbors, low=2)
		mix = as_real("set_op_mix_ratio", self.set_op_mix_ratio, low=0, high=1)
		connectivity = as_real("local_connectivity", self.local_connectivity, low=0)
		metric = self._as_metric(x.shape[1])
		if n_neighbors >= len(x):
			warn_caller(
				f"n_neighbors={n_neighbors} needs more samples than {len(x)}, so it is lowered",
				RuntimeWarning,
			)
			n_neighbors = max(len(x) - 1, 2)

		if self.precomputed_knn[0] is not None:
			neighbors, distances = _as_knn(self.precomputed_knn, len(x), n_neighbors)
		elif len(x) == 1:
			neighbors, distances = np.zeros((1, 2), dtype=np.intp), np.zeros((1, 2))
		elif metric is None:
			table = as_distances(np.where(np.isnan(x), np.inf, x), allow_infinity=True)
			neighbors, distances = _with_self(nearest_in_table(table, n_neighbors - 1))
		else:
			neighbors, distances = _with_self(nearest_neighbors(x, n_neighbors - 1, metric))

		distances = self._cut(distances)
		edges = neighbor_edges(neighbors, distances, len(x), connectivity=connectivity)

		return symmetrized(edges.where(edges.rows != edges.columns), mix)

	def _with_targets(
		self, edges: Edges, y: ArrayLike, chosen: np.ndarray, n_samples: int
	) -> Edges:
		"""Edges of the ``chosen`` samples combined with those of their targets."""
		weight = as_real("target_weight", self.target_weight, low=0, high=1)
		keywords = as_mapping("target_metric_kwds", self.target_metric_kwds)
		if self.target_metric == "categorical":
			if keywords:
				raise ValueError('target_metric="categorical" needs no target_metric_kwds')
			return with_labels(edges, as_vector(as_flat(y), n_samples)[chosen], weight)

		targets = as_columns(y)
		if len(targets) != n_samples:
			raise ValueError(f"x has {n_samples} samples, but y has {len(targets)}")
		metric = as_named_metric("target_metric", self.target_metric, keywords, targets.shape[1])
		n_neighbors = self.target_n_neighbors
		if n_neighbors == -1:
			n_neighbors = self.n_neighbors
		n_neighbors = as_integer("target_n_neighbors", n_neighbors, low=2)
		if len(chosen) == 1:
			return edges

		n_neighbors = min(n_neighbors, max(len(chosen) - 1, 2))
		found = _with_self(nearest_neighbors(targets[chosen], n_neighbors - 1, metric))
		similar = neighbor_edges(*found, len(chosen), connectivity=1)

		return with_targets(edges, similar.where(similar.rows != similar.columns), weight)

	def _surroundings(self, x: np.ndarray) -> tuple[np.ndarray, Edges]:
		"""Mean positions of the neighbors of new samples, and the edges to these."""
		if len(self._placed) == 0:
			raise ValueError("None of the fitted samples has a position")

		count = min(as_integer("n_neighbors", self.n_neighbors, low=2), len(self._placed))
		connectivity = as_real("local_connectivity", self.local_connectivity, low=0)
		metric = self._as_metric(x.shape[1])
		if metric is None:
			table = np.where(np.isnan(x), np.inf, x)[:, self._placed]
			neighbors, distances = nearest_in_table(table, count, among_others=False)
		else:
			fitted = self._given[self._placed]
			neighbors, distances = nearest_among(x, fitted, count, metric)

		# Without itself among its neighbors, a sample has one fewer that must be connected.
		edges = neighbor_edges(
			neighbors,
			self._cut(distances),
			len(self._placed),
			connectivity=max(connectivity - 1, 0),
		)

		positions = self.embedding_[self._placed]
		totals = np.bincount(edges.rows, edges.weights, minlength=len(x))
		start = np.full((len(x), positions.shape[1]), np.nan)
		for dimension, values in enumerate(positions.T):
			pulls = edges.weights * values[edges.columns]
			sums = np.bincount(edges.rows, pulls, minlength=len(x))
			np.divide(sums, totals, out=start[:, dimension], where=totals > 0)

		# A sample equal to a fitted one starts at the same place.
		rows, places = np.nonzero(distances == 0)
		start[rows] = positions[neighbors[rows, places]]

		return start, edges

	def _as_metric(self, n_features: int) -> Metric | None:
		"""Distance between samples, or None if the samples are given by their distances."""
		keywords = as_mapping("metric_kwds", self.metric_kwds)
		if self.metric != "precomputed":
			return as_named_metric("metric", self.metric, keywords, n_features)
		if keywords:
			raise ValueError('metric="precomputed" needs no metric_kwds')

		return None

	def _cut(self, distances: np.ndarray) -> np.ndarray:
		"""Distances, infinite where they are too large for neighbors or unknown."""
		if (distances < 0).any():
			raise ValueError("The distances between samples must be non-negative")

		limit = farthest(self.metric)
		if self.disconnection_distance is not None:
			name, given = "disconnection_distance", self.disconnection_distance
			limit = as_real(name, given, low=0, open_low=True, allow_infinity=True)

		return np.where(distances < limit, distances, np.inf)

	def _as_forces(self) -> Forces:
		if self.a is None and self.b is None:
			spread = as_real("spread", self.spread, low=0, open_low=True)
			min_dist = as_real("min_dist", self.min_dist, low=0, high=spread)
			a, b = fit_curve(min_dist, spread)
		elif self.a is None or self.b is None:
			raise ValueError(f"a and b must be given together, got a={self.a} and b={self.b}")
		else:
			a = as_real("a", self.a, low=0, open_low=True)
			b = as_real("b", self.b, low=0, open_low=True)

		return Forces(
			a,
			b,
			learning_rate=as_real("learning_rate", self.learning_rate, low=0, open_low=True),
			repulsion=as_real("repulsion_strength", self.repulsion_strength, low=0),
			negative_rate=as_integer("negative_sample_rate", self.negative_sample_rate, low=1),
		)

	def _as_epochs(self, n_samples: int, defaults: tuple[int, int]) -> list[int]:
		"""Numbers of epochs after which to keep the positions, the largest last."""
		if self.n_epochs is None:
			return [_by_size(n_samples, defaults)]

		given = self.n_epochs if isinstance(self.n_epochs, Sequence) else [self.n_epochs]
		if len(given) == 0:
			raise ValueError("n_epochs must hold at least one number of epochs")

		return sorted({as_integer("n_epochs", number, low=0) for number in given})

	def _as_init(self, n_samples: int) -> str | np.ndarray:
		if isinstance(self.init, str):
			check_choice("init", self.init, INITS)
			return self.init

		n_components = as_integer("n_components", self.n_components, low=1)

		return as_shaped("init", self.init, (n_samples, n_components), np.dtype(np.float64))

	def _start(
		self,
		init: str,
		given: np.ndarray,
		placed: np.ndarray,
		edges: Edges,
		n_components: int,
		rng: np.random.Generator,
	) -> np.ndarray:
		if init == "random":
			return rng.uniform(size=(len(placed), n_components))
		if init == "pca":
			return PCA(n_components).fit_transform(given[placed])

		samples = None if self.metric == "precomputed" else given[placed]

		return spectral_start(edges, samples, n_components, rng)


def _allowed(ensure_all_finite: Finite) -> dict[str, bool]:
	if ensure_all_finite not in (True, False, "allow-nan"):
		raise ValueError(
			f'ensure_all_finite must be a boolean or "allow-nan", got {ensure_all_finite!r}'
		)

	return {
		"allow_nan": ensure_all_finite in (False, "allow-nan"),
		"allow_infinity": ensure_all_finite is False,
	}


def _by_size(n_samples: int, choices: tuple[int, int]) -> int:
	return choices[0] if n_samples <= MANY_SAMPLES else choices[1]


def _with_self(found: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
	"""Neighbors and distances with each sample as the first of its own neighbors."""
	neighbors, distances = found
	own = np.arange(len(neighbors))

	return np.column_stack([own, neighbors]), np.column_stack([np.zeros(len(own)), distances])


def _as_knn(knn: Knn, n_samples: int, n_neighbors: int) -> tuple[np.ndarray, np.ndarray]:
	"""The nearest ``n_neighbors`` of each sample from the given ones."""
	if len(knn) not in (2, 3) or knn[1] is None or (len(knn) == 3 and knn[2] is not None):
		raise ValueError("precomputed_knn must hold neighbors and distances, and then only None")

	neighbors, distances = np.asarray(knn[0]), as_matrix(knn[1], allow_infinity=True)
	if neighbors.shape != distances.shape or len(neighbors) != n_samples:
		raise ValueError(
			f"precomputed_knn must hold two arrays with {n_samples} rows, "
			f"got shapes {neighbors.shape} and {distances.shape}"
		)
	if neighbors.shape[1] < n_neighbors:
		raise ValueError(
			f"precomputed_knn holds {neighbors.shape[1]} neighbors, but {n_neighbors} are needed"
		)
	if neighbors.dtype.kind not in "iu" or (neighbors < 0).any() or (neighbors >= n_samples).any():
		raise ValueError("precomputed_knn must number the neighbors from 0")
	if distances[:, 0].any() or (np.diff(distances) < 0).any():
		raise ValueError("precomputed_knn must start with the sample itself and go by distance")

	return neighbors[:, :n_neighbors], distances[:, :n_neighbors].astype(np.float64)
