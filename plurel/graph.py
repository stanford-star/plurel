from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import reduce

import numpy as np
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from scipy.special import ndtri
from scipy.stats import rankdata

from plurel.distributions import SPREAD_SPAN, Distribution, Normal, Seasonal

Function = str | Callable[[np.ndarray], np.ndarray]

TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda x: x,
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0) - 0.4,
    "square": lambda x: x**2 - 1.0,
    "step": lambda x: np.where(x > 0.0, 0.8, -0.8),
    "cube": lambda x: np.clip(x, -3.0, 3.0) ** 3 / 9.0,
    "exp": lambda x: np.exp(np.clip(x, -2.5, 2.5)),
    "sigmoid": lambda x: np.tanh(x / 2.0) / 2.0,
    "softplus": lambda x: np.logaddexp(0.0, x) - 0.7,
    "abs": lambda x: np.abs(x) - 0.8,
    "sin": np.sin,
    "log": lambda x: np.sign(x) * np.log1p(np.abs(x)),
    "bump": lambda x: np.exp(-(x**2)) - 0.6,
    "unit": lambda x: ((x >= 0.0) & (x <= 1.0)) - 0.35,
    "sign": np.sign,
    "round": lambda x: np.round(3.0 * x) / 3.0,
    "modulo": lambda x: (3.0 * x) % 1.0 - 0.5,
    "logabs": lambda x: np.log(np.maximum(np.abs(x), 1e-6)) + 0.6,
    "softmax": lambda x: _softmax(x) - 1.0 / x.shape[-1],
    "argmax": lambda x: np.eye(x.shape[-1])[x.argmax(-1)] - 1.0 / x.shape[-1],
    "rank": lambda x: 2.0 * x.argsort(-1).argsort(-1) / max(x.shape[-1] - 1, 1) - 1.0,
}
TRANSFORM_NAMES = tuple(TRANSFORMS)
ROWWISE = ("softmax", "argmax", "rank")

QUADRATIC_CHUNK = 65536  # rows a quadratic edge expands at once: its product is features^2 wide
CHUNK_CELLS = 2**22
TURN = 2.0 * np.pi
COMPOUND_SPAN = 2.5  # the compounding sum is clipped here, so the product stays within decades

REDUCTIONS: dict[str, Callable[[list[np.ndarray]], np.ndarray]] = {
    "sum": lambda terms: reduce(np.add, terms),
    "product": lambda terms: reduce(np.multiply, terms),
    "max": lambda terms: reduce(np.maximum, terms),
    "min": lambda terms: reduce(np.minimum, terms),
    "logsumexp": lambda terms: reduce(np.logaddexp, terms),
    "concat": lambda terms: np.concatenate(terms, axis=1),
    # compounding: the exponential of the clipped sum, centred at zero
    "compound": lambda terms: np.expm1(
        np.clip(reduce(np.add, terms), -COMPOUND_SPAN, COMPOUND_SPAN)
    ),
}


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - x.max(-1, keepdims=True))
    return shifted / shifted.sum(-1, keepdims=True)


@dataclass(frozen=True)
class Power:
    """sign(x)|x|^exponent, or relu(x)^exponent unsigned, on x clipped to 3 and scaled to [-1, 1]."""

    exponent: float
    signed: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.exponent < np.inf:
            raise ValueError("exponent must be positive and finite")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -3.0 if self.signed else 0.0, 3.0)
        return np.sign(clipped) * (np.abs(clipped) / 3.0) ** self.exponent


def _chunks(n: int, width: int) -> Iterator[slice]:
    """Slices of `n` rows, each about `CHUNK_CELLS` cells when a row is `width` wide."""
    step = max(1, CHUNK_CELLS // max(1, width))
    return (slice(start, start + step) for start in range(0, n, step))


def _single(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b in single precision, ignoring floating-point flags."""
    with np.errstate(all="ignore"):
        return _single(a) @ _single(b)


def minkowski(x: np.ndarray, centers: np.ndarray, p: float) -> np.ndarray:
    """Sum over features of |x - center|^p for every row and center, measured from the centers'
    mean; single precision unless p is 2."""
    middle = centers.mean(0)
    centers = centers - middle
    if p == 2.0:
        x = x - middle
        squared = (x**2).sum(1)[:, None] + (centers**2).sum(1) - 2.0 * x @ centers.T
        return np.maximum(squared, 0.0)
    centers, power = _single(centers), np.float32(p)
    out = np.empty((len(x), len(centers)))
    for rows in _chunks(len(x), centers.size):
        gaps = np.abs(_single(x[rows] - middle)[:, None] - centers[None])
        out[rows] = np.power(gaps, power, out=gaps).sum(-1)
    return out


def apply_transform(transform: Function, x: np.ndarray) -> np.ndarray:
    return transform(x) if callable(transform) else TRANSFORMS[transform](x)


def normal_scores(x: np.ndarray) -> np.ndarray:
    """Normal quantiles of each column's average ranks; a constant column is zero."""
    if not len(x):
        return x
    return ndtri((rankdata(x, axis=0) - 0.5) / len(x))


def standardize(x: np.ndarray) -> np.ndarray:
    """Zero mean and unit deviation per column; a constant column is zero."""
    if not len(x):
        return x
    centered = x - x.mean(0)
    centered = centered - centered.mean(0)
    deviation = centered.std(0)
    return centered / np.where(deviation > 0.0, deviation, 1.0)


def level_edges(latent: np.ndarray, probabilities: tuple[float, ...]) -> np.ndarray:
    """The latent's own quantiles at the cumulative shares; a single row has none to speak of."""
    if latent.size == 1:
        raise ValueError("levels are quantiles of a draw's rows: draw at least two")
    cuts = np.clip(np.cumsum(probabilities)[:-1], 0.0, 1.0)
    return np.quantile(latent, cuts) if latent.size else np.array([])


def bin_levels(latent: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Each value's level; a value on an edge takes the lower one."""
    return np.digitize(latent, edges, right=True)


def _check_probabilities(probabilities: tuple[float, ...] | None, size: int) -> None:
    if probabilities is None:
        return
    if len(probabilities) != size:
        raise ValueError("one probability per level")
    if min(probabilities) <= 0 or not np.isclose(sum(probabilities), 1.0):
        raise ValueError("probabilities must be positive and sum to one")


def _uniform(size: int) -> tuple[float, ...]:
    return (1.0 / size,) * size


def _draw(distribution: Distribution, n: int, rng: np.random.Generator, dim: int) -> np.ndarray:
    if hasattr(distribution, "sample_rows"):
        return distribution.sample_rows(n, dim, rng)
    return np.stack([distribution.sample(n, rng) for _ in range(dim)], axis=1)


@dataclass(frozen=True)
class Edge:
    """One parent's contribution to a node; the tail is a node name or a crossing reference."""

    parent: Hashable
    dim = 1

    def apply(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class LinearEdge(Edge):
    weight: float = 1.0
    transform: Function = "identity"
    dim: int = 1

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.weight * apply_transform(self.transform, x)


@dataclass(frozen=True)
class ReadEdge(Edge):
    """A parent's block as it is, or one slot of it."""

    dim: int = 1
    slot: int | None = None

    def apply(self, x: np.ndarray) -> np.ndarray:
        return x if self.slot is None else x[:, [self.slot]]


@dataclass(frozen=True)
class LookupEdge(Edge):
    values: tuple[float, ...]
    probabilities: tuple[float, ...] | None = None
    edges: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.values) < 2:
            raise ValueError("at least two level values")
        _check_probabilities(self.probabilities, len(self.values))
        if self.edges is not None and len(self.edges) != len(self.values) - 1:
            raise ValueError("edges are one fewer than the values")

    def apply(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] != 1:
            raise ValueError("a lookup reads a one-dimensional parent")
        edges = self.edges
        if edges is None:
            edges = level_edges(x, self.probabilities or _uniform(len(self.values)))
        return np.asarray(self.values)[bin_levels(x, edges)]


@dataclass(frozen=True)
class LevelEdge(Edge):
    """An effect per level of a categorical parent's code node, zero for a level it leaves out or
    a row with none; `bound` lines the effects up with the parent's levels."""

    effects: tuple[tuple[object, float], ...]
    values: tuple[float, ...] = ()

    def bound(self, levels: tuple[object, ...]) -> "LevelEdge":
        given = dict(self.effects)
        if unknown := set(given) - set(levels):
            raise ValueError(f"effects name unknown levels {sorted(map(str, unknown))}")
        return replace(self, values=tuple(float(given.get(level, 0.0)) for level in levels))

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.append(self.values, 0.0)[x.astype(np.int64)]


@dataclass(frozen=True)
class MatrixEdge(Edge):
    matrix: np.ndarray

    @property
    def dim(self) -> int:
        return self.matrix.shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        return x @ self.matrix


@dataclass(frozen=True)
class NearestEdge(Edge):
    """The nearest center under the p-norm: one-hot over centers, or its row of `values`."""

    centers: np.ndarray
    values: np.ndarray | None = None
    p: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 < self.p < np.inf:
            raise ValueError("p must be positive and finite")
        if self.centers.ndim != 2 or self.values is not None and self.values.ndim != 2:
            raise ValueError("centers and values must be matrices")
        if self.values is not None and len(self.values) != len(self.centers):
            raise ValueError("one row of values per center")

    @property
    def dim(self) -> int:
        return len(self.centers) if self.values is None else self.values.shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        if 1.0 <= self.p != 2.0:
            nearest = cKDTree(self.centers).query(x, p=self.p)[1]
        else:
            nearest = minkowski(x, self.centers, self.p).argmin(1)
        return np.eye(len(self.centers))[nearest] if self.values is None else self.values[nearest]


@dataclass(frozen=True)
class QuantileEdge(Edge):
    """Each row's level among its parent's own quantiles at the cumulative shares, which is how
    a binned column codes the same latent, as that level's row of `values`."""

    probabilities: tuple[float, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.values, np.ndarray) or self.values.ndim != 2:
            raise ValueError("values must be a matrix, one row per level")
        _check_probabilities(self.probabilities, len(self.values))

    @property
    def dim(self) -> int:
        return self.values.shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        latent = x[:, 0]
        return self.values[bin_levels(latent, level_edges(latent, self.probabilities))]


@dataclass(frozen=True)
class SeasonEdge(Edge):
    """The season at each row's time, its one-wide parent in epoch seconds, along `direction`."""

    season: Seasonal
    direction: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.direction or not np.isfinite(self.direction).all():
            raise ValueError("direction must be non-empty and finite")

    @property
    def dim(self) -> int:
        return len(self.direction)

    def apply(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] != 1:
            raise ValueError("a season reads a one-wide time")
        return self.season.values(x[:, 0])[:, None] * np.asarray(self.direction)


@dataclass(frozen=True)
class SoftClusterEdge(Edge):
    """Soft assignment to centers, softmax of -log(scale) - (p-distance / scale)^q, mixed by weights."""

    centers: np.ndarray
    scales: np.ndarray
    weights: np.ndarray
    p: float = 2.0
    q: float = 2.0

    def __post_init__(self) -> None:
        if not self.centers.ndim == self.weights.ndim == 2 or self.scales.ndim != 1:
            raise ValueError("centers and weights must be matrices, scales a vector")
        if not len(self.centers) == len(self.scales) == len(self.weights):
            raise ValueError("one scale and one row of weights per center")
        if not (self.scales > 0).all() or not (0.0 < self.p < np.inf and 0.0 < self.q < np.inf):
            raise ValueError("scales, p and q must be positive")

    @property
    def dim(self) -> int:
        return self.weights.shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        distance = minkowski(x, self.centers, self.p) ** (1.0 / self.p)
        logits = -np.log(self.scales) - (distance / self.scales) ** self.q
        return _softmax(logits) @ self.weights


@dataclass(frozen=True)
class ProductEdge(Edge):
    """The elementwise product of two edges on the same parent."""

    first: Edge
    second: Edge

    def __post_init__(self) -> None:
        if not self.first.parent == self.second.parent == self.parent:
            raise ValueError("both edges read the product's parent")
        if self.first.dim != self.second.dim:
            raise ValueError("both edges give the same width")

    @property
    def dim(self) -> int:
        return self.first.dim

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.first.apply(x) * self.second.apply(x)


@dataclass(frozen=True)
class MLPEdge(Edge):
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...] | None = None
    activations: tuple[Function, ...] | None = None

    def __post_init__(self) -> None:
        if not self.weights or any(
            a.shape[1] != b.shape[0] for a, b in zip(self.weights, self.weights[1:])
        ):
            raise ValueError("weights must chain")
        if self.activations is not None and len(self.activations) != len(self.weights) + 1:
            raise ValueError("one activation before each layer and one after the last")

    @property
    def dim(self) -> int:
        return self.weights[-1].shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        depth = len(self.weights)
        activations = self.activations or ("identity",) * (depth + 1)
        biases = self.biases or (0.0,) * depth
        h = apply_transform(activations[0], x)
        for layer, (weight, bias, activation) in enumerate(
            zip(self.weights, biases, activations[1:])
        ):
            mixed = h @ weight + bias if layer == 0 else _product(h, weight) + _single(bias)
            h = apply_transform(activation, _single(mixed))
        return np.asarray(h, dtype=np.float64)


@dataclass(frozen=True)
class TreeEdge(Edge):
    """Oblivious trees averaged; with `standardize` they split the batch-standardized input."""

    split_dims: np.ndarray
    split_points: np.ndarray
    leaves: np.ndarray
    standardize: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        trees, depth = self.split_dims.shape
        if self.split_points.shape != (trees, depth) or self.leaves.shape[:2] != (trees, 2**depth):
            raise ValueError("one split point per split and 2**depth leaves per tree")

    @property
    def dim(self) -> int:
        return self.leaves.shape[2]

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = standardize(x) if self.standardize else x
        used, dims = np.unique(self.split_dims, return_inverse=True)
        x, dims = np.asfortranarray(x[:, used]), dims.reshape(self.split_dims.shape)
        trees, depth = dims.shape
        out = np.zeros((len(x), self.dim))
        for tree in range(trees):
            index = np.zeros(len(x), dtype=np.int64)
            for level in range(depth):
                split = x[:, dims[tree, level]] > self.split_points[tree, level]
                index |= split << level
            out += self.leaves[tree].take(index, axis=0)
        out /= trees
        return out


@dataclass(frozen=True)
class ForestEdge(Edge):
    """Binary trees averaged, node k's children at 2k+1 and 2k+2; a node whose feature is -1 is a
    leaf, and a row reaching it takes its row of `values`."""

    features: np.ndarray
    thresholds: np.ndarray
    values: np.ndarray
    standardize: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.size == 0:
            raise ValueError("features must be a (trees, nodes) array with at least one of each")
        if not np.issubdtype(self.features.dtype, np.integer) or self.features.min() < -1:
            raise ValueError("features must be integers, -1 for a leaf")
        trees, nodes = self.features.shape
        depth = int(np.log2(nodes + 1)) - 1
        if nodes != 2 ** (depth + 1) - 1 or self.thresholds.shape != (trees, nodes):
            raise ValueError("a full binary tree layout: 2**(depth+1)-1 nodes, one threshold each")
        if self.values.ndim != 3 or self.values.shape[:2] != (trees, nodes):
            raise ValueError("one row of values per node")
        if (self.features[:, 2**depth - 1 :] >= 0).any():
            raise ValueError("the last level holds leaves only")
        if not (np.isfinite(self.thresholds).all() and np.isfinite(self.values).all()):
            raise ValueError("thresholds and values must be finite")

    @property
    def dim(self) -> int:
        return self.values.shape[2]

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = standardize(x) if self.standardize else x
        if self.features.max() >= x.shape[1]:
            raise ValueError(f"a split reads feature {self.features.max()} of {x.shape[1]}")
        trees, nodes = self.features.shape
        rows = np.arange(len(x))
        out = np.zeros((len(x), self.dim))
        for tree in range(trees):
            features, thresholds = self.features[tree], self.thresholds[tree]
            node = np.zeros(len(x), dtype=np.int64)
            for _ in range(int(np.log2(nodes + 1)) - 1):
                feature = features[node]
                inner = feature >= 0
                right = x[rows, np.maximum(feature, 0)] > thresholds[node]
                node = np.where(inner, 2 * node + 1 + right, node)
            out += self.values[tree].take(node, axis=0)
        return out / trees


@dataclass(frozen=True)
class FourierEdge(Edge):
    frequencies: np.ndarray
    phases: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        if not self.frequencies.shape[1] == len(self.phases) == self.weights.shape[0]:
            raise ValueError("one phase and one weight row per frequency")

    @property
    def dim(self) -> int:
        return self.weights.shape[1]

    def apply(self, x: np.ndarray) -> np.ndarray:
        out = np.empty((len(x), self.dim))
        for rows in _chunks(len(x), len(self.phases)):
            angles = x[rows] @ self.frequencies + self.phases
            angles -= TURN * np.rint(angles / TURN)
            out[rows] = _product(np.cos(_single(angles)), self.weights)
        return out


@dataclass(frozen=True)
class QuadraticEdge(Edge):
    tensor: np.ndarray
    inputs: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tensor.ndim != 3 or self.tensor.shape[1] != self.tensor.shape[2]:
            raise ValueError("tensor must be (dim, features + 1, features + 1)")
        if self.inputs is not None and len(self.inputs) + 1 != self.tensor.shape[1]:
            raise ValueError("one tensor row per input, plus one for the bias")
        if self.inputs is not None and (
            min(self.inputs, default=0) < 0 or len(set(self.inputs.tolist())) < len(self.inputs)
        ):
            raise ValueError("inputs must be distinct non-negative indices")

    @property
    def dim(self) -> int:
        return self.tensor.shape[0]

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = x if self.inputs is None else x[:, self.inputs]
        x = np.concatenate([x, np.ones((len(x), 1))], axis=1)
        tensor = self.tensor.transpose(1, 0, 2).reshape(x.shape[1], -1)
        out = np.empty((len(x), self.dim))
        for start in range(0, len(x), QUADRATIC_CHUNK):
            rows = x[start : start + QUADRATIC_CHUNK]
            mixed = (rows @ tensor).reshape(len(rows), self.dim, x.shape[1])
            mixed *= rows[:, None, :]
            out[start : start + QUADRATIC_CHUNK] = mixed.sum(-1)
        return out


@dataclass(frozen=True)
class Node:
    """The one node type: a reduction over per-parent edges, plus bias and noise.

    An edge whose tail is a `Foreign`, a `Summary` or a `Recorded` is resolved by the schema; such
    terms add to the signal whatever the reduction. Without edges the node is a root whose value is its noise,
    `dim` wide. With `onehot`
    the node emits the one-hot argmax of its scores; with Gumbel noise that samples the
    class from the softmax of the scores. With `standardize` the signal, the reduction plus
    any terms across keys, is standardized per dimension before noise and bias are added, so
    the noise is relative to a unit-scale signal; with `normal_scores` it is mapped by rank to
    normal quantiles instead, so outliers cannot pin every row to one side of a threshold. `scale`,
    and per dimension `gains`, multiply the signal plus noise before the bias, setting how strongly
    each dimension reaches the children. With a `spread` edge, one wide and reading a node of the
    table, each row's noise is multiplied by the exponential of that edge's clipped value, so its
    size follows that parent: a log-linear scale, heteroscedastic noise.
    """

    edges: Edge | tuple[Edge, ...] = ()
    op: str = "sum"
    bias: tuple[float, ...] | None = None
    onehot: bool = False
    dim: int | None = None
    noise: Distribution | None = field(default_factory=Normal, kw_only=True)
    standardize: bool = field(default=False, kw_only=True)
    normal_scores: bool = field(default=False, kw_only=True)
    gains: tuple[float, ...] | None = field(default=None, kw_only=True)
    scale: float = field(default=1.0, kw_only=True)
    spread: Edge | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.edges, Edge):
            object.__setattr__(self, "edges", (self.edges,))
        if isinstance(self.op, Edge):
            raise ValueError("several edges go in one tuple: Node((first, second))")
        if self.op not in REDUCTIONS:
            raise ValueError(f"op must be one of {tuple(REDUCTIONS)}")
        dims = [edge.dim for edge in self.local]
        if dims:
            derived = sum(dims) if self.op == "concat" else max(dims)
        elif self.bias:
            derived = len(self.bias)
        elif self.dim is None:
            derived = max((edge.dim for edge in self.across), default=1)
        else:
            derived = self.dim
        if self.dim is None:
            object.__setattr__(self, "dim", derived)
        elif self.dim != derived:
            raise ValueError(f"dim {self.dim} does not match the edges or bias, {derived}")
        if self.bias is not None and len(self.bias) != self.dim:
            raise ValueError("one bias per dimension")
        if self.onehot and self.dim < 2:
            raise ValueError("a one-hot node needs at least two classes")
        if self.standardize and self.normal_scores:
            raise ValueError("standardize or normal_scores, not both")
        if self.gains is not None and (len(self.gains) != self.dim or min(self.gains) <= 0):
            raise ValueError("one positive gain per dimension")
        if not 0.0 < self.scale < np.inf:
            raise ValueError("scale must be positive and finite")
        if self.spread is not None and (
            not isinstance(self.spread.parent, str) or self.spread.dim != 1
        ):
            raise ValueError("a spread edge reads a node of the same table and is one wide")
        if self.spread is not None and (self.noise is None or self.onehot):
            raise ValueError("a spread scales the noise of a numeric node: give it noise")

    @property
    def local(self) -> tuple[Edge, ...]:
        return tuple(edge for edge in self.edges if isinstance(edge.parent, str))

    @property
    def across(self) -> tuple[Edge, ...]:
        return tuple(edge for edge in self.edges if not isinstance(edge.parent, str))

    @property
    def parents(self) -> tuple[str, ...]:
        spread = () if self.spread is None else (self.spread,)
        return tuple(dict.fromkeys(edge.parent for edge in self.local + spread))

    def sample_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return _draw(self.noise, n, rng, self.dim) if self.noise else np.zeros((n, self.dim))

    def evaluate(
        self,
        latents: Mapping[Hashable, np.ndarray],
        exogenous: np.ndarray,
        across: np.ndarray | None = None,
    ) -> np.ndarray:
        """The value from the parents' latents, the exogenous term and, if given, the summed
        terms read across keys."""
        terms = [edge.apply(latents[edge.parent]) for edge in self.local]
        signal = REDUCTIONS[self.op](terms) if terms else np.zeros_like(exogenous)
        if across is not None:
            signal = signal + across
        if self.standardize:
            signal = standardize(signal)
        if self.normal_scores:
            signal = normal_scores(signal)
        if self.spread is not None:
            log_scale = self.spread.apply(latents[self.spread.parent])
            exogenous = exogenous * np.exp(np.clip(log_scale, -SPREAD_SPAN, SPREAD_SPAN))
        value = (signal + exogenous) * self.scale
        if self.gains is not None:
            value = value * np.asarray(self.gains)
        if self.bias is not None:
            value = value + np.asarray(self.bias)
        return np.eye(self.dim)[value.argmax(1)] if self.onehot else value


COMPLETE = ("count", "sum")


def _sum(values: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
    out = np.empty((n, values.shape[1]))
    for d in range(values.shape[1]):
        out[:, d] = np.bincount(indices, values[:, d], minlength=n)
    return out


def _mean(values: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
    count = np.bincount(indices, minlength=n)[:, None]
    total = _sum(values, indices, n)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def _extreme(op: np.ufunc, start: float) -> Callable[..., np.ndarray]:
    def aggregate(values: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
        out = np.full((n, values.shape[1]), start)
        op.at(out, indices, values)
        out[np.bincount(indices, minlength=n) == 0] = np.nan
        return out

    return aggregate


AGGREGATES: dict[str, Callable[..., np.ndarray]] = {
    "count": lambda values, indices, n: np.bincount(indices, minlength=n)[:, None].astype(float),
    "sum": lambda values, indices, n: _sum(values, indices, n),
    "mean": _mean,
    "max": _extreme(np.maximum, -np.inf),
    "min": _extreme(np.minimum, np.inf),
}


@dataclass(frozen=True)
class Recorded:
    """Tail of an edge reading what a column's frame holds, in its units, instead of its latent: a
    number, a derived value, or a timestamp in epoch seconds. `fill` is read where there is none, a
    blank or a key pointing at nothing; without one such a row raises."""

    column: str
    fill: float | None = None

    def __post_init__(self) -> None:
        if self.fill is not None and not np.isfinite(self.fill):
            raise ValueError("fill must be finite")

    @property
    def vertex(self) -> "Recorded":
        """The recorded column, whatever is read where it has none."""
        return Recorded(self.column)


@dataclass(frozen=True)
class Foreign:
    """Tail of an edge crossing a key: `node` of the row that `key` points at, or what it records."""

    key: str
    node: str | Recorded


@dataclass(frozen=True)
class Summary:
    """Tail of an edge aggregating, per row, the rows of `table` that point at it through `key`:
    how many, or the `how` of their `node`'s latents. A `Recorded` node aggregates what the rows
    record, skipping blanks as pandas does, so a count is of the recorded rows. `fill` is read where
    nothing is aggregated, needed for mean, max and min."""

    table: str
    key: str
    node: str | Recorded | None = None
    how: str = "count"
    fill: float | None = None

    def __post_init__(self) -> None:
        if self.how not in AGGREGATES:
            raise ValueError(f"how must be one of {tuple(AGGREGATES)}")
        if self.node is None and self.how != "count":
            raise ValueError(f"a {self.how} needs a node to read")
        if self.fill is not None and (self.how in COMPLETE or not np.isfinite(self.fill)):
            raise ValueError("fill is a finite value for mean, max or min only")
        if isinstance(self.node, Recorded) and self.node.fill is not None:
            raise ValueError("a summary skips blanks: give the summary its fill, not the column")


@dataclass(frozen=True)
class History:
    """Tail of an edge reading, per row, the rows of its own table at strictly earlier times that
    point at the same parent through `key`: `node`'s value at the latest of them, plus `decay`
    times its value at the one before, and so on; zero for a row with none or with no parent.
    Earlier rows that share a time count in the order of the rows."""

    key: str
    node: str
    decay: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.node, str):
            raise ValueError("a history reads a node of its own table by name")
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("decay must be in [0, 1)")

    def gather(self, values: np.ndarray, parents: np.ndarray, times: np.ndarray) -> np.ndarray:
        """The decayed sum per row over the earlier rows of its parent, given each row's values,
        parent row (-1 for none) and time."""
        order = np.lexsort((times, parents))
        p, t, x = parents[order], times[order], values[order]
        index = np.arange(len(p))
        new = np.r_[True, p[1:] != p[:-1]]
        start = np.maximum.accumulate(np.where(new, index, 0))
        run = np.maximum.accumulate(np.where(new | np.r_[True, t[1:] != t[:-1]], index, 0))
        summed = lfilter([1.0], [1.0, -self.decay], x, axis=0)
        carried = np.where((start > 0)[:, None], summed[start - 1], 0.0)
        summed -= self.decay ** (index - start + 1.0)[:, None] * carried
        earlier = (run > start) & (p >= 0)
        out = np.zeros_like(values, dtype=float)
        out[order[earlier]] = summed[run[earlier] - 1]
        return out
