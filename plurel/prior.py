from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, fields, replace
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import ndtri

from plurel.columns import DEFAULT_CALENDAR, Column
from plurel.declare import Derived, ForeignKey, PrimaryKey
from plurel.distributions import (
    DAY,
    WEEK,
    YEAR,
    Affine,
    AutoRegressive,
    Ball,
    Beta,
    Bounded,
    Calendar,
    Correlated,
    Cycle,
    Dirichlet,
    Distribution,
    Exponential,
    Gamma,
    Grid,
    Gumbel,
    Laplace,
    LogNormal,
    Mixture,
    NegativeBinomial,
    Normal,
    Pareto,
    Poisson,
    Regimes,
    Seasonal,
    Shocks,
    StudentT,
    TimeSeries,
    Trend,
    Uniform,
)
from plurel.graph import (
    COMPLETE,
    COMPOUND_SPAN,
    Edge,
    Foreign,
    ForestEdge,
    FourierEdge,
    History,
    LinearEdge,
    LookupEdge,
    MatrixEdge,
    MLPEdge,
    NearestEdge,
    Node,
    ProductEdge,
    QuadraticEdge,
    QuantileEdge,
    ReadEdge,
    SeasonEdge,
    SoftClusterEdge,
    Summary,
    TreeEdge,
    apply_transform,
    standardize,
)
from plurel.layouts import (
    BarabasiAlbert,
    ErdosRenyi,
    Layered,
    Parents,
    RandomCauchy,
    RandomTree,
    ReverseRandomTree,
    WattsStrogatz,
)
from plurel.links import AffinityLink, BurstLink, HSBMLink, Link, RandomLink, TreeLink
from plurel.random import (
    Choices,
    IntegersRange,
    LogIntegersRange,
    LogRange,
    Range,
    Seed,
    generator,
)
from plurel.schema import Schema, Table, topological
from plurel.weights import ELEMENTWISE, SAMPLERS, activation, power_law, weights

WORKWEEK = (1.0,) * 5 + (0.3, 0.3)
LEISURE = (0.6,) * 4 + (0.8, 1.0, 1.0)
EVENING_HOURS = (0.2,) * 8 + (0.5,) * 9 + (1.0,) * 5 + (0.4,) * 2
CALENDARS = (
    DEFAULT_CALENDAR,
    replace(DEFAULT_CALENDAR, weekday_weights=WORKWEEK),
    replace(DEFAULT_CALENDAR, weekday_weights=LEISURE, hour_weights=EVENING_HOURS),
    replace(DEFAULT_CALENDAR, hour_weights=(1.0,) * 24),
)
OUTLIERS = Mixture((Normal(), Normal(0.0, 8.0)), (0.97, 0.03))
COARSE = (Grid(2), Grid(3), Grid(5, 0.5), Grid(8, 0.25))
HEAVY = (StudentT(1.0), LogNormal(0.0, 2.0), Pareto(2.0))
FLAT = (Mixture((Normal(-1.5, 0.5), Normal(1.5, 0.5))), Beta(0.5, 0.5))
HIGH_CARDINALITY_SHARE = 0.01
BINARY_SHARE = 0.4
RARE_SHARE = 0.03
RARE_TOP = Range(0.95, 0.999)
SPIKE_TOP = Range(0.2, 0.95)
COUNTS = (
    *(Poisson(mean) for mean in (1.0, 4.0, 15.0, 60.0)),
    *(NegativeBinomial(r, p) for r, p in ((1.0, 0.3), (0.7, 0.05), (2.0, 0.02))),
    *(Affine(Grid(k), (k - 1) / 2.0 + low) for k, low in ((5, 1), (10, 0))),
    Bounded(Normal(), 45.0, 15.0, 18.0, 90.0, 1.0),
)
CODE_SPREAD = LogRange(1.0, 100.0)
HIGH_CARDINALITY = LogIntegersRange(200, 2000)
ZIPF_EXPONENT = Range(0.5, 1.5)
SHARE_CONCENTRATION = LogRange(0.5, 5.0)
SHARE_FLOOR = 0.05
SPARSE_TABLE_SHARE = 0.02
GROUP_COUNT = LogIntegersRange(5, 500)
GROUP_REACH = Range(0.2, 0.8)
GROUP_SLOPE_GAIN = LogRange(0.2, 1.0)
GROUP_EFFECT = LogRange(0.3, 2.0)
SIMPLEX_PARTS = IntegersRange(2, 8)
SIMPLEX_CONCENTRATION = LogRange(0.3, 10.0)
SIMPLEX_REACH = Range(0.2, 0.8)
NESTED_SHARE = 0.5
DRIFT_GAIN = LogRange(0.2, 1.0)
DRIFT_REACH = Range(0.2, 0.8)
DRIFT_CYCLES = LogRange(0.25, 2.0)
DRIFT_TERMS = 3
REGIME_SHARE = 0.8
REGIME_COUNT = IntegersRange(2, 4)
REGIME_SWITCHES = LogRange(1.0, 10.0)
REGIME_LEVEL = LogRange(1.0, 10.0)
REGIME_VOLATILITY = LogRange(1.0, 10.0)
VOLATILITY_FALLING_SHARE = 0.25
SPREAD_SHARE = 0.7
SPREAD_SLOPE = LogRange(0.5, 2.0)
SERIES_SPREAD_SHARE = 0.7
SERIES_SPREAD_SLOPE = LogRange(0.5, 2.0)
CLUSTERED_SHARE = 0.5
CLUSTER_RHO = Range(0.8, 0.99)
CLUSTER_SPREAD = LogRange(0.2, 0.8)
SHOCK_SHARE = 0.7
SPIKE_COUNT = LogRange(1.0, 30.0)
SPIKE_SCALE = LogRange(2.0, 8.0)
STEP_COUNT = LogRange(1.0, 5.0)
STEP_SCALE = LogRange(0.5, 3.0)
CLOCK = TimeSeries(Trend(1.0, 1.0), Cycle(1.0, 0.0), AutoRegressive(0.0, 0.0))
SEASON_PERIODS = (DAY, WEEK, YEAR / 12.0, YEAR)
SEASON_SCALE = LogRange(0.2, 2.0)
SEASON_HARMONICS = IntegersRange(1, 3)
SEASON_EFFECT = LogRange(0.3, 3.0)
SEASON_REACH = Range(0.2, 0.8)
HOLIDAY_SHARE = 0.5
HOLIDAY_COUNT = LogIntegersRange(1, 12)
HOLIDAY_SCALE = LogRange(0.5, 4.0)
SPARSE_COLUMN_SHARE = Range(0.5, 0.8)
SPARSE_OBSERVED = LogRange(0.01, 0.1)
MISSING_BLOCKS = IntegersRange(1, 3)
BLOCK_RATE_SPREAD = 1.0
OWN_VALUE_SHARE = Range(0.0, 0.5)
QUADRATIC_MAX_INPUTS = 20
FEEDBACK_MODES = ("identity", "index", "center", "function")
DISTANCE_P = LogRange(0.5, 4.0)
DISCRETE_CENTERS = LogIntegersRange(2, 255)
CLUSTER_Q = Range(1.0, 2.0)
GP_FEATURES = 256
GP_SHAPE = LogRange(2.0, 20.0)
GP_SCALE = LogRange(0.5, 10.0)
FITTED_BASE = LogIntegersRange(16, 512)
FITTED_DEPTH = IntegersRange(2, 9)
FITTED_TREES = LogIntegersRange(1, 16)
FITTED_TARGETS = ("matrix", "mlp", "gp", "quadratic")
NODE_SCALE = LogRange(0.1, 10.0)
BURST_STRENGTH = LogRange(0.3, 1.5)
BURST_EXCITATION = Range(0.0, 0.9)
BURST_MEMORY = LogRange(1.0, 1000.0)
BURST_ON_SHARE = Range(0.3, 1.0)
BURST_SWITCHING = LogRange(0.03, 1.0)
ENTITY_EFFECT = LogRange(1.0, 4.0)
ENTITY_REACH = Range(0.2, 0.8)
REFERENCE_RATIO = LogRange(1.0, 100.0)
LEAST_ROWS = 10
AUTOREGRESSIVE_DECAY = Range(0.5, 0.99)
POSITIVE = (
    Affine(LogNormal(), loc=1.0),
    Affine(Poisson(3.0), loc=1.0),
    Affine(Gamma(2.0), loc=0.5),
)
DERIVATIONS = ("ratio", "copy", "transform")
COPY_NOISE = LogRange(0.01, 0.3)
WANDER_RHO = Range(0.8, 0.99)
SEASON_RATE = LogRange(0.2, 1.0)
TIME = "time"
LAG_SAME_SHARE = 0.5
LAG_LONGEST = LogRange(0.001, 1.0)
LAG_ALPHA = LogRange(0.05, 2.0)
LAG_BETA = LogRange(1.0, 10.0)
LAG_ZERO_SHARE = Range(0.05, 0.6)
CREATED_FOUNDERS = Range(0.3, 0.6)
CREATED_LATE = Range(0.02, 0.2)
LIFETIME_SPAN = LogRange(0.05, 2.0)
RETURN_CHANCE = LogRange(0.01, 0.3)
LIFE = ("created", "ended", "returns")
READOUT_TRANSFORMS = Choices(
    ("identity", "tanh", "cube", "relu", "step"), (4.0, 1.0, 1.0, 1.0, 1.0)
)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / denominator


def _gain(dim: int, amplitude: float, rng: np.random.Generator) -> Edge:
    """A smooth gain in time per dimension: one plus a few slow cosines of the clock, each at
    `amplitude` over the root of their count."""
    cycles = np.array([DRIFT_CYCLES.draw(rng) for _ in range(DRIFT_TERMS)])
    frequencies = np.r_[0.0, 2.0 * np.pi * cycles][None]
    phases = np.r_[0.0, rng.uniform(0.0, 2.0 * np.pi, DRIFT_TERMS)]
    terms = rng.normal(0.0, amplitude / np.sqrt(DRIFT_TERMS), (DRIFT_TERMS, dim))
    return FourierEdge("clock", frequencies, phases, np.vstack([np.ones((1, dim)), terms]))


def _slopes(
    probabilities: tuple[float, ...], dim: int, amplitude: float, rng: np.random.Generator
) -> Edge:
    """A gain per group and dimension: one plus a normal draw at `amplitude`."""
    gains = 1.0 + rng.normal(0.0, amplitude, (len(probabilities), dim))
    return QuantileEdge("g", probabilities, gains)


def _scale(
    nodes: dict[str, Node],
    share: float,
    amplitude: float,
    gain: Callable[[int, float, np.random.Generator], Edge],
    rng: np.random.Generator,
) -> None:
    """Scale a `share` of the edges into the summing nodes that do not read the group root, at
    least one if any, each by its own drawn `gain`, through a product node `w<node>_<edge>` that
    collects every gain on that edge."""
    inputs = [
        (name, j)
        for name in _summing(nodes)
        for j, edge in enumerate(nodes[name].edges)
        if edge.parent != "g"
    ]
    if not inputs:
        return
    drawn = [pair for pair in inputs if rng.random() < share]
    for name, j in drawn or [inputs[rng.integers(len(inputs))]]:
        edges, product = list(nodes[name].edges), f"w{name}_{j}"
        factor = gain(edges[j].dim, amplitude, rng)
        if product in nodes:
            nodes[product] = replace(nodes[product], edges=nodes[product].edges + (factor,))
            continue
        nodes[product] = Node((edges[j], factor), "product", noise=None)
        edges[j] = ReadEdge(product, dim=edges[j].dim)
        nodes[name] = replace(nodes[name], edges=tuple(edges))


def _zipf(k: int, rng: np.random.Generator) -> np.ndarray:
    """Zipf-like shares of `k` levels in a drawn order."""
    sizes = np.arange(1, k + 1) ** -ZIPF_EXPONENT.draw(rng)
    return rng.permutation(sizes / sizes.sum())


def _bound(
    dims: list[int],
    parents: Parents,
    ops: list[str],
    categorical: np.ndarray,
    reads: np.ndarray,
) -> None:
    """Narrow each numeric node read by k columns to at most k dimensions, summing a concat past that."""
    for i, k in enumerate(reads):
        if categorical[i]:
            continue
        if ops[i] == "concat":
            dims[i] = sum(dims[p] for p in parents[i])
            if k and dims[i] > k:
                ops[i] = "sum"
        if k:
            dims[i] = min(dims[i], int(k))


def _levels(count: Range, rng: np.random.Generator) -> int:
    """Levels of a categorical node or binned column: two, a binary flag, at `BINARY_SHARE` when
    `count` can draw two, else drawn from `count`."""
    return 2 if count.low == 2 and rng.random() < BINARY_SHARE else count.draw(rng)


def _shares(k: int, rare: bool, rng: np.random.Generator) -> np.ndarray:
    """Shares of a binned column's levels: a Dirichlet around Zipf-like shares at a drawn
    concentration, floored at `SHARE_FLOOR` over `k`, then renormalized, or if `rare`, at
    `RARE_SHARE`, a rare event, one level holding 95% to 99.9% of the rows and the others splitting
    the rest."""
    if not rare or rng.random() >= RARE_SHARE:
        shares = np.maximum(
            rng.dirichlet(SHARE_CONCENTRATION.draw(rng) * k * _zipf(k, rng)), SHARE_FLOOR / k
        )
        return shares / shares.sum()
    top = RARE_TOP.draw(rng)
    return rng.permutation(np.append((1.0 - top) * rng.dirichlet(np.ones(k - 1)), top))


def _linear(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    return LinearEdge(parent, float(rng.normal()), str(rng.choice(ELEMENTWISE)), dim=d_in)


def _lookup(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    k = prior.node_class_count.draw(rng)
    probabilities = tuple(float(p) for p in rng.dirichlet(np.ones(k)))
    return LookupEdge(parent, tuple(float(v) for v in rng.normal(size=k)), probabilities)


def _matrix(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    return MatrixEdge(parent, weights(str(rng.choice(tuple(SAMPLERS))), d_in, d_out, rng))


def _nearest(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    return NearestEdge(parent, rng.normal(size=(d_out, d_in)), p=DISTANCE_P.draw(rng))


def _discretize(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    centers = rng.normal(size=(DISCRETE_CENTERS.draw(rng), d_in))
    values = centers @ weights(str(rng.choice(tuple(SAMPLERS))), d_in, d_out, rng)
    return NearestEdge(parent, centers, values, p=DISTANCE_P.draw(rng))


def _cluster(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    m = LogIntegersRange(2, max(16, 2 * d_out)).draw(rng)
    centers = rng.normal(0.0, np.sqrt(2.0), (m, d_in))
    scales = np.exp(rng.uniform() * rng.normal(size=m))
    mix = weights(str(rng.choice(tuple(SAMPLERS))), m, d_out, rng)
    p, q = float(rng.choice((1.0, 2.0))), CLUSTER_Q.draw(rng)
    return SoftClusterEdge(parent, centers, scales, mix, p=p, q=q)


def _gp(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    radius = (1.0 - rng.random((GP_FEATURES, 1))) ** (1.0 / (1.0 - GP_SHAPE.draw(rng))) - 1.0
    if rng.random() < 0.5:
        frequencies = (1.0 - rng.random((GP_FEATURES, d_in))) ** (
            1.0 / (1.0 - GP_SHAPE.draw(rng))
        ) - 1.0
    else:
        directions = rng.normal(size=(GP_FEATURES, d_in))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        mixing = rng.normal(size=(d_in, d_in))
        mixing /= np.linalg.norm(mixing, axis=1, keepdims=True)
        projection = GP_SCALE.draw(rng) * power_law((d_in,), rng)[:, None] * mixing
        frequencies = (radius * directions) @ projection
    phases = rng.uniform(0.0, 2.0 * np.pi, GP_FEATURES)
    out = rng.normal(size=(GP_FEATURES, d_out)) / np.sqrt(GP_FEATURES)
    return FourierEdge(parent, frequencies.T, phases, out)


def _product(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    first, second = (prior.edge(parent, d_in, d_out, False, rng, ("product",)) for _ in range(2))
    return ProductEdge(parent, first, second)


def _mlp(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    hidden = [prior.mlp_hidden_width.draw(rng) for _ in range(prior.mlp_layer_count.draw(rng))]
    widths, gain = [d_in, *hidden, d_out], prior.mlp_weight_scale.draw(rng)
    sampler = str(rng.choice(tuple(SAMPLERS)))
    layers = tuple(gain * weights(sampler, a, b, rng) for a, b in zip(widths, widths[1:]))
    biases = tuple(rng.normal(0.0, 0.5, b) for b in hidden) + (np.zeros(d_out),)
    activations = ("identity", *(activation(rng, width) for width in hidden), "identity")
    return MLPEdge(parent, layers, biases, activations)


def _tree(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    trees, depth = prior.tree_count.draw(rng), prior.tree_depth.draw(rng)
    splits = rng.integers(0, d_in, (trees, depth))
    return TreeEdge(
        parent,
        splits,
        rng.normal(size=(trees, depth)),
        rng.normal(size=(trees, 2**depth, d_out)),
        standardize=True,
    )


def _grow(
    x: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One tree grown as extremely randomized trees grow: each node splits a random feature at a
    uniform point of its rows' range, down to `depth` or a single row; leaves hold mean targets."""
    nodes = 2 ** (depth + 1) - 1
    features, thresholds = np.full(nodes, -1), np.zeros(nodes)
    values = np.zeros((nodes, y.shape[1]))
    members = {0: np.arange(len(x))}
    for node in range(nodes):
        rows = members.pop(node, None)
        if rows is None:
            continue
        values[node] = y[rows].mean(0)
        if node >= 2**depth - 1:
            continue
        feature = int(rng.integers(x.shape[1]))
        low, high = x[rows, feature].min(), x[rows, feature].max()
        threshold = rng.uniform(low, high)
        if not low <= threshold < high:
            continue
        features[node], thresholds[node] = feature, threshold
        right = x[rows, feature] > threshold
        members[2 * node + 1], members[2 * node + 2] = rows[~right], rows[right]
    return features, thresholds, values


def _fitted(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    base = rng.standard_normal((FITTED_BASE.draw(rng), d_in))
    target = BUILDERS[str(rng.choice(FITTED_TARGETS))](prior, parent, d_in, d_out, rng)
    y = standardize(target.apply(base))
    depth, trees = FITTED_DEPTH.draw(rng), FITTED_TREES.draw(rng)
    grown = [_grow(base, y, depth, rng) for _ in range(trees)]
    return ForestEdge(parent, *(np.stack(part) for part in zip(*grown)), standardize=True)


def _fourier(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    frequencies = rng.normal(size=(d_in, prior.fourier_frequency_count)) * rng.uniform(0.5, 3.0)
    phases = rng.uniform(0.0, 2.0 * np.pi, prior.fourier_frequency_count)
    weights = rng.normal(
        0.0, 1.0 / np.sqrt(prior.fourier_frequency_count), (prior.fourier_frequency_count, d_out)
    )
    return FourierEdge(parent, frequencies, phases, weights)


def _quadratic(prior, parent: str, d_in: int, d_out: int, rng: np.random.Generator) -> Edge:
    inputs = np.sort(rng.permutation(d_in)[:QUADRATIC_MAX_INPUTS])
    k = len(inputs)
    scale = 1.0 / (np.sqrt(k) * (k + 1))
    return QuadraticEdge(parent, rng.normal(0.0, scale, (d_out, k + 1, k + 1)), inputs)


BUILDERS = {
    "linear": _linear,
    "lookup": _lookup,
    "matrix": _matrix,
    "nearest": _nearest,
    "mlp": _mlp,
    "tree": _tree,
    "fitted": _fitted,
    "fourier": _fourier,
    "quadratic": _quadratic,
    "discretize": _discretize,
    "cluster": _cluster,
    "gp": _gp,
    "product": _product,
}
FAMILIES = tuple(BUILDERS)
FITS = {
    "product": lambda d_in, d_out, block: not block,
    "linear": lambda d_in, d_out, block: d_in == d_out and not block,
    "lookup": lambda d_in, d_out, block: d_in == d_out == 1 and not block,
    "nearest": lambda d_in, d_out, block: d_out >= 2,
}


def _reparent(edge: Edge, moved: dict[str, str]) -> Edge:
    """`edge` reading the new parent of a moved node, inner edges of a product too."""
    if edge.parent not in moved:
        return edge
    if isinstance(edge, ProductEdge):
        first, second = _reparent(edge.first, moved), _reparent(edge.second, moved)
        return replace(edge, parent=moved[edge.parent], first=first, second=second)
    return replace(edge, parent=moved[edge.parent])


def _warped[P](prior: P, rng: np.random.Generator) -> P:
    """A copy of the prior with every range, choice and nested prior warped."""
    knobs = {
        field.name: getattr(prior, field.name).warp(rng)
        for field in fields(prior)
        if hasattr(getattr(prior, field.name), "warp")
    }
    return replace(prior, **knobs)


@dataclass(frozen=True)
class TablePrior:
    """Random single-table prior.

    Ranges and choices are warped once per table, then drawn per use. A calendar time column
    is added only on request; a schema prior decides it by table role. Nodes standardize their
    signal, so noise, bias and crossing terms are at unit scale.

    Attributes:
        node_count: Nodes in the table's DAG, capped by `node_column_ratio`.
        node_column_ratio: Caps `node_count` at this many nodes per drawn column, rounded up and
            at least two; None leaves it alone.
        node_layouts: DAG generator for the node graph.
        node_width: Latent dimensions of a numeric node; a concat node has its parents' widths
            together, and `column_count` may widen the last node to two. A node that columns read
            is at most as wide as the number of columns reading it; a concat node past that sums
            its parents.
        node_max_width: Widest a concat node may be; one whose parents' widths sum past it
            reduces them with sum instead. Concat widths compound through a DAG with several
            paths (thousands at 16 nodes). None leaves them unbounded.
        node_categorical_share: Share of the nodes that are categorical, one-hot nodes. Skewed
            low and past 0 or 1, so most tables have few categorical columns or none, and a
            minority are mostly or only categorical.
        node_class_count: Classes of a categorical node, and levels of a lookup edge; from at
            least two. While it can draw two, four categorical nodes in ten take two outright, so
            about half are binary.
        node_class_temperature: Softmax temperature of a categorical node with parents in its table
            over its unit-scale scores: near zero takes the argmax, 1 is mostly noise. Its bias,
            Zipf-like log shares in a drawn order plus normal jitter, is scaled by the temperature,
            so one class tends to lead and every class keeps the same odds against the noise at any
            temperature. A categorical root draws its class from the softmax of its bias, at 1,
            also when crossing edges reach it.
        node_ops: Reduction over the edges of a numeric node with several parents.
        node_noise_shapes: Unit-scale shape of a numeric node's noise: normal, heavier-tailed
            (Laplace, Student-t) or skewed (a centred gamma); ``node_noise_std`` scales it.
        node_noise_std: Standard deviation of the noise of a numeric node, relative
            to its standardized signal.
        key_reader_share: Share of the table's nodes that read the edges crossing one key, drawn
            per key; at least one node reads.
        edge_families: Edge family per edge, among those fitting its widths: linear keeps a
            numeric node's width, lookup a width of one, nearest needs at least two outputs, and a
            product of two other families never feeds a categorical node.
        root_noise: Exogenous distribution of a source node.
        root_series_share: Share of the source nodes of a table with a time column that are time
            series over the rows, which a calendar keeps in time order.
        series_trend_alpha: Exponent of the trend of a time series.
        series_trend_scale: Rise of the trend over the rows.
        series_cycle_periods: Periods of the cycle over the rows.
        series_cycle_scale: Amplitude of the cycle.
        series_rho: Autocorrelation of the noise of a time series.
        series_noise_std: Standard deviation of that noise.
        mlp_hidden_width: Hidden width of an MLP edge.
        mlp_layer_count: Hidden layers of an MLP edge.
        mlp_weight_scale: Gain of the weights of an MLP edge over unit-norm weights per output.
        tree_count: Oblivious trees in a tree edge.
        tree_depth: Depth of each oblivious tree.
        fourier_frequency_count: Random Fourier features in a Fourier edge.
        column_count: Observed columns besides the key; by default fixed on a log scale: most
            tables have a few to a few dozen, a thin tail reaches thousands with few causes. Each is
            irrelevant at `column_irrelevant_share`, else takes its own slot of the nodes while
            slots are left, then a drawn numeric node at least two wide; when more columns than
            slots are drawn and no node is that wide, the last node becomes one, numeric even if
            it was categorical. A column of a node that wide reads a random projection of the
            whole node, its gains undone, plus noise, so its columns are correlated and none
            copies another.
        column_irrelevant_share: Share of the columns that are irrelevant: each reads a fresh root
            of a drawn `root_noise`, i.i.d. over the rows, that nothing else reads, no node, key or
            derived column, and is missing only at random; past 0 it puts mass on tables with none.
        column_noise_std: Standard deviation of the noise of a projected column, relative to its
            standardized projection.
        column_marginals: Marginal a numeric column is rank-mapped onto, outside
            `column_heavy_share`; None keeps the latent, a mixture with a wide component gives
            outliers, a `Grid` gives a coarse column of a few ordered levels, and Poisson,
            negative binomial, few-level uniform and clipped normal integer marginals counts.
            Flat ones, uniform, U-shaped beta or two separated modes, are rare.
        column_heavy_share: Share of the numeric columns on a very heavy-tailed marginal instead,
            Cauchy, a lognormal of sigma 2 or a Pareto of shape 2; past 0 it puts mass on
            tables with none, so very heavy tails are an event of some tables, not of every one.
        column_point_mass_share: Share of the numeric columns whose drawn marginal, the latent's
            normal scores if None, is mixed with a point mass at zero of weight 20% to 95%, the
            spikes below those of rare events; past 0 it puts mass on tables with none.
        column_binned_share: Share of the numeric columns that are binned into categories instead;
            past 0 or 1 it puts mass on tables with no binned column or only binned ones.
        column_bin_count: Categories of a binned column, from at least two; one binned column in
            a hundred has 200 to 2,000 categories of Zipf-like shares instead. While it can draw
            two, four in ten of the rest take two outright, so about half are binary flags. Their
            shares are drawn around Zipf-like shares in a drawn order, at a concentration of half to
            five times the categories, so one category tends to lead, and each keeps at least about
            5% of an even share. Three in a hundred of the rest without missingness are rare
            events: a category holds 95% to 99.9% of the rows.
            Three times in four, the first binned column of a node feeds its bin back: the node's
            children read each row's bin, as its index, a center along a drawn direction or a
            random function of that center, instead of the node.
        column_coded_share: Share of the binned columns, the `group` column among them, recorded
            as numbers: distinct integer codes in random order, up to a hundred times as spread as
            the categories.
        column_missing_rate: Missing rate of a column that has missingness, up to mostly empty;
            a block's columns instead take rates within one logit of its first column's draw.
        column_missing_share: Share of the columns that have missingness; past 0 it puts mass on
            tables with none. One table in fifty is sparse instead, unless missingness is off:
            half to four fifths of its columns are one block observed in 1% to 10% of the rows.
        column_missing_structured_share: Share of those columns that join one of one to three
            blocks instead of going missing at random: each column of a block is blank where an
            indicator node reading a drawn node is highest, at its own rate within one logit of a
            rate the block draws, so the blank rows of a block's columns nest and largely overlap.
            Up to half of the blocks, a share drawn per table, go missing by their first column's
            own value instead: the indicator reads that column's latent along a drawn direction, so
            the block is blank where the column is high or low.
        column_derived_share: Share of the numeric columns, copies included and irrelevant ones
            not, that get a derived column besides `column_count`, below 1; past 0 it puts mass on
            tables with none. A third are rank copies, the column's latent plus a little noise, on
            its marginal, a third such copies on a drawn marginal, and a third the column over a
            copy of a numeric column on a positive marginal, whose values are at least 0.5.
        column_simplex_share: Share of the tables with a composition besides `column_count`: a root
            of two to eight Dirichlet shares, recorded as they are in columns `part0`, `part1` and
            on that sum to one per row, never binned, rank-mapped or blanked; a fifth to four
            fifths of the summing nodes, at least one, read it.
        column_group_share: Share of the tables with a `group` column besides `column_count`, half
            of them also a `subgroup` column nested in it; the mechanism differs by group.
        time_calendars: Calendar the time column is drawn from: business hours over flat
            weekdays, a work week, evenings and weekends, or always on. Its end and weights are
            kept; its start, growth, wander, resolution and season are drawn.
        time_span: Days the calendar spans up to its end; a schema prior draws one per database.
        time_growth: Log ratio of the daily event rate at the end of the span over the start.
        time_wander: Standard deviation of the daily log rate around that growth, an AR(1) of
            autocorrelation 0.8 to 0.99, drawn anew per sample: events arrive as a Cox process.
        time_resolutions: Seconds times are rounded down to from the start: unrounded, a minute,
            or a day, the most likely.
        time_drift: Whether a table with a time column drifts: a share of its relations change
            strength along a `clock` root.
        time_seasons: Whether a table with a time column is seasonal: its time series and a share
            of its summing nodes read a season of each row's time, which its event rate follows.
    """

    node_count: Range = LogIntegersRange(2, 32)
    node_column_ratio: float | None = 1.5
    node_layouts: Choices = Choices(
        (
            RandomCauchy(),
            RandomCauchy(2.0),
            BarabasiAlbert(2),
            Layered(3, 0.2),
            ErdosRenyi(0.3),
            ErdosRenyi(0.6),
            Layered(6, 0.1),
            RandomTree(),
            ReverseRandomTree(),
            WattsStrogatz(2),
        )
    )
    node_width: Range = LogIntegersRange(1, 8)
    node_max_width: int | None = 128
    node_categorical_share: Range = Range(-0.4, 1.4, shape=(1.0, 2.0))
    node_class_count: Range = IntegersRange(2, 10)
    node_class_temperature: Range = LogRange(0.2, 1.0)
    node_ops: Choices = Choices(
        ("sum", "product", "max", "min", "logsumexp", "concat", "compound"),
        (6.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0),
    )
    node_noise_std: Range = LogRange(0.001, 2.0)
    node_noise_shapes: Choices = Choices(
        (Normal(), Laplace(scale=0.7), StudentT(4.0, 0.7), Affine(Gamma(2.0), -2.0, 0.7)),
        (4.0, 1.0, 1.0, 1.0),
    )
    key_reader_share: Range = Range(0.3, 1.0)
    edge_families: Choices = Choices(FAMILIES)
    root_noise: Choices = Choices(
        (
            Normal(),
            Uniform(-1.7, 1.7),
            Mixture((Normal(-1.5, 0.5), Normal(1.5, 0.5))),
            Beta(0.5, 0.5, -1.7, 1.7),
            Beta(2.0, 5.0, -1.7, 1.7),
            Exponential(),
            LogNormal(),
            Pareto(2.0),
            Poisson(0.5),
            Poisson(3.0),
            Laplace(scale=0.7),
            StudentT(4.0, 0.7),
            Gamma(2.0, 0.7),
            NegativeBinomial(2.0, 0.4),
        )
    )
    root_series_share: Range = Range(0.0, 0.6)
    series_trend_alpha: Range = Range(0.0, 2.0)
    series_trend_scale: Range = Range(-1.5, 1.5)
    series_cycle_periods: Range = LogRange(1.0, 12.0)
    series_cycle_scale: Range = Range(0.0, 1.0)
    series_rho: Range = Range(0.0, 0.9)
    series_noise_std: Range = LogRange(0.1, 1.0)
    mlp_hidden_width: Range = LogIntegersRange(1, 127)
    mlp_layer_count: Range = LogIntegersRange(1, 3)
    mlp_weight_scale: Range = LogRange(0.1, 3.0)
    tree_count: Range = LogIntegersRange(1, 128)
    tree_depth: Range = IntegersRange(1, 7)
    fourier_frequency_count: int = 16
    column_count: Range = LogIntegersRange(2, 2000, shape=(2.0, 4.0), fixed=True)
    column_irrelevant_share: Range = Range(-1.5, 0.5)
    column_noise_std: Range = LogRange(0.03, 0.5)
    column_marginals: Choices = Choices(
        (
            None,
            Normal(),
            Uniform(),
            LogNormal(),
            Exponential(),
            Laplace(),
            StudentT(4.0),
            Gamma(2.0),
            Affine(LogNormal(), scale=-1.0),
            NegativeBinomial(3.0, 0.4),
            OUTLIERS,
            *COARSE,
            *FLAT,
            *COUNTS,
        ),
        (3.0, 1.0, 0.1, 1.0, 1.0, 0.7, 0.7, 0.7, 0.7, 0.7, 0.5, 0.4, 0.4, 0.4, 0.4, 0.1, 0.1)
        + (0.8,) * len(COUNTS),
    )
    column_heavy_share: Range = Range(-1.0, 0.5)
    column_point_mass_share: Range = Range(-0.3, 0.6)
    column_binned_share: Range = Range(-0.4, 1.1)
    column_bin_count: Range = LogIntegersRange(2, 50)
    column_coded_share: Range = Range(0.0, 1.0)
    column_missing_rate: Range = LogRange(0.01, 0.95)
    column_missing_share: Range = Range(-5.0, 0.6)
    column_missing_structured_share: Range = Range(0.6, 1.0)
    column_derived_share: Range = Range(-0.3, 0.6)
    column_simplex_share: float = 0.02
    column_group_share: float = 0.25
    time_calendars: Choices = Choices(CALENDARS)
    time_span: Range = LogRange(30.0, 7300.0)
    time_growth: Range = Range(-1.0, 3.0)
    time_wander: Range = LogRange(0.3, 2.0)
    time_resolutions: Choices = Choices((None, 60.0, 86400.0), (1.0, 1.0, 2.0))
    time_drift: bool = True
    time_seasons: bool = True

    def __post_init__(self) -> None:
        if min(self.node_class_count.low, self.column_bin_count.low) < 2:
            raise ValueError("node_class_count and column_bin_count start at two")
        weights = self.edge_families.weights or (1.0,) * len(self.edge_families.values)
        weighted = {family for family, w in zip(self.edge_families.values, weights) if w > 0}
        if weighted <= set(FITS):
            raise ValueError(
                "edge_families needs a family that fits any widths, with a positive weight"
            )
        for share in ("column_simplex_share", "column_group_share"):
            if not 0.0 <= getattr(self, share) <= 1.0:
                raise ValueError(f"{share} is a share in [0, 1]")
        for switch in ("time_drift", "time_seasons"):
            if not isinstance(getattr(self, switch), bool):
                raise ValueError(f"{switch} is True or False")
        if self.column_derived_share.high >= 1:
            raise ValueError("column_derived_share must stay below 1, or copies never end")
        if self.node_column_ratio is not None:
            if not 0 < self.node_column_ratio < np.inf:
                raise ValueError("node_column_ratio must be positive and finite")
            if self.node_count.low > max(
                2, np.ceil(self.node_column_ratio * self.column_count.low)
            ):
                raise ValueError("node_count starts above node_column_ratio allows; set it to None")

    def warp(self, rng: np.random.Generator) -> "TablePrior":
        return _warped(self, rng)

    def realize(self, seed: Seed = None, *, time: bool = False) -> Table:
        rng = generator(seed)
        return self.warp(rng).build(rng, time=time)

    def build(self, rng: np.random.Generator, time: bool) -> Table:
        width, n = self.column_count.draw(rng), self.node_count.draw(rng)
        if self.node_column_ratio is not None:
            n = min(n, max(2, int(np.ceil(self.node_column_ratio * width))))
        parents = self.node_layouts.draw(rng).sample(n, rng)
        categorical = rng.random(n) < self.node_categorical_share.draw(rng)
        ops = [
            self.node_ops.draw(rng) if len(parents[i]) > 1 and not categorical[i] else "sum"
            for i in range(n)
        ]
        dims: list[int] = []
        for i in range(n):
            if ops[i] == "concat" and self.node_max_width is not None:
                if sum(dims[p] for p in parents[i]) > self.node_max_width:
                    ops[i] = "sum"
            if categorical[i]:
                dims.append(_levels(self.node_class_count, rng))
            elif ops[i] == "concat":
                dims.append(sum(dims[p] for p in parents[i]))
            else:
                dims.append(self.node_width.draw(rng))
        offered = sum(1 if categorical[i] else dims[i] for i in range(n))
        if width > offered and all(categorical[i] or dims[i] == 1 for i in range(n)):
            categorical[-1], dims[-1] = False, max(self.node_width.draw(rng), 2)
        order = rng.permutation(n)
        observed = rng.integers(1, n + 1)
        slots = self.slots(order[:observed], dims, categorical, rng)
        slots += self.slots(order[observed:], dims, categorical, rng)
        wide = [i for i in range(n) if not categorical[i] and dims[i] > 1]
        sources = self.sources(width, slots, wide, rng)
        _bound(dims, parents, ops, categorical, np.bincount(sources[sources >= 0], minlength=n))
        nodes = {
            f"n{i}": self.node(parents[i], ops[i], dims, i, categorical, rng, time)
            for i in range(n)
        }
        columns = {"id": PrimaryKey()}
        feedback: dict[str, str] = {}
        allowed = self.column_missing_share.high > 0
        sparse = (
            SPARSE_COLUMN_SHARE.draw(rng) if allowed and rng.random() < SPARSE_TABLE_SHARE else 0.0
        )
        blocks: dict[int, str] = {}
        rates: dict[int, float] = {}
        if sparse:
            indicator = self.indicator(nodes, self.driver(dims, rng), rng)
            scarce = self.cut(nodes, indicator, 1.0 - SPARSE_OBSERVED.draw(rng))
        count, own = MISSING_BLOCKS.draw(rng), OWN_VALUE_SHARE.draw(rng)
        read = {parent for node in nodes.values() for parent in node.parents}
        for c, i in enumerate(sources):
            unread = i < 0
            missing: float | str = 0.0
            owned = None
            if sparse and not unread and rng.random() < sparse:
                missing = scarce
            elif rng.random() < self.column_missing_share.draw(rng):
                missing = self.column_missing_rate.draw(rng)
                if not unread and rng.random() < self.column_missing_structured_share.draw(rng):
                    j = int(rng.integers(count))
                    logit = rates.setdefault(j, float(np.log(missing / (1.0 - missing))))
                    logit += rng.uniform(-BLOCK_RATE_SPREAD, BLOCK_RATE_SPREAD)
                    missing = float(1.0 / (1.0 + np.exp(-logit)))
                    if j not in blocks and rng.random() < own:
                        owned = j
                    elif j not in blocks:
                        blocks[j] = self.indicator(nodes, self.driver(dims, rng), rng)
                    if j in blocks:
                        missing = self.cut(nodes, blocks[j], missing)
            if unread:
                root = Node(noise=self.root_noise.draw(rng), standardize=True)
                columns[f"col{c}"] = self.coded(self.observe(root, missing, rng), rng)
                continue
            gains = nodes[f"n{i}"].gains
            column = self.column(i, dims[i], categorical[i], missing, gains, rng)
            if owned is not None:
                edge = MatrixEdge(f"col{c}", rng.normal(size=(column.node.dim, 1)))
                blocks[owned] = self.indicator(nodes, edge, rng)
                column = replace(column, missing=self.cut(nodes, blocks[owned], missing))
            mode = str(rng.choice(FEEDBACK_MODES))
            fed = f"n{i}" in feedback or f"n{i}" not in read
            if column.probabilities is not None and not fed and mode != "identity":
                nodes[f"s{c}"] = column.node
                column = replace(column, node=Node(ReadEdge(f"s{c}"), noise=None))
                nodes[f"f{c}"] = self.feedback(f"s{c}", column.probabilities, dims[i], mode, rng)
                feedback[f"n{i}"] = f"f{c}"
            columns[f"col{c}"] = self.coded(column, rng)
        for name, node in nodes.items():
            if name[0] in "nm" and any(edge.parent in feedback for edge in node.edges):
                nodes[name] = replace(node, edges=tuple(_reparent(e, feedback) for e in node.edges))
        self.spreads(nodes, rng)
        self.derive(columns, rng)
        if rng.random() < self.column_simplex_share:
            columns.update(self.simplex(nodes, rng))
        if rng.random() < self.column_group_share:
            for name, column in self.group(nodes, rng).items():
                columns[name] = self.coded(column, rng)
        if time and self.time_drift:
            self.drift(nodes, rng)
        season = None
        if time and self.time_seasons:
            season = self.seasons(nodes, rng)
        if time:
            columns[TIME] = Column(Node(noise=self.calendar(season, rng)), "timestamp")
        return Table({**nodes, **columns}, time_column=TIME if time else None)

    def node(
        self,
        sources: tuple[int, ...],
        op: str,
        dims: list[int],
        i: int,
        categorical: np.ndarray,
        rng: np.random.Generator,
        time: bool,
    ) -> Node:
        if categorical[i]:
            edges = tuple(self.edge(f"n{p}", dims[p], dims[i], True, rng) for p in sources)
            scale = self.node_class_temperature.draw(rng) if sources else 1.0
            tilt = np.log(_zipf(dims[i], rng))
            bias = tuple(scale * (rng.normal(0.0, 0.5, dims[i]) + tilt))
            return Node(
                edges, bias=bias, onehot=True, noise=Gumbel(scale=scale), normal_scores=True
            )
        if not sources:
            series = time and rng.random() < self.root_series_share.draw(rng)
            noise = self.series(rng) if series else self.root(dims[i], rng)
            return Node(dim=dims[i], noise=noise, standardize=True, **self.reach(dims[i], rng))
        widths = [dims[p] if op == "concat" else dims[i] for p in sources]
        edges = tuple(self.edge(f"n{p}", dims[p], w, False, rng) for p, w in zip(sources, widths))
        noise = Affine(self.node_noise_shapes.draw(rng), scale=self.node_noise_std.draw(rng))
        return Node(edges, op, noise=noise, standardize=True, **self.reach(dims[i], rng))

    def derive(
        self, columns: dict[str, Column | PrimaryKey | Derived], rng: np.random.Generator
    ) -> None:
        """Add the derived columns of `column_derived_share`, named `d0`, `d1` and on."""
        numeric = [
            n
            for n, c in columns.items()
            if isinstance(c, Column) and c.kind == "numeric" and c.node.parents
        ]
        share, start = self.column_derived_share.draw(rng), len(columns)
        for name in numeric:
            if rng.random() >= share:
                continue
            kind = str(rng.choice(DERIVATIONS))
            if kind == "ratio":
                positive = POSITIVE[rng.integers(len(POSITIVE))]
                below = self.duplicate(
                    columns, numeric[rng.integers(len(numeric))], positive, start, rng
                )
                bound = {"numerator": name, "denominator": below}
                doc = "numerator over denominator"
                columns[f"d{len(columns) - start}"] = Derived(_ratio, doc, columns=bound)
                numeric.append(below)
            else:
                same = kind == "copy"
                marginal = columns[name].marginal if same else self.marginal(rng)
                numeric.append(self.duplicate(columns, name, marginal, start, rng))

    def duplicate(
        self,
        columns: dict[str, Column | PrimaryKey | Derived],
        name: str,
        marginal: Distribution | None,
        start: int,
        rng: np.random.Generator,
    ) -> str:
        """Add a rank copy of numeric column `name`: its latent plus a little noise, on `marginal`,
        with its missing rate and mechanism; returns the copy's name."""
        noise = Normal(0.0, COPY_NOISE.draw(rng))
        node = Node(ReadEdge(name), noise=noise, standardize=True)
        copied = f"d{len(columns) - start}"
        columns[copied] = replace(columns[name], node=node, marginal=marginal)
        return copied

    def group(self, nodes: dict[str, Node], rng: np.random.Generator) -> dict[str, Column]:
        """Make the table grouped: a group root whose levels a `group` column records, with Zipf-like
        group sizes, and at `NESTED_SHARE` a `subgroup` column nesting Zipf-like subgroups in each
        group, more in larger groups. At each level, a share of the edges into the summing nodes,
        at least one if any, is scaled by a gain per group, so slopes differ by group, and a share
        of the summing nodes, at least one, is shifted by a random effect per group."""
        counts = sorted(GROUP_COUNT.draw(rng) for _ in range(1 + (rng.random() < NESTED_SHARE)))
        levels = [_zipf(counts[0], rng)]
        if counts[-1] > counts[0]:
            split = 1 + rng.multinomial(counts[-1] - counts[0], levels[0])
            levels.append(np.concatenate([p * _zipf(m, rng) for p, m in zip(levels[0], split)]))
        nodes["g"] = Node(dim=1, standardize=True)
        columns = {}
        for name, shares in zip(("group", "subgroup"), levels):
            probabilities = tuple(float(p) for p in shares)
            share, amplitude = GROUP_REACH.draw(rng), GROUP_SLOPE_GAIN.draw(rng)
            _scale(nodes, share, amplitude, partial(_slopes, probabilities), rng)
            reach, effect = GROUP_REACH.draw(rng), GROUP_EFFECT.draw(rng)
            summing = _summing(nodes)
            shifted = [n for n in summing if rng.random() < reach] or [str(rng.choice(summing))]
            for target in shifted:
                shifts = rng.normal(0.0, effect, (len(probabilities), nodes[target].dim))
                edge = QuantileEdge("g", probabilities, shifts)
                nodes[target] = replace(nodes[target], edges=nodes[target].edges + (edge,))
            columns[name] = Column(
                Node(ReadEdge("g"), noise=None),
                "categorical",
                categories=tuple(f"{name[0]}{j}" for j in range(len(probabilities))),
                probabilities=probabilities,
            )
        return columns

    def simplex(self, nodes: dict[str, Node], rng: np.random.Generator) -> dict[str, Column]:
        """Add a `parts` root of Dirichlet shares at unit scale, recorded on their own scale in
        `part0`, `part1` and on, which sum to one per row; a share of the summing nodes, at least
        one, reads it linearly."""
        parts = SIMPLEX_PARTS.draw(rng)
        shares = Dirichlet(tuple(SIMPLEX_CONCENTRATION.draw(rng) for _ in range(parts)))
        mean, std = shares.mean, shares.std
        gains, bias = tuple(1.0 / std), tuple(-mean / std)
        nodes["parts"] = Node(dim=parts, noise=shares, gains=gains, bias=bias)
        summing, reach = _summing(nodes), SIMPLEX_REACH.draw(rng)
        for target in [n for n in summing if rng.random() < reach] or [str(rng.choice(summing))]:
            edge = MatrixEdge("parts", rng.normal(size=(parts, nodes[target].dim)))
            nodes[target] = replace(nodes[target], edges=nodes[target].edges + (edge,))
        return {
            f"part{j}": Column(
                Node(
                    MatrixEdge("parts", np.eye(parts)[:, [j]] * std[j]),
                    bias=(float(mean[j]),),
                    noise=None,
                ),
                clip=(0.0, 1.0),
            )
            for j in range(parts)
        }

    def coded(self, column: Column, rng: np.random.Generator) -> Column:
        """A binned column, at the coded share, recorded as distinct integer codes in random order."""
        if column.probabilities is None or rng.random() >= self.column_coded_share.draw(rng):
            return column
        k = len(column.probabilities)
        codes = rng.choice(round(k * CODE_SPREAD.draw(rng)), k, replace=False)
        return replace(column, categories=tuple(int(c) for c in codes), numbered=True)

    def drift(self, nodes: dict[str, Node], rng: np.random.Generator) -> None:
        """Make an event table drift: a `clock` root that is each row's place in time, and a share
        of the edges into its summing nodes, at least one if any, scaled by a smooth gain in time,
        so relations change strength over time."""
        nodes["clock"] = Node(dim=1, noise=CLOCK)
        share, amplitude = DRIFT_REACH.draw(rng), DRIFT_GAIN.draw(rng)
        _scale(nodes, share, amplitude, _gain, rng)

    def seasons(self, nodes: dict[str, Node], rng: np.random.Generator) -> Seasonal:
        """Make an event table seasonal: its time series and a share of its summing nodes, at least
        one, read one season of each row's time, each along its own direction. A time series
        moves to a raw root `r…` that its node reads, with the season, standardized, so children
        read it at unit scale; another node that read nothing keeps the season unstandardized.
        Returns the season."""
        season = self.season(rng)
        series = [
            n for n, node in nodes.items() if n[0] == "n" and isinstance(node.noise, TimeSeries)
        ]
        reach, summing = SEASON_REACH.draw(rng), _summing(nodes)
        drawn = [n for n in summing if n not in series and rng.random() < reach]
        for name in series + drawn or [str(rng.choice(summing))]:
            node = nodes[name]
            direction = rng.normal(0.0, SEASON_EFFECT.draw(rng), node.dim)
            edge = SeasonEdge(TIME, season, tuple(float(d) for d in direction))
            if name in series:
                nodes[f"r{name[1:]}"] = Node(dim=node.dim, noise=node.noise)
                raw = ReadEdge(f"r{name[1:]}", dim=node.dim)
                nodes[name] = replace(
                    node, edges=(raw, *node.edges, edge), noise=None, standardize=True
                )
            else:
                nodes[name] = replace(
                    node,
                    edges=node.edges + (edge,),
                    standardize=bool(node.edges) and node.standardize,
                )
        return season

    def spreads(self, nodes: dict[str, Node], rng: np.random.Generator) -> None:
        """Give a share of the numeric drawn nodes that read others noise whose spread follows one
        of their parents."""
        for name, node in nodes.items():
            if name[0] == "n" and node.parents and not node.onehot and node.noise is not None:
                if rng.random() < SPREAD_SHARE:
                    parent = str(rng.choice(node.parents))
                    nodes[name] = replace(node, spread=self.spread(nodes[parent], parent, rng))

    def spread(self, parent: Node, name: str, rng: np.random.Generator) -> MatrixEdge:
        """A log noise scale a drawn slope times a unit direction of the parent `name`, its gains
        and scale undone."""
        direction = rng.normal(size=parent.dim)
        direction *= SPREAD_SLOPE.draw(rng) / np.linalg.norm(direction) / parent.scale
        return MatrixEdge(name, (direction / np.asarray(parent.gains or 1.0))[:, None])

    def season(self, rng: np.random.Generator) -> Seasonal:
        """Cycles at a drawn subset of day, week, month and year, each with up to three harmonics
        and a random phase, and half the time a step on a few days of the year."""
        present = rng.random(len(SEASON_PERIODS)) < 0.5
        present[rng.integers(len(SEASON_PERIODS))] = True
        periods, scales = [], []
        for period in np.asarray(SEASON_PERIODS)[present]:
            scale = SEASON_SCALE.draw(rng)
            for k in range(1, SEASON_HARMONICS.draw(rng) + 1):
                periods.append(float(period / k))
                scales.append(scale / k)
        phases = tuple(float(p) for p in rng.uniform(0.0, 2.0 * np.pi, len(periods)))
        if rng.random() >= HOLIDAY_SHARE:
            return Seasonal(tuple(periods), tuple(scales), phases)
        days = rng.choice(365, HOLIDAY_COUNT.draw(rng), replace=False)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return Seasonal(
            tuple(periods),
            tuple(scales),
            phases,
            tuple(int(d) for d in np.sort(days)),
            sign * HOLIDAY_SCALE.draw(rng),
        )

    def feedback(
        self,
        source: str,
        probabilities: tuple[float, ...],
        dim: int,
        mode: str,
        rng: np.random.Generator,
    ) -> Node:
        """What a binned column's node feeds its children instead of itself: each row's bin as its
        index, a center along a drawn direction, or a random function of that center."""
        index = np.arange(len(probabilities)) - (len(probabilities) - 1) / 2.0
        index /= index.std()
        if mode == "index":
            values = np.tile(index[:, None], (1, dim))
        else:
            values = index[:, None] * rng.normal(size=(1, dim))
            if mode == "function":
                mixed = values @ weights(str(rng.choice(tuple(SAMPLERS))), dim, dim, rng)
                values = apply_transform(activation(rng, dim), mixed)
        return Node(QuantileEdge(source, probabilities, values), noise=None)

    def root(self, dim: int, rng: np.random.Generator) -> Distribution:
        """Exogenous noise of a source node: a drawn root distribution, or for a node at least two
        wide, one time in four a ball and one in four normal or uniform draws mixed across
        dimensions."""
        base, pick = self.root_noise.draw(rng), rng.random()
        if dim < 2 or pick < 0.5:
            return base
        if pick < 0.75:
            return Ball()
        light = Normal() if rng.random() < 0.5 else Uniform(-1.0, 1.0)
        return Correlated(light, rng.normal(size=(dim, dim)) * power_law((dim,), rng))

    def reach(self, dim: int, rng: np.random.Generator) -> dict:
        """Power-law gains per dimension at unit total energy, and a scale, for a numeric node."""
        return {
            "gains": tuple(power_law((dim,), rng) / np.sqrt(dim)),
            "scale": NODE_SCALE.draw(rng),
        }

    def edge(
        self,
        parent: str,
        d_in: int,
        d_out: int,
        block: bool,
        rng: np.random.Generator,
        exclude: tuple[str, ...] = (),
    ) -> Edge:
        unfit = tuple(name for name, fits in FITS.items() if not fits(d_in, d_out, block))
        family = self.edge_families.without(unfit + exclude).draw(rng)
        return BUILDERS[family](self, parent, d_in, d_out, rng)

    def driver(self, dims: list[int], rng: np.random.Generator) -> Edge:
        """A drawn edge from a drawn node to one dimension, which a block's indicator reads."""
        p = int(rng.integers(len(dims)))
        return self.edge(f"n{p}", dims[p], 1, False, rng)

    def indicator(self, nodes: dict[str, Node], edge: Edge, rng: np.random.Generator) -> str:
        """Add a missingness indicator `m{k}` reading `edge` plus noise; returns its name."""
        k = sum(name[0] == "m" and name[1:].isdigit() for name in nodes)
        noise = Affine(self.node_noise_shapes.draw(rng), scale=self.node_noise_std.draw(rng))
        nodes[f"m{k}"] = Node(edge, noise=noise, standardize=True)
        return f"m{k}"

    @staticmethod
    def cut(nodes: dict[str, Node], indicator: str, rate: float) -> str:
        """Add a two-class `mb{k}` of the top `rate` of `indicator`; returns its name."""
        k = sum(name[:2] == "mb" for name in nodes)
        edge = QuantileEdge(indicator, (1.0 - rate, rate), np.eye(2))
        nodes[f"mb{k}"] = Node(edge, noise=None, onehot=True)
        return f"mb{k}"

    def calendar(self, season: Seasonal | None, rng: np.random.Generator) -> Calendar:
        """A drawn calendar over a drawn span of days up to its end, with a Cox process of events
        whose daily log rate grows and wanders around that growth, at a drawn resolution; the rate
        follows `season`, scaled to swing by at most a drawn log ratio."""
        calendar = self.time_calendars.draw(rng)
        if season is not None:
            gain = SEASON_RATE.draw(rng) / (np.abs(season.scales).sum() + abs(season.holiday_scale))
            scales = tuple(gain * scale for scale in season.scales)
            calendar = replace(
                calendar,
                season=replace(season, scales=scales, holiday_scale=gain * season.holiday_scale),
            )
        start = (calendar.end - pd.Timedelta(days=self.time_span.draw(rng))).floor("D")
        rho, std = WANDER_RHO.draw(rng), self.time_wander.draw(rng)
        return replace(
            calendar,
            start=start,
            growth=self.time_growth.draw(rng),
            wander=AutoRegressive(rho, std * np.sqrt(1.0 - rho**2)),
            resolution=self.time_resolutions.draw(rng),
        )

    def series(self, rng: np.random.Generator) -> TimeSeries:
        trend = Trend(self.series_trend_alpha.draw(rng), self.series_trend_scale.draw(rng))
        cycle = Cycle(
            self.series_cycle_periods.draw(rng),
            self.series_cycle_scale.draw(rng),
            float(rng.uniform(0.0, 2.0 * np.pi)),
        )
        rho, std = self.series_rho.draw(rng), self.series_noise_std.draw(rng)
        switching = rng.random() < REGIME_SHARE
        noise = self.regimes(rho, std, rng) if switching else AutoRegressive(rho, std)
        shocks = tuple(
            Shocks(count.draw(rng), std * scale.draw(rng), persistent)
            for count, scale, persistent in (
                (SPIKE_COUNT, SPIKE_SCALE, False),
                (STEP_COUNT, STEP_SCALE, True),
            )
            if rng.random() < SHOCK_SHARE
        )
        spread = 0.0
        if rng.random() < SERIES_SPREAD_SHARE:
            spread = SERIES_SPREAD_SLOPE.draw(rng)
            spread *= -1.0 if rng.random() < VOLATILITY_FALLING_SHARE else 1.0
        return TimeSeries(trend, cycle, noise, shocks, spread)

    def regimes(self, rho: float, std: float, rng: np.random.Generator) -> Regimes:
        """A regime-switching series noise: levels a drawn multiple of `std` apart, volatilities up
        to a drawn ratio apart and rising with the level, falling one time in four, and half the
        time a clustered log volatility."""
        k = REGIME_COUNT.draw(rng)
        levels = std * rng.normal(0.0, REGIME_LEVEL.draw(rng), k)
        rising = np.sort(rng.random(k))[np.argsort(np.argsort(levels))]
        if rng.random() < VOLATILITY_FALLING_SHARE:
            rising = 1.0 - rising
        scales = std * REGIME_VOLATILITY.draw(rng) ** rising
        vol_rho, spread = CLUSTER_RHO.draw(rng), CLUSTER_SPREAD.draw(rng)
        if rng.random() >= CLUSTERED_SHARE:
            vol_rho, spread = 0.0, 0.0
        return Regimes(
            tuple(float(v) for v in levels),
            tuple(float(v) for v in scales),
            rho,
            REGIME_SWITCHES.draw(rng),
            vol_rho,
            float(spread * np.sqrt(1.0 - vol_rho**2)),
        )

    def slots(
        self,
        nodes: np.ndarray,
        dims: list[int],
        categorical: list[bool],
        rng: np.random.Generator,
    ) -> list[int]:
        """What `nodes` offer to observe, shuffled: one slot per categorical node, one per
        dimension of a numeric node. Columns take these in turn, each its own."""
        slots = [int(i) for i in nodes for _ in range(1 if categorical[i] else dims[i])]
        return [slots[k] for k in rng.permutation(len(slots))]

    def sources(
        self, width: int, slots: list[int], wide: list[int], rng: np.random.Generator
    ) -> np.ndarray:
        """The node each column reads, -1 for an irrelevant one: slots in turn, then wide nodes."""
        irrelevant, taken, sources = self.column_irrelevant_share.draw(rng), 0, []
        for _ in range(width):
            if rng.random() < irrelevant:
                sources.append(-1)
            elif taken < len(slots):
                sources.append(slots[taken])
                taken += 1
            else:
                sources.append(wide[rng.integers(len(wide))])
        return np.array(sources, dtype=int)

    def column(
        self,
        i: int,
        dim: int,
        categorical: bool,
        missing: float | str,
        gains: tuple[float, ...] | None,
        rng: np.random.Generator,
    ) -> Column:
        if categorical:
            categories = tuple(f"c{k}" for k in range(dim))
            whole = Node(ReadEdge(f"n{i}", dim=dim), noise=None)
            return Column(whole, "categorical", categories=categories, missing=missing)
        if dim > 1:
            noise = Affine(self.node_noise_shapes.draw(rng), scale=self.column_noise_std.draw(rng))
            mix = rng.normal(size=(dim, 1)) / np.asarray(gains or (1.0,) * dim)[:, None]
            node = Node(MatrixEdge(f"n{i}", mix), noise=noise, standardize=True)
        else:
            node = Node(ReadEdge(f"n{i}"), noise=None)
        return self.observe(node, missing, rng)

    def observe(self, node: Node, missing: float | str, rng: np.random.Generator) -> Column:
        """A column of a one-wide node, binned at `column_binned_share`, else on a drawn marginal."""
        if rng.random() < self.column_binned_share.draw(rng):
            if rng.random() < HIGH_CARDINALITY_SHARE:
                k = HIGH_CARDINALITY.draw(rng)
                shares = _zipf(k, rng)
            else:
                k = _levels(self.column_bin_count, rng)
                shares = _shares(k, missing == 0.0, rng)
            probabilities = tuple(float(p) for p in shares)
            categories = tuple(f"c{j}" for j in range(k))
            return Column(
                node,
                "categorical",
                categories=categories,
                probabilities=probabilities,
                missing=missing,
            )
        return Column(node, marginal=self.marginal(rng), missing=missing)

    def marginal(self, rng: np.random.Generator) -> Distribution | None:
        """A drawn marginal, very heavy at `column_heavy_share`, at `column_point_mass_share` with zero."""
        heavy = rng.random() < self.column_heavy_share.draw(rng)
        drawn = HEAVY[rng.integers(len(HEAVY))] if heavy else self.column_marginals.draw(rng)
        if rng.random() >= self.column_point_mass_share.draw(rng):
            return drawn
        top = SPIKE_TOP.draw(rng)
        return Mixture((Normal(0.0, 0.0), drawn or Normal()), (top, 1.0 - top))


def _gatherable(table: Table, tainted: set[str]) -> list[str]:
    """The hidden nodes of a table that another table may gather: not tainted by later events,
    not a relayed copy and not a time series' raw root."""
    return [
        n
        for n in table.hidden
        if n not in tainted and n[:4] != "via_" and not (n[0] == "r" and n[1:].isdigit())
    ]


def _summing(nodes: Mapping[str, Node]) -> list[str]:
    """The drawn summing nodes that read others, or every drawn summing node if none does."""
    summing = [name for name, node in nodes.items() if name[0] == "n" and node.op == "sum"]
    return [name for name in summing if nodes[name].edges] or summing


def _readers(scm: Table) -> list[str]:
    """The hidden nodes that may read across keys: the drawn nodes and missingness indicators."""
    return [n for n in scm.hidden if n[0] in "nm" and n[1:].isdigit()]


def _wire(
    scm: Table,
    prior: TablePrior,
    crossings: dict[str, tuple[Edge, ...]],
    tails: Mapping[str, tuple[Hashable, int]],
    count: int,
    rng: np.random.Generator,
    readers: list[str] | None = None,
) -> list[str]:
    """Give the tails of `count` drawn sources to a drawn share of the readers, all of the table's
    unless given, as crossing edges built by the table's prior; returns the readers."""
    readers = _readers(scm) if readers is None else readers
    count = min(count, len(tails))
    if not count or not readers:
        return []
    share = prior.key_reader_share.draw(rng)
    chosen = [node for node in readers if rng.random() < share] or [str(rng.choice(readers))]
    drawn = [tails[str(source)] for source in rng.choice(list(tails), count, replace=False)]
    for node in chosen:
        target = scm.nodes[node]
        edges = tuple(
            prior.edge(tail, d_in, target.dim, target.onehot, rng) for tail, d_in in drawn
        )
        crossings[node] = crossings.get(node, ()) + edges
    return chosen


def _drawn(name: str) -> bool:
    """Whether `name` is a drawn node of a table's DAG."""
    return name[0] == "n" and name[1:].isdigit()


def _read(scm: Table, names: list[str]) -> list[str]:
    """The names among `names` that an observed column reads."""
    read = {p for c in scm.columns if c in scm.nodes for p in scm.nodes[c].parents}
    return [n for n in names if n in read]


def _observed(scm: Table, names: list[str]) -> list[str]:
    """The names among `names` that an observed column reads, or all of them if none does."""
    return _read(scm, names) or names


def _recordable(scm: Table) -> list[str]:
    """The one-dimensional columns of a table, timestamps aside, that read only drawn nodes."""
    return [
        name
        for name, column in scm.columns.items()
        if isinstance(column, Column)
        and column.values is None
        and column.kind != "timestamp"
        and column.node.dim == 1
        and all(_drawn(p) for p in column.node.parents)
    ]


def _anchor(scm: Table, rng: np.random.Generator) -> str | None:
    """A drawn root of the table that is no time series, for affinity links to read; None if
    there is none."""
    roots = [
        n
        for n in scm.hidden
        if not scm.nodes[n].parents
        and scm.nodes[n].noise is not None
        and not isinstance(scm.nodes[n].noise, TimeSeries)
    ]
    return str(rng.choice(roots)) if roots else None


def _downstream(scm: Table, readers: list[str]) -> set[str]:
    """The readers and every node below them in the table's DAG."""
    below = set(readers)
    for node in scm.order:
        if any(parent in below for parent in scm.nodes[node].parents):
            below.add(node)
    return below


@dataclass(frozen=True)
class SchemaPrior:
    """Random multi-table schema prior.

    Ranges and choices are warped once per database, then drawn per use, the table prior's too.
    A table's parents in the table graph are the tables it references, some through two keys.
    Each table warps the database's table prior once more, so its knobs vary around the
    database's preferences, and is built as a local plan first. The crossing edges are then decided on
    the built tables and given to the Schema: across each key, a drawn share of the child's
    nodes read drawn parent nodes; across a drawn share of the keys between static tables, a
    drawn share of the parent's nodes read summaries of drawn child nodes. Summaries are wired
    first and keys never read a node downstream of one, so the node graph across tables stays
    acyclic by construction.

    Tables nothing references hold events and get a time column, and so does a drawn share of the
    referenced tables, with every table below them; the other referenced tables are static. Keys
    into timed tables are never null, and a row with any takes the latest time of those parents
    plus a non-negative lag, so it points only at rows from no later than itself, and cutting a
    database at any time drops later parents with their children. Such a table's time follows
    its parents rather than its rows, so it has no drift or time series along its rows.
    Self-referential tree keys go only on static tables, and aggregates summarize only static
    children into their static parents: a parent row summarizing later rows would leak the
    future.

    Event tables follow each entity: keys may time their rows per parent with a `BurstLink`, and
    each key to a parent gives the rows an effect per parent and makes some of their roots AR(1)
    processes over the parent's earlier rows, read through a `History`.

    Attributes:
        table_count: Tables in the database.
        table_layouts: DAG generator for the table graph.
        table_prior: Prior of every table; its default draws `column_count` up to 100.
        entity_row_count: Most rows of a table that other tables reference. A table that static
            tables reference has at most each one's rows over a ratio of 1 to 100 drawn per key,
            and at least the rows its links need.
        activity_row_count: Rows of a table nothing references.
        link_level_count: Cluster levels of an HSBM link.
        link_cluster_count: Clusters per level on each side of an HSBM link.
        link_within: Affinity of matching clusters in an HSBM link.
        link_between: Affinity of mismatched clusters in an HSBM link.
        link_cluster_weights: Relative cluster sizes of an HSBM link; None for equal sizes.
        link_popularity: Per-parent popularity of an HSBM link; None for uniform.
        link_inactive_share: Share of parents an HSBM link leaves without children.
        link_random_share: Share of the keys that use a uniform link instead of an HSBM link.
        link_affinity_share: Share of the keys between two tables with a free root each that use
            an affinity link instead: child rows pick parents by the dot product of a node
            reading the child's root and one reading the parent's, with the HSBM link's popularity
            and inactive share. Those roots then read nothing across keys.
        link_affinity_strength: Strength of an affinity link.
        link_burst_share: Share of the keys of event tables whose parent has a free root that time
            the rows per parent with a burst link, before affinity is drawn: a node reading that
            root sets each parent's rate, and its rows come in bursts, 0 to 0.9 offspring per row
            over 1 to 1,000 rows, and on and off spans, on a third to all of the time.
        timed_share: Share of the referenced tables that record their creation times, along with
            the tables below them. Half the tables with timed parents create a row at its latest
            timed parent's time, the others after a beta-distributed lag of up to a thousandth to
            all of the database's time span, with no lag on 5% to 60% of the rows. Keys into timed tables take no burst links.
        bridge_share: Share of the event tables with two or more keys that hold their keys and
            time only.
        fk_nullable_share: Share of the foreign keys that have null values.
        fk_nullable_rate: Null rate of a nullable foreign key.
        fk_duplicate_share: Share of the references that carry a second foreign key as well.
        self_reference_share: Share of the static tables that event tables do not reference that
            get a self-referential tree key.
        self_reference_root_share: Share of roots in a self-referential tree.
        gather_count: Parent nodes gathered into the child per foreign key. While positive, every
            key of an event table also shifts a fifth to four fifths of its summing nodes by a
            hidden effect per parent, of 1 to 4 standard deviations, and makes its free numeric
            roots AR(1) over each parent's earlier rows, decaying by 0.5 to 0.99 per row.
        gather_observed_share: Share of the keys whose gathers and summaries read nodes that
            observed columns read, into nodes that observed columns read, on both sides.
        gather_path_share: Share of the gathered nodes read two keys up instead, through a hidden
            copy in the table on the way, and the chance such a path goes a third key up.
        aggregate_share: Share of the keys between static tables that feed summaries of the
            child into the parent.
        aggregate_count: Child node summaries fed into the parent per such key.
        aggregates: Aggregation a summary edge draws from.
        readout_share: Share of the columns that read drawn nodes, in a table with keys to other
            tables, that also read a parent directly: a drawn key gathers a fresh root of the
            parent that one drawn one-dimensional parent column adds, at normal scores and weighted
            as a readout, to its own value, so the parent records a term that only this column
            reads, or, if the parent has no such column, a node that the parent's columns read,
            projected to one dimension; the column adds it at normal scores, half the time as it is
            and otherwise through a non-decreasing transform, to its own value at normal scores; a
            one-hot column's class scores shift along a drawn direction instead.
        readout_weight: Weight of that gathered term against the column's own value.
    """

    table_count: Range = LogIntegersRange(2, 20)
    table_layouts: Choices = Choices(
        (
            BarabasiAlbert(2),
            ReverseRandomTree(),
            RandomTree(),
            WattsStrogatz(2),
            Layered(3, 0.1),
            ErdosRenyi(0.4),
        )
    )
    table_prior: TablePrior = TablePrior(column_count=IntegersRange(2, 100))
    entity_row_count: Range = LogIntegersRange(500, 1000)
    activity_row_count: Range = LogIntegersRange(10_000, 30_000)
    link_level_count: Range = IntegersRange(1, 5)
    link_cluster_count: Range = IntegersRange(1, 3)
    link_within: Choices = Choices((0.9, Uniform(0.4, 0.95)))
    link_between: Choices = Choices((Uniform(0.001, 0.002), Pareto(1.0, 0.01)))
    link_cluster_weights: Choices = Choices((None, Pareto(1.5)))
    link_popularity: Choices = Choices((None, Pareto(1.0), Pareto(1.5)))
    link_inactive_share: Range = Range(0.0, 0.7)
    link_random_share: Range = Range(0.0, 0.4)
    link_affinity_share: Range = Range(0.3, 1.0)
    link_affinity_strength: Range = LogRange(1.0, 4.0)
    link_burst_share: Range = Range(0.5, 1.0)
    timed_share: Range = Range(0.0, 0.5)
    bridge_share: Range = Range(0.0, 1.0)
    fk_nullable_share: Range = Range(0.0, 0.6)
    fk_nullable_rate: Range = Range(0.01, 0.3)
    fk_duplicate_share: Range = Range(0.0, 0.3)
    self_reference_share: Range = Range(0.0, 0.6)
    self_reference_root_share: Range = Range(0.05, 0.5)
    gather_count: Range = IntegersRange(1, 4)
    gather_observed_share: Range = Range(0.5, 1.0)
    gather_path_share: Range = Range(0.0, 0.6)
    aggregate_share: Range = Range(0.3, 1.0)
    aggregate_count: Range = IntegersRange(1, 3)
    aggregates: Choices = Choices(("count", "sum", "mean", "max", "min"))
    readout_share: Range = Range(0.5, 1.0)
    readout_weight: Range = LogRange(0.5, 2.0)

    def __post_init__(self) -> None:
        clusters = self.link_cluster_count.high**self.link_level_count.high
        if min(self.entity_row_count.low, self.activity_row_count.low) < clusters:
            raise ValueError(f"row counts must allow {clusters} link clusters")
        if len({calendar.end for calendar in self.table_prior.time_calendars.values}) > 1:
            raise ValueError("the time calendars of a schema prior must share their end")

    def warp(self, rng: np.random.Generator) -> "SchemaPrior":
        """Every range and choice warped, the table prior's too: its tables then warp around this
        database's preferences, so databases differ as wholes and their tables stay related."""
        return _warped(self, rng)

    def realize(self, seed: Seed = None) -> Schema:
        rng, _ = generator(seed).spawn(2)
        return self.warp(rng).build(rng)

    def build(self, rng: np.random.Generator) -> Schema:
        layout = self.table_layouts.draw(rng).sample(self.table_count.draw(rng), rng)
        names = [f"t{i}" for i in range(len(layout))]
        references = {names[i]: [names[p] for p in parents] for i, parents in enumerate(layout)}
        span = self.table_prior.time_span.draw(rng)
        priors = {
            name: replace(self.table_prior.warp(rng), time_span=Range(span, span)) for name in names
        }
        keys: dict[str, dict[str, ForeignKey]] = {name: {} for name in names}
        for name in names:
            for parent in references[name]:
                keys[name][f"{parent}_id"] = self.fkey(parent, rng)
                if rng.random() < self.fk_duplicate_share.draw(rng):
                    keys[name][f"{parent}_id2"] = self.fkey(parent, rng)
        timed = self.timed(references, rng)
        static = set(names) - timed
        follows = {
            name: tuple(c for c, fk in keys[name].items() if fk.parent in timed) for name in names
        }
        follows = {name: columns for name, columns in follows.items() if columns}
        for name, columns in follows.items():
            keys[name] |= {c: replace(keys[name][c], nullable=0.0) for c in columns}
        lags = {name: self.lag(span * 86_400.0, rng) for name in follows}
        share = self.bridge_share.draw(rng)
        bridges = {
            name
            for name in names
            if name in timed
            and len(keys[name]) > 1
            and not any(name in parents for parents in references.values())
            and rng.random() < share
        }
        tables = {
            name: Table({})
            if name in bridges
            else priors[name].build(rng, time=name in timed and name not in follows)
            for name in names
        }
        times = {
            name: self.time(priors[name], follows.get(name, ()), lags.get(name), rng)
            for name in names
            if name in bridges or name in follows
        }
        anchors = {name: _anchor(tables[name], rng) for name in names}
        guarded: dict[str, set[str]] = {name: set() for name in names}
        for name in names:
            for column, fk in keys[name].items():
                pair = anchors[name], anchors[fk.parent]
                burst = name in timed and fk.parent not in timed and pair[1] is not None
                if burst and rng.random() < self.link_burst_share.draw(rng):
                    rate = f"r_{name}_{column}"
                    tables[fk.parent] = self.rate(
                        tables[fk.parent], priors[fk.parent], rate, pair[1], rng
                    )
                    keys[name][column] = replace(fk, link=self.burst(rate, rng))
                    continue
                if None in pair or rng.random() >= self.link_affinity_share.draw(rng):
                    continue
                width = priors[name].node_width.draw(rng)
                ends = (name, f"a_{column}"), (fk.parent, f"a_{name}_{column}")
                for (table, node), anchor in zip(ends, pair):
                    calendar = tables[table].time_column is not None
                    entries = {"clock": Node(dim=1, noise=CLOCK)} if calendar else {}
                    entries = {**entries, **tables[table].table}
                    sources = (anchor, *(["clock"] if calendar else []))
                    edges = tuple(
                        priors[table].edge(s, entries[s].dim, width, False, rng) for s in sources
                    )
                    guarded[table] |= {*sources, node}
                    entries[node] = Node(edges, noise=None, standardize=True)
                    tables[table] = tables[table].like(entries)
                keys[name][column] = replace(fk, link=self.affinity(ends[0][1], ends[1][1], rng))
        joined = [(name, column, fk) for name in names for column, fk in keys[name].items()]
        crossings: dict[str, dict[str, tuple[Edge, ...]]] = {name: {} for name in names}
        tainted: dict[str, set[str]] = {name: set() for name in names}
        for name, column, fk in joined:
            if name in static and rng.random() < self.aggregate_share.draw(rng):
                child, parent = tables[name], tables[fk.parent]
                seen = rng.random() < self.gather_observed_share.draw(rng)
                sources = _observed(child, list(child.hidden)) if seen else child.hidden
                tails = {n: self.summary(name, column, n, child.nodes[n].dim, rng) for n in sources}
                count = self.aggregate_count.draw(rng)
                free = [n for n in _readers(parent) if n not in guarded[fk.parent]]
                free = _observed(parent, free) if seen else free
                readers = _wire(
                    parent, priors[fk.parent], crossings[fk.parent], tails, count, rng, free
                )
                tainted[fk.parent] |= _downstream(parent, readers)
        for name, column, fk in joined:
            child, parent = tables[name], tables[fk.parent]
            seen = rng.random() < self.gather_observed_share.draw(rng)
            plain = _gatherable(parent, tainted[fk.parent])
            plain = _observed(parent, plain) if seen else plain
            count, reach = self.gather_count.draw(rng), self.gather_path_share.draw(rng)
            deep = sum(rng.random() < reach for _ in range(count))
            relays = [
                self.relay(tables, keys, fk.parent, tainted, seen, reach, rng) for _ in range(deep)
            ]
            parent = tables[fk.parent]
            free = [n for n in _readers(child) if n not in guarded[name]]
            free = _observed(child, free) if seen else free
            for sources, k in ((plain, count - deep), ([n for n in relays if n], deep)):
                tails = {n: (Foreign(column, n), parent.nodes[n].dim) for n in sources}
                _wire(child, priors[name], crossings[name], tails, k, rng, free)
        for name, column, fk in joined:
            if name not in static and self.gather_count.high > 0:
                tables[fk.parent] = self.entity(tables, name, column, fk, crossings, guarded, rng)
                if not (name in follows and lags[name] is None):
                    tables[name] = self.autoregress(
                        tables[name], column, crossings[name], guarded[name], rng
                    )
        lived = {fk.parent for name, _, fk in joined if name in timed and fk.parent in static}
        for name in names:
            if name in static - lived and rng.random() < self.self_reference_share.draw(rng):
                link = TreeLink(self.self_reference_root_share.draw(rng))
                keys[name]["parent_id"] = ForeignKey(name, link, fill=0.0)
                scm = tables[name]
                roots = [
                    n
                    for n in scm.hidden
                    if not scm.nodes[n].parents and n not in tainted[name] and n[:4] != "via_"
                ]
                tails = {n: (Foreign("parent_id", n), scm.nodes[n].dim) for n in roots}
                readers = [
                    n for n in _readers(scm) if scm.nodes[n].parents and n not in guarded[name]
                ]
                count = self.gather_count.draw(rng)
                _wire(scm, priors[name], crossings[name], tails, count, rng, readers)
        sources = {name: _read(t, _gatherable(t, tainted[name])) for name, t in tables.items()}
        for name in sorted(lived):
            tables[name] = self.lives(tables[name], priors[name], anchors[name], span, rng)
        recordable = {name: _recordable(t) for name, t in tables.items()}
        for name in names:
            tables[name] = self.readout(tables, name, keys[name], sources, recordable, rng)
        for name, column, _ in joined:
            fk = keys[name][column]
            if fk.parent in lived and name in timed:
                link = replace(fk.link, inactive=0.0) if hasattr(fk.link, "inactive") else fk.link
                lives = dict(zip(LIFE, LIFE))
                keys[name][column] = replace(fk, link=link, unmatched="null", **lives)
        return Schema(
            {
                name: Table(
                    {
                        **scm.table,
                        **{
                            node: replace(scm.nodes[node], edges=scm.nodes[node].edges + edges)
                            for node, edges in crossings[name].items()
                        },
                        **times.get(name, {}),
                        **keys[name],
                    },
                    time_column=None if name in static else TIME,
                )
                for name, scm in tables.items()
            }
        )

    def lives(
        self,
        scm: Table,
        prior: TablePrior,
        anchor: str | None,
        span: float,
        rng: np.random.Generator,
    ) -> Table:
        """The table with hidden nodes for each row's life, read from its root `anchor` if any:
        its creation, about a drawn share before the database's `span` of days and another after
        it; its end, a lognormal lifetime later; and its chance, up to a drawn one, of being back over
        each lifetime after."""
        end = DEFAULT_CALENDAR.end.timestamp()
        start = end - span * 86_400.0
        founders, late = ndtri(CREATED_FOUNDERS.draw(rng)), ndtri(1.0 - CREATED_LATE.draw(rng))
        spread = (end - start) / (late - founders)
        edges = (
            () if anchor is None else (prior.edge(anchor, scm.nodes[anchor].dim, 3, False, rng),)
        )
        life = LIFETIME_SPAN.draw(rng) * (end - start)
        chance = RETURN_CHANCE.draw(rng)
        nodes = {
            "vitality": Node(edges, dim=3, standardize=True),
            "created": Node(
                ReadEdge("vitality", slot=0),
                noise=None,
                scale=spread / np.sqrt(2.0),
                bias=(start - spread * founders,),
            ),
            "lifetime": Node(
                ReadEdge("vitality", slot=1), op="compound", noise=None, scale=life, bias=(life,)
            ),
            "ended": Node((ReadEdge("created"), ReadEdge("lifetime")), noise=None),
            "returns": Node(
                ReadEdge("vitality", slot=2),
                op="compound",
                noise=None,
                scale=chance * np.exp(-COMPOUND_SPAN),
                bias=(chance * np.exp(-COMPOUND_SPAN),),
            ),
        }
        return scm.like({**scm.table, **nodes})

    def readout(
        self,
        tables: dict[str, Table],
        name: str,
        keys: Mapping[str, ForeignKey],
        sources: Mapping[str, list[str]],
        recordable: Mapping[str, list[str]],
        rng: np.random.Generator,
    ) -> Table:
        """The table `name` with its columns reading their parents across `keys`, each a fresh
        term that one of the parent's `recordable` columns records, or a parent node if none."""
        scm = tables[name]
        ups = [
            c
            for c, fk in keys.items()
            if fk.parent != name and (sources[fk.parent] or recordable[fk.parent])
        ]
        if not ups:
            return scm
        entries, share = dict(scm.table), self.readout_share.draw(rng)
        for column_name, column in scm.columns.items():
            parents = column.node.parents if isinstance(column, Column) else ()
            if not parents or not all(_drawn(p) for p in parents) or rng.random() >= share:
                continue
            key = str(rng.choice(ups))
            parent = keys[key].parent
            source = f"p_{name}_{column_name}"
            if not self.recorded(tables, parent, recordable[parent], source, rng):
                source = str(rng.choice(sources[parent]))
            d_in, dim = tables[parent].nodes[source].dim, column.node.dim
            projection = weights(str(rng.choice(tuple(SAMPLERS))), d_in, 1, rng)
            own, gathered = f"o_{column_name}", f"x_{column_name}"
            entries[own] = column.node
            entries[gathered] = Node(
                MatrixEdge(Foreign(key, source), projection), noise=None, normal_scores=True
            )
            weight = self.readout_weight.draw(rng)
            if dim > 1:
                shift = MatrixEdge(gathered, weight * rng.normal(size=(1, dim)))
                node = Node((ReadEdge(own, dim=dim), shift), noise=None, onehot=True)
            else:
                scored = f"z_{column_name}"
                entries[scored] = Node(ReadEdge(own), noise=None, normal_scores=True)
                term = LinearEdge(gathered, weight, READOUT_TRANSFORMS.draw(rng))
                node = Node((ReadEdge(scored), term), noise=None)
            entries[column_name] = replace(column, node=node)
        return scm.like(entries)

    def recorded(
        self,
        tables: dict[str, Table],
        parent: str,
        eligible: list[str],
        latent: str,
        rng: np.random.Generator,
    ) -> bool:
        """Whether a fresh root `latent` joins the table `parent`, added at normal scores to one
        of its `eligible` columns, weighted as a readout."""
        if not eligible:
            return False
        scm = tables[parent]
        target = str(rng.choice(eligible))
        column = scm.columns[target]
        held, scored = f"o_{latent}", f"z_{latent}"
        term = LinearEdge(latent, self.readout_weight.draw(rng))
        tables[parent] = scm.like(
            {
                **scm.table,
                latent: Node(dim=1),
                held: column.node,
                scored: Node(ReadEdge(held), noise=None, normal_scores=True),
                target: replace(column, node=Node((ReadEdge(scored), term), noise=None)),
            }
        )
        return True

    def timed(self, references: Mapping[str, list[str]], rng: np.random.Generator) -> set[str]:
        """The tables nothing references, and a `timed_share` of the others with all below them."""
        children = {name: [c for c, ps in references.items() if name in ps] for name in references}
        timed = {name for name in references if not children[name]}
        share = self.timed_share.draw(rng)
        for name in sorted(set(references) - timed):
            if rng.random() < share:
                stack = [name]
                while stack:
                    timed.add(table := stack.pop())
                    stack += [c for c in children[table] if c not in timed]
        return timed

    def time(
        self,
        prior: TablePrior,
        keys: tuple[str, ...],
        lag: Distribution | None,
        rng: np.random.Generator,
    ) -> dict[str, Node | Column]:
        """The time column: a calendar draw, or the latest time `keys` point at plus `lag`."""
        if not keys:
            return {TIME: Column(Node(noise=prior.calendar(None, rng)), "timestamp")}
        parents = {f"{TIME}_{k}": Node(ReadEdge(Foreign(k, TIME)), noise=None) for k in keys}
        latest = Node(tuple(ReadEdge(p) for p in parents), op="max", noise=lag)
        return {**parents, TIME: Column(latest, "timestamp")}

    def lag(self, span: float, rng: np.random.Generator) -> Distribution | None:
        """The lag of a table's rows after their latest parent, up to a share of the `span` in
        seconds, None for none."""
        if rng.random() < LAG_SAME_SHARE:
            return None
        longest = span * LAG_LONGEST.draw(rng)
        spread = Beta(LAG_ALPHA.draw(rng), LAG_BETA.draw(rng), 0.0, longest)
        zero = LAG_ZERO_SHARE.draw(rng)
        return Mixture((Normal(0.0, 0.0), spread), (zero, 1.0 - zero))

    def summary(
        self, table: str, column: str, source: str, dim: int, rng: np.random.Generator
    ) -> tuple[Summary, int]:
        """A drawn summary of `source` across the key `column` of `table`, with the width it
        contributes."""
        how = self.aggregates.draw(rng)
        tail = Summary(table, column, source, how, fill=None if how in COMPLETE else 0.0)
        return tail, 1 if how == "count" else dim

    def relay(
        self,
        tables: dict[str, Table],
        keys: Mapping[str, Mapping[str, ForeignKey]],
        table: str,
        tainted: Mapping[str, set[str]],
        seen: bool,
        reach: float,
        rng: np.random.Generator,
        further: bool = True,
    ) -> str | None:
        """A hidden node added to `table` that copies a drawn untainted node of a table it
        references, one observed columns read when `seen` and there is one, so a gather into
        `table`'s children reads two keys up, or three with probability `reach`; None when there
        is no key or node."""
        ups = [column for column, fk in keys[table].items() if fk.parent != table]
        if not ups:
            return None
        column = str(rng.choice(ups))
        parent = keys[table][column].parent
        source = None
        if further and rng.random() < reach:
            source = self.relay(tables, keys, parent, tainted, seen, reach, rng, further=False)
        if source is None:
            plain = _gatherable(tables[parent], tainted[parent])
            plain = _observed(tables[parent], plain) if seen else plain
            if not plain:
                return None
            source = str(rng.choice(plain))
        name, scm = f"via_{column}_{source}", tables[table]
        if name not in scm.nodes:
            copy = ReadEdge(Foreign(column, source), dim=tables[parent].nodes[source].dim)
            tables[table] = scm.like({**scm.table, name: Node(copy, noise=None)})
        return name

    def rows(self, schema: Schema, seed: Seed = None) -> dict[str, int]:
        """Rows per table, referencing tables first: event tables draw `activity_row_count`, and a
        referenced table `entity_row_count`, scaled under its static referencers."""
        _, rng = generator(seed).spawn(2)
        referrers: dict[str, list[str]] = {table: [] for table in schema.tables}
        for (table, _), fk in schema.keys.items():
            if fk.parent != table:
                referrers[fk.parent].append(table)
        rows: dict[str, int] = {}
        for table in topological({t: tuple(r) for t, r in referrers.items()}):
            if not referrers[table]:
                rows[table] = self.activity_row_count.draw(rng)
                continue
            scaled = [
                int(rows[r] / REFERENCE_RATIO.draw(rng))
                for r in referrers[table]
                if schema.tables[r].time_column is None
            ]
            fewest = min([self.entity_row_count.draw(rng), *scaled])
            rows[table] = max(fewest, self.least(schema, table))
        return {table: rows[table] for table in schema.tables}

    def least(self, schema: Schema, table: str) -> int:
        """The rows `table` needs: `LEAST_ROWS`, the base clusters of its sides of HSBM links, and
        the fewest entity rows when a burst link times rows into it."""
        needs = [LEAST_ROWS]
        for (child, _), fk in schema.keys.items():
            if isinstance(fk.link, HSBMLink) and fk.parent == table:
                needs.append(int(np.prod(fk.link.parent_clusters)))
            if isinstance(fk.link, HSBMLink) and child == table:
                needs.append(int(np.prod(fk.link.child_clusters)))
            if isinstance(fk.link, BurstLink) and fk.parent == table:
                needs.append(int(self.entity_row_count.low))
        return max(needs)

    def link(self, rng: np.random.Generator) -> Link:
        if rng.random() < self.link_random_share.draw(rng):
            return RandomLink()
        levels = self.link_level_count.draw(rng)
        return HSBMLink(
            tuple(self.link_cluster_count.draw(rng) for _ in range(levels)),
            tuple(self.link_cluster_count.draw(rng) for _ in range(levels)),
            within=self.link_within.draw(rng),
            between=self.link_between.draw(rng),
            cluster_weights=self.link_cluster_weights.draw(rng),
            popularity=self.link_popularity.draw(rng),
            inactive=self.link_inactive_share.draw(rng),
        )

    def fkey(self, parent: str, rng: np.random.Generator) -> ForeignKey:
        nullable = (
            self.fk_nullable_rate.draw(rng)
            if rng.random() < self.fk_nullable_share.draw(rng)
            else 0.0
        )
        return ForeignKey(parent, self.link(rng), nullable=nullable, fill=0.0)

    def entity(
        self,
        tables: dict[str, Table],
        name: str,
        column: str,
        fk: ForeignKey,
        crossings: dict[str, dict[str, tuple[Edge, ...]]],
        guarded: dict[str, set[str]],
        rng: np.random.Generator,
    ) -> Table:
        """The parent table with a hidden root holding each parent's effect on the event table
        `name`, which a drawn share of its summing nodes, through `column`, are shifted by."""
        effect, scm = f"u_{name}_{column}", tables[name]
        summing = [n for n in _summing(scm.nodes) if n not in guarded[name]]
        reach, size = ENTITY_REACH.draw(rng), ENTITY_EFFECT.draw(rng)
        for node in [n for n in summing if rng.random() < reach]:
            shift = MatrixEdge(
                Foreign(column, effect), rng.normal(0.0, size, (1, scm.nodes[node].dim))
            )
            crossings[name][node] = crossings[name].get(node, ()) + (shift,)
        parent = tables[fk.parent]
        return parent.like({**parent.table, effect: Node(dim=1)})

    def autoregress(
        self,
        scm: Table,
        column: str,
        crossings: dict[str, tuple[Edge, ...]],
        guarded: set[str],
        rng: np.random.Generator,
    ) -> Table:
        """The event table with its free numeric roots made AR(1) processes over the rows of each
        parent of `column`: each holds its shock plus its decayed `History` through every key it
        is drawn for, so it carries over from each parent's earlier rows."""
        for root in _readers(scm):
            node, shock = scm.nodes[root], f"e_{root}"
            free = not node.parents and root not in guarded and not node.onehot
            if shock not in scm.nodes and not (free and not isinstance(node.noise, TimeSeries)):
                continue
            if shock not in scm.nodes:
                read = replace(node, edges=(ReadEdge(shock, dim=node.dim),), noise=None)
                scm = scm.like(
                    {**scm.table, shock: replace(node, gains=None, scale=1.0), root: read}
                )
            decay = AUTOREGRESSIVE_DECAY.draw(rng)
            carried = LinearEdge(History(column, shock, decay), decay, dim=node.dim)
            crossings[root] = crossings.get(root, ()) + (carried,)
        return scm

    def rate(
        self, scm: Table, prior: TablePrior, name: str, anchor: str, rng: np.random.Generator
    ) -> Table:
        """The table with a node `name` reading its root `anchor`: each row's rate in a burst link."""
        edge = prior.edge(anchor, scm.nodes[anchor].dim, 1, False, rng)
        return scm.like({**scm.table, name: Node(edge, noise=None, standardize=True)})

    def burst(self, rate: str, rng: np.random.Generator) -> BurstLink:
        """A burst link timing an event table's rows per parent by the parent's node `rate`."""
        return BurstLink(
            TIME,
            rate,
            BURST_STRENGTH.draw(rng),
            BURST_EXCITATION.draw(rng),
            BURST_MEMORY.draw(rng),
            BURST_ON_SHARE.draw(rng),
            BURST_SWITCHING.draw(rng),
            popularity=self.link_popularity.draw(rng),
            inactive=self.link_inactive_share.draw(rng),
        )

    def affinity(self, child: str, parent: str, rng: np.random.Generator) -> AffinityLink:
        return AffinityLink(
            child,
            parent,
            self.link_affinity_strength.draw(rng),
            popularity=self.link_popularity.draw(rng),
            inactive=self.link_inactive_share.draw(rng),
        )
