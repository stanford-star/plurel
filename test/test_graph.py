from dataclasses import replace

import numpy as np
import pytest

import plurel.graph as graph
from plurel.distributions import Gumbel, Mixture, Normal
from plurel.graph import (
    REDUCTIONS,
    ROWWISE,
    TRANSFORM_NAMES,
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
    Power,
    ProductEdge,
    QuadraticEdge,
    ReadEdge,
    SoftClusterEdge,
    TreeEdge,
    apply_transform,
    bin_levels,
    level_edges,
    normal_scores,
    standardize,
)

N = 200
PROBABILITIES = (0.2, 0.5, 0.3)
CENTERS = np.eye(3)
TERMS = (
    LinearEdge("x", 1.5, "tanh"),
    LookupEdge("s", (10.0, 20.0, 30.0), PROBABILITIES),
    LinearEdge("y", 0.5, "exp"),
)
SCORES = (
    MatrixEdge("x", np.array([[1.0, -1.0, 0.0]])),
    MatrixEdge("y", np.array([[0.0, 0.0, 2.0]])),
)
PARAMS = np.random.default_rng(0)
SINGLE = {"rtol": 1e-5, "atol": 1e-5}
MLP = MLPEdge("h", (PARAMS.standard_normal((3, 4)), PARAMS.standard_normal((4, 2))))
TREE = TreeEdge(
    "h", np.array([[0, 2], [1, 1]]), np.zeros((2, 2)), PARAMS.standard_normal((2, 4, 2))
)
FOURIER = FourierEdge(
    "h",
    PARAMS.standard_normal((3, 5)),
    PARAMS.uniform(0.0, 2.0 * np.pi, 5),
    PARAMS.standard_normal((5, 2)),
)
QUADRATIC = QuadraticEdge("h", PARAMS.standard_normal((2, 4, 4)))
FOREST = ForestEdge(
    "h",
    np.array([[0, 2, -1, -1, -1, -1, -1], [1, -1, -1, -1, -1, -1, -1]]),
    np.array([[0.0, 0.5, 0, 0, 0, 0, 0], [-0.3, 0, 0, 0, 0, 0, 0]]),
    PARAMS.standard_normal((2, 7, 2)),
)
EDGE_EXAMPLES = {
    "read": ReadEdge("h", dim=3),
    "slot": ReadEdge("h", slot=1),
    "linear": TERMS[0],
    "lookup": TERMS[1],
    "matrix": SCORES[0],
    "nearest": NearestEdge("h", CENTERS),
    "mlp": MLP,
    "tree": TREE,
    "forest": FOREST,
    "fourier": FOURIER,
    "quadratic": QUADRATIC,
}
EXAMPLES = {
    "root": Node(dim=3, noise=Mixture((Normal(-2.0), Normal(2.0)))),
    "combine": Node(TERMS, noise=Normal(std=0.5)),
    "onehot": Node(SCORES, onehot=True, noise=Gumbel()),
}
REFERENCE = {
    "sum": lambda t: t.sum(0),
    "product": lambda t: t.prod(0),
    "max": lambda t: t.max(0),
    "min": lambda t: t.min(0),
    "logsumexp": lambda t: np.log(np.exp(t).sum(0)),
    "concat": lambda t: np.concatenate(t, axis=1),
    "compound": lambda t: np.expm1(np.clip(t.sum(0), -2.5, 2.5)),
}


@pytest.fixture
def latents():
    rng = np.random.default_rng(0)
    scalars = {name: rng.standard_normal((N, 1)) for name in ("x", "y", "s")}
    return scalars | {"h": rng.standard_normal((N, 3))}


def test_every_registered_mechanism_meets_the_contract(latents):
    for mechanism in EXAMPLES.values():
        assert isinstance(mechanism, Node)
        exogenous = mechanism.sample_noise(N, np.random.default_rng(1))
        again = mechanism.sample_noise(N, np.random.default_rng(1))
        np.testing.assert_array_equal(exogenous, again)
        assert mechanism.evaluate(latents, exogenous).shape == (N, mechanism.dim)


def test_one_node_type_covers_roots_combines_and_one_hot_nodes(latents):
    root = Node()
    assert root.dim == 1 and root.parents == () and isinstance(root.noise, Normal)
    exogenous = root.sample_noise(N, np.random.default_rng(0))
    np.testing.assert_array_equal(root.evaluate(latents, exogenous), exogenous)
    assert Node(dim=4).sample_noise(N, np.random.default_rng(0)).shape == (N, 4)
    assert Node(bias=(0.0, 1.0, 2.0)).dim == 3
    classes = Node(bias=(0.0, 0.0, 5.0), onehot=True, noise=Gumbel())
    onehot = classes.evaluate(latents, classes.sample_noise(N, np.random.default_rng(0)))
    assert onehot.shape == (N, 3) and (onehot.sum(1) == 1).all() and onehot[:, 2].mean() > 0.9
    scores = Node(SCORES, bias=(0.0, 0.0, 0.0), onehot=True, noise=None)
    assert scores.dim == 3 and scores.evaluate(latents, np.zeros((N, 3))).sum() == N
    for bad in (
        lambda: Node(TERMS, dim=2),
        lambda: Node(bias=(0.0, 1.0), dim=3),
        lambda: Node(TERMS, bias=(0.0, 1.0)),
        lambda: Node(onehot=True),
        lambda: Node(TERMS, op="median"),
    ):
        with pytest.raises(ValueError):
            bad()


def test_every_edge_declares_its_width(latents):
    for edge in EDGE_EXAMPLES.values():
        x = latents[edge.parent]
        assert edge.apply(x).shape == (N, edge.dim)
        assert edge.apply(x[:0]).shape == (0, edge.dim)


def test_every_reduction_reduces_the_transformed_parents(latents):
    assert set(REFERENCE) == set(REDUCTIONS)
    terms = np.stack([edge.apply(latents[edge.parent]) for edge in TERMS])
    for op, reference in REFERENCE.items():
        mechanism = Node(TERMS, op, noise=None)
        exogenous = mechanism.sample_noise(N, np.random.default_rng(0))
        assert exogenous.shape == (N, mechanism.dim) and not exogenous.any()
        np.testing.assert_allclose(mechanism.evaluate(latents, exogenous), reference(terms))


def test_block_edges_set_the_width_and_broadcast(latents):
    block = MatrixEdge("h", np.ones((3, 2)))
    mixed = Node((block, LinearEdge("x")), noise=None)
    assert mixed.dim == 2
    expected = np.repeat(latents["h"].sum(1, keepdims=True) + latents["x"], 2, axis=1)
    np.testing.assert_allclose(mixed.evaluate(latents, np.zeros((N, 2))), expected)
    assert Node((block, LinearEdge("x")), op="concat").dim == 3
    assert Node((LinearEdge("h", dim=3),)).dim == 3
    node = Node((MLP, TREE), op="logsumexp")
    assert node.dim == 2
    assert node.evaluate(latents, node.sample_noise(N, np.random.default_rng(0))).shape == (N, 2)


def test_lookup_edges_share_the_level_binning(latents):
    levels = bin_levels(latents["s"], level_edges(latents["s"], PROBABILITIES))
    lookup = LookupEdge("s", (10.0, 20.0, 30.0), PROBABILITIES).apply(latents["s"])
    np.testing.assert_array_equal(lookup, np.asarray([10.0, 20.0, 30.0])[levels])
    assert set(np.unique(levels)) == {0, 1, 2}


def test_interactions_are_product_nodes(latents):
    zeros = np.zeros((N, 1))
    product = Node((LinearEdge("x"), LinearEdge("y")), op="product")
    interaction = product.evaluate(latents, zeros)
    np.testing.assert_allclose(interaction, latents["x"] * latents["y"])
    target = Node((LinearEdge("x", 2.0), LinearEdge("h", -0.5)))
    out = target.evaluate({**latents, "h": interaction}, zeros)
    np.testing.assert_allclose(out, 2.0 * latents["x"] - 0.5 * latents["x"] * latents["y"])
    assert target.parents == ("x", "h")


def test_one_hot_node_is_a_gumbel_argmax_over_the_combined_scores(latents):
    softmax = EXAMPLES["onehot"]
    assert softmax.dim == 3 and softmax.parents == ("x", "y")
    one_hot = softmax.evaluate(latents, np.zeros((N, 3)))
    scores = np.concatenate([latents["x"], -latents["x"], 2.0 * latents["y"]], axis=1)
    assert (one_hot.sum(1) == 1).all()
    np.testing.assert_array_equal(one_hot.argmax(1), scores.argmax(1))
    marginal = Node(bias=tuple(np.log(PROBABILITIES)), onehot=True, noise=Gumbel())
    draws = marginal.evaluate({}, marginal.sample_noise(20_000, np.random.default_rng(0)))
    np.testing.assert_allclose(draws.mean(0), PROBABILITIES, atol=0.02)


def test_nearest_edge_one_hot_encodes_the_closest_center(latents):
    one_hot = NearestEdge("h", CENTERS).apply(latents["h"])
    assert (one_hot.sum(1) == 1).all()
    np.testing.assert_array_equal(one_hot.argmax(1), latents["h"].argmax(1))
    table = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(MatrixEdge("c", table).apply(one_hot), table[one_hot.argmax(1)])


def test_mlp_edge_places_activations_between_layers(latents):
    h = latents["h"]
    w1, w2 = MLP.weights
    np.testing.assert_allclose(MLP.apply(h), h @ w1 @ w2, **SINGLE)
    hidden = MLPEdge("h", (w1, w2), activations=("identity", "tanh", "identity"))
    np.testing.assert_allclose(hidden.apply(h), np.tanh(h @ w1) @ w2, **SINGLE)
    first = MLPEdge("h", (w1,), activations=("tanh", "identity"))
    np.testing.assert_allclose(first.apply(h), np.tanh(h) @ w1, **SINGLE)
    with pytest.raises(ValueError):
        MLPEdge("h", (w1,), activations=("tanh",))


def test_forest_edge_averages_the_leaves_rows_reach(latents):
    h = latents["h"]
    first = np.where(h[:, 0] > 0.0, 2, np.where(h[:, 2] > 0.5, 4, 3))
    second = np.where(h[:, 1] > -0.3, 2, 1)
    expected = (FOREST.values[0, first] + FOREST.values[1, second]) / 2
    np.testing.assert_allclose(FOREST.apply(h), expected)
    np.testing.assert_allclose(
        replace(FOREST, standardize=True).apply(h), FOREST.apply(standardize(h))
    )
    for bad in (
        lambda: replace(FOREST, features=FOREST.features[:, :6]),
        lambda: replace(FOREST, values=FOREST.values[:, :, 0]),
        lambda: replace(FOREST, features=np.full((2, 7), 0)),
        lambda: replace(FOREST, thresholds=np.full((2, 7), np.nan)),
        lambda: replace(FOREST, features=np.zeros((0, 7), dtype=int)),
        lambda: replace(FOREST, features=FOREST.features.astype(float)),
        lambda: replace(FOREST, features=np.where(FOREST.features == 2, 5, FOREST.features)).apply(
            latents["h"]
        ),
    ):
        with pytest.raises(ValueError):
            bad()


def test_tree_edge_averages_oblivious_tree_leaves(latents):
    h = latents["h"]
    expected = np.zeros((N, 2))
    for tree, (dims, points) in enumerate(zip(TREE.split_dims, TREE.split_points)):
        index = sum((h[:, d] > p).astype(int) << k for k, (d, p) in enumerate(zip(dims, points)))
        expected += TREE.leaves[tree, index]
    np.testing.assert_allclose(TREE.apply(h), expected / 2)
    scaled = replace(TREE, standardize=True)
    np.testing.assert_allclose(scaled.apply(h), TREE.apply(standardize(h)))
    np.testing.assert_allclose(scaled.apply(h * 0.01 + 5.0), scaled.apply(h))


def test_fourier_and_quadratic_edges_match_their_formulas(latents, monkeypatch):
    h = latents["h"]
    features = np.cos(h @ FOURIER.frequencies + FOURIER.phases)
    np.testing.assert_allclose(FOURIER.apply(h), features @ FOURIER.weights, **SINGLE)
    clock = FourierEdge("t", np.array([[2.0 * np.pi / 3600.0]]), np.zeros(1), np.ones((1, 1)))
    seconds = np.linspace(1.7e9, 1.8e9, 1000)[:, None]
    np.testing.assert_allclose(
        clock.apply(seconds), np.cos(clock.frequencies[0, 0] * seconds), atol=1e-5
    )
    monkeypatch.setattr(graph, "CHUNK_CELLS", 7 * len(FOURIER.phases))
    np.testing.assert_allclose(FOURIER.apply(h), features @ FOURIER.weights, **SINGLE)
    monkeypatch.undo()
    ones = np.concatenate([h, np.ones((N, 1))], axis=1)
    expected = np.stack([np.einsum("ni,ij,nj->n", ones, a, ones) for a in QUADRATIC.tensor], axis=1)
    np.testing.assert_allclose(QUADRATIC.apply(h), expected)
    kept = np.ix_(range(2), [0, 2, 3], [0, 2, 3])
    subset = QuadraticEdge("h", QUADRATIC.tensor[kept], np.array([0, 2]))
    np.testing.assert_allclose(
        subset.apply(h), QuadraticEdge("h", QUADRATIC.tensor[kept]).apply(h[:, [0, 2]])
    )
    with pytest.raises(ValueError, match="one tensor row per input"):
        QuadraticEdge("h", QUADRATIC.tensor, np.array([0]))
    for bad in ([0, 0, 1], [-1, 0, 1]):
        with pytest.raises(ValueError, match="distinct non-negative"):
            QuadraticEdge("h", QUADRATIC.tensor, np.array(bad))


def test_standardize_gives_a_unit_scale_signal_that_crossing_terms_join():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 40.0, (500, 2))
    z = standardize(x)
    assert np.allclose(z.mean(0), 0.0) and np.allclose(z.std(0), 1.0)
    for offset in (1e12, 1e15, 1e17):
        far = standardize(offset + rng.normal(0.0, offset * 1e-15 + 1.0, (747, 3)).round())
        assert np.abs(far.mean(0)).max() < 1e-9 and np.allclose(far.std(0), 1.0)
    assert (standardize(np.full((4, 1), 7.0)) == 0.0).all()
    assert standardize(np.empty((0, 3))).shape == (0, 3)
    node = Node((LinearEdge("x", 1000.0),), noise=None, standardize=True)
    zeros, across = np.zeros((500, 1)), rng.normal(size=(500, 1))
    assert np.allclose(node.evaluate({"x": x[:, :1]}, zeros), z[:, :1])
    assert np.allclose(
        node.evaluate({"x": x[:, :1]}, zeros, across), standardize(1000.0 * x[:, :1] + across)
    )
    raw = Node((LinearEdge("x", 2.0),), noise=None)
    assert np.allclose(
        raw.evaluate({"x": x[:, :1]}, zeros + 1.0, across), 2.0 * x[:, :1] + 1.0 + across
    )


def test_a_spread_edge_scales_the_noise_by_the_exponential_of_its_clipped_value():
    rng = np.random.default_rng(0)
    x, s, exogenous = rng.normal(size=(3, 500, 1)) * 2.0
    node = Node(LinearEdge("x"), spread=LinearEdge("s", 2.0))
    assert node.parents == ("x", "s")
    spread = np.exp(np.clip(2.0 * s, -graph.COMPOUND_SPAN, graph.COMPOUND_SPAN))
    assert np.allclose(node.evaluate({"x": x, "s": s}, exogenous), x + spread * exogenous)
    for edge in (MatrixEdge("x", np.ones((2, 2))), LinearEdge(Foreign("k", "x"))):
        with pytest.raises(ValueError, match="spread edge"):
            Node(spread=edge)
    for node in ({"noise": None}, {"onehot": True, "dim": 2}):
        with pytest.raises(ValueError, match="spread scales"):
            Node(spread=LinearEdge("s"), **node)


def test_transforms_stay_finite_on_wide_inputs():
    x = np.linspace(-50.0, 50.0, 1001)
    for name in TRANSFORM_NAMES:
        y = apply_transform(name, x)
        assert y.shape == x.shape and np.isfinite(y).all() and len(np.unique(y)) > 1


def test_normal_scores_split_classes_that_outliers_would_pin():
    x = np.zeros((1000, 2))
    x[:3] = 50.0
    x[:, 1] = -x[:, 0]
    scores = normal_scores(x + np.random.default_rng(0).normal(0.0, 1e-3, x.shape))
    assert abs(scores.mean()) < 1e-9 and abs(scores.std() - 1.0) < 0.02
    assert (normal_scores(np.full((5, 2), 3.0)) == 0.0).all()
    node = Node((LinearEdge("x", 1.0, dim=2),), onehot=True, noise=None, normal_scores=True)
    classes = node.evaluate(
        {"x": x + np.random.default_rng(1).normal(0.0, 1e-3, x.shape)}, np.zeros((1000, 2))
    )
    assert 0.3 < classes[:, 0].mean() < 0.7
    with pytest.raises(ValueError, match="not both"):
        Node(dim=2, standardize=True, normal_scores=True)


def test_rowwise_transforms_and_powers_act_per_row_within_bounds():
    x = np.random.default_rng(0).normal(0.0, 5.0, (300, 4))
    for name in ROWWISE:
        np.testing.assert_allclose(apply_transform(name, x)[:5], apply_transform(name, x[:5]))
    for power in (Power(0.1), Power(10.0), Power(2.0, signed=False)):
        y = power(x)
        assert (
            np.isfinite(y).all()
            and np.abs(y).max() <= 1.0
            and (np.diff(power(np.sort(x[:, 0]))) >= 0).all()
        )
    assert (Power(2.0, signed=False)(x) >= 0).all()
    with pytest.raises(ValueError, match="exponent"):
        Power(0.0)


def test_cluster_product_and_p_norm_nearest_edges_match_their_formulas(latents, monkeypatch):
    h = latents["h"]
    rng = np.random.default_rng(1)
    centers, scales, mix = (
        rng.normal(size=(4, 3)),
        np.exp(rng.normal(size=4)),
        rng.normal(size=(4, 2)),
    )
    distance = np.abs(h[:, None] - centers[None]).sum(-1)
    logits = -np.log(scales) - (distance / scales) ** 1.5
    expected = np.exp(logits - logits.max(1, keepdims=True))
    expected = expected / expected.sum(1, keepdims=True) @ mix
    np.testing.assert_allclose(
        SoftClusterEdge("h", centers, scales, mix, p=1.0, q=1.5).apply(h), expected, **SINGLE
    )
    squared = ((h[:, None] - centers[None]) ** 2).sum(-1)
    np.testing.assert_allclose(graph.minkowski(h, centers, 2.0), squared, atol=1e-12)
    product = ProductEdge("h", FOURIER, MatrixEdge("h", rng.normal(size=(3, FOURIER.dim))))
    np.testing.assert_allclose(product.apply(h), FOURIER.apply(h) * product.second.apply(h))
    values = rng.normal(size=(4, 2))
    nearest = NearestEdge("h", centers, values, p=0.7)
    index = (np.abs(h[:, None] - centers[None]) ** 0.7).sum(-1).argmin(1)
    np.testing.assert_allclose(nearest.apply(h), values[index])
    offset = 1e6 + rng.normal(size=(2000, 3))
    for p in (0.7, 1.0, 2.0, 3.5):
        for x, c in ((h, centers), (offset, centers + 1e6)):
            closest = (np.abs(x[:, None] - c[None]) ** p).sum(-1).argmin(1)
            agree = (NearestEdge("h", c, values, p=p).apply(x) == values[closest]).all(1)
            assert agree.mean() > 0.999, (p, agree.mean())
    monkeypatch.setattr(graph, "CHUNK_CELLS", 7 * centers.size)
    np.testing.assert_allclose(nearest.apply(h), values[index])
    np.testing.assert_allclose(
        NearestEdge("h", centers).apply(h),
        np.eye(4)[((h[:, None] - centers[None]) ** 2).sum(-1).argmin(1)],
    )
    for bad in (
        lambda: ProductEdge("h", FOURIER, MatrixEdge("g", rng.normal(size=(3, FOURIER.dim)))),
        lambda: SoftClusterEdge("h", centers, -scales, mix),
        lambda: NearestEdge("h", centers, values[:2]),
        lambda: NearestEdge("h", centers, values[:, 0]),
        lambda: SoftClusterEdge("h", centers, scales, mix[:, 0]),
    ):
        with pytest.raises(ValueError):
            bad()


def test_a_history_skips_rows_of_the_same_time_and_rows_without_a_parent():
    rng = np.random.default_rng(0)
    parents, times = rng.integers(-1, 12, 400), rng.integers(0, 30, 400).astype(float)
    values = rng.normal(size=(400, 2))
    for decay in (0.0, 0.6, 0.95):
        expected = np.zeros_like(values)
        for row in np.flatnonzero(parents >= 0):
            earlier = np.flatnonzero((parents == parents[row]) & (times < times[row]))
            earlier = earlier[np.lexsort((earlier, times[earlier]))][::-1]
            expected[row] = (decay ** np.arange(len(earlier)))[:, None].T @ values[earlier]
        got = History("k", "x", decay).gather(values, parents, times)
        np.testing.assert_allclose(got, expected, atol=1e-12)
