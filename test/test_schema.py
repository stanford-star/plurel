from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from plurel import (
    Exponential,
    ForeignKey,
    Gumbel,
    Hidden,
    LogNormal,
    Normal,
    Numeric,
    PrimaryKey,
    Real,
    Schema,
    Table,
    Timestamp,
    Uniform,
)
from plurel.columns import DEFAULT_CALENDAR, Column
from plurel.distributions import Affine, Poisson
from plurel.draw import Linked, Run
from plurel.graph import (
    AGGREGATES,
    Edge,
    Foreign,
    History,
    LinearEdge,
    MatrixEdge,
    NearestEdge,
    Node,
    ReadEdge,
    Recorded,
    Summary,
    standardize,
)
from plurel.links import AffinityLink, BurstLink, HSBMLink, RandomLink, TreeLink

N = 300


def wired(tables, keys=(), crossings=None):
    """The tables joined by `keys` of (table, column, ForeignKey), their nodes reading `crossings`."""
    joined = {name: dict(scm.table) for name, scm in tables.items()}
    for table, column, fk in keys:
        joined[table][column] = fk
    for (table, name), edges in (crossings or {}).items():
        edges = (edges,) if isinstance(edges, Edge) else edges
        entry = joined[table][name]
        node = entry.node if isinstance(entry, Column) else entry
        node = replace(node, edges=node.edges + edges)
        joined[table][name] = replace(entry, node=node) if isinstance(entry, Column) else node
    return Schema(
        {name: Table(table, time_column=tables[name].time_column) for name, table in joined.items()}
    )


TABLE = np.arange(6.0).reshape(3, 2)
NODES = {
    "y": Node((LinearEdge("x", 2.0), LinearEdge("xz", -0.5)), noise=Normal(std=0.1)),
    "xz": Node((LinearEdge("x"), LinearEdge("z")), op="product", noise=None),
    "x": Node(),
    "z": Node(),
    "h": Node(dim=3),
    "segment": Node((MatrixEdge("h", np.eye(3)),), onehot=True, noise=Gumbel()),
    "cluster": Node((NearestEdge("h", np.eye(3)),), noise=None),
    "embedding": Node((MatrixEdge("segment", TABLE),), noise=None),
    "hidden": Node(
        (MatrixEdge("y", np.array([[0.0, 2.0]])),), bias=(0.0, -1.0), onehot=True, noise=Gumbel()
    ),
}
OBSERVED = {name: Column(NODES[name]) for name in ("y", "xz", "x", "z")}


@pytest.fixture
def scm():
    return Table({**NODES, **OBSERVED})


def test_sampling_evaluates_every_node_in_topological_order(scm):
    latents = scm.sample_with_latents(N, seed=0)[1]
    assert set(latents) == set(NODES)
    assert scm.order.index("x") < scm.order.index("xz") < scm.order.index("y")
    for name, node in NODES.items():
        assert latents[name].shape == (N, node.dim)
    np.testing.assert_allclose(latents["xz"], latents["x"] * latents["z"])
    np.testing.assert_array_equal(latents["embedding"], TABLE[latents["segment"].argmax(1)])
    again = scm.sample_with_latents(N, seed=0)[1]
    assert all(np.array_equal(latents[name], again[name]) for name in NODES)
    assert not np.array_equal(latents["x"], scm.sample_with_latents(N, seed=1)[1]["x"])


def test_a_held_node_takes_its_values_and_keeps_the_other_noise(scm):
    free = scm.sample_with_latents(N, seed=0)[1]
    held = scm.sample_with_latents(N, seed=0, held={"x": np.zeros((N, 1))})[1]
    assert not held["x"].any()
    for name in ("z", "h", "segment"):
        np.testing.assert_array_equal(held[name], free[name])
    residuals = [v["y"] - 2.0 * v["x"] + 0.5 * v["x"] * v["z"] for v in (free, held)]
    np.testing.assert_allclose(*residuals)
    with pytest.raises(ValueError, match="unknown nodes"):
        scm.sample_with_latents(N, seed=0, held={"missing": np.zeros((N, 1))})
    with pytest.raises(ValueError, match="produced"):
        scm.sample_with_latents(N, seed=0, held={"h": np.ones((N, 2))})


def test_a_reading_moves_no_other_draw():
    table = {"a": Column(Node()), "b": Column(Node(LinearEdge("a"))), "c": Column(Node())}
    read = Node(ReadEdge("a"), noise=None)
    plain = Table(table).sample(N, seed=0)
    for name in ("first", "second"):
        table = {name: Column(read), **table}
    grown = Table(table).sample(N, seed=0)
    pd.testing.assert_frame_equal(grown[list(plain)], plain)
    np.testing.assert_array_equal(grown["first"], plain["a"])


def test_adding_a_node_or_a_column_moves_no_other_draw():
    table = {"a": Column(Node(), marginal=Uniform()), "b": Column(Node(LinearEdge("a")))}
    plain = Table(table).sample(N, seed=0)
    grown = Table(
        {"early": Node(), **table, "late": Column(Node(LinearEdge("early")), marginal=Uniform())}
    ).sample(N, seed=0)
    pd.testing.assert_frame_equal(grown[list(plain)], plain)


def test_a_summary_never_reads_a_table_with_a_time_column():
    parent = Table(
        {
            "id": PrimaryKey(),
            "n": Node(LinearEdge(Summary("c", "k", "x", "count")), noise=None),
        }
    )
    child = Table(
        {"k": ForeignKey("p"), "x": Node(), "t": Column(Node(noise=DEFAULT_CALENDAR), "timestamp")},
        time_column="t",
    )
    with pytest.raises(ValueError, match="later events"):
        Schema({"p": parent, "c": child})


def test_a_static_table_never_points_at_events():
    timed = Table(
        {"id": PrimaryKey(), "t": Column(Node(noise=DEFAULT_CALENDAR), "timestamp")},
        time_column="t",
    )
    static = Table({"e": ForeignKey("timed"), "x": Node()})
    with pytest.raises(ValueError, match="no time column"):
        Schema({"timed": timed, "static": static})
    stamp = Column(Node(noise=DEFAULT_CALENDAR), "timestamp")
    events = Table({"e": ForeignKey("timed"), "t": stamp, "x": Node()}, time_column="t")
    Schema({"timed": timed, "events": events})


def test_a_summary_never_reads_through_a_key_to_a_timed_table():
    timed = Table(
        {"id": PrimaryKey(), "t": Column(Node(noise=DEFAULT_CALENDAR), "timestamp")},
        time_column="t",
    )
    middle = Table({"id": PrimaryKey(), "e": ForeignKey("timed"), "x": Node()})
    parent = Table(
        {
            "id": PrimaryKey(),
            "n": Node(LinearEdge(Summary("c", "k", "x", "count")), noise=None),
        }
    )
    child = Table({"k": ForeignKey("p"), "m": ForeignKey("middle"), "x": Node()})
    with pytest.raises(ValueError, match="no time column"):
        Schema({"p": parent, "c": child, "middle": middle, "timed": timed})


def test_held_values_name_known_tables_and_nodes():
    schema = Schema({"t": Table({"x": Node()})})
    with pytest.raises(ValueError, match="unknown table"):
        schema.sample_with_latents({"t": 3}, seed=0, held={"nope": {}})
    with pytest.raises(ValueError, match="two-class"):
        Table({"m": Node(dim=2), "x": Column(Node(), missing="m")})


def test_construction_rejects_unknown_parents_and_cycles():
    with pytest.raises(ValueError):
        Table({"y": Node((LinearEdge("x"),))})
    with pytest.raises(ValueError):
        Table({"a": Node((LinearEdge("b"),)), "b": Node((LinearEdge("a"),))})


def test_sampling_rejects_a_node_that_breaks_its_declared_width():
    scm = Table({"h": Node(dim=3), "y": Node((LinearEdge("h"),))})
    with pytest.raises(ValueError, match="declared"):
        scm.sample_with_latents(N, seed=0)
    overflow = Table({"x": Node(), "y": Node((LinearEdge("x", np.inf),))})
    with pytest.raises(ValueError, match="non-finite"):
        overflow.sample_with_latents(N, seed=0)


def test_sample_observes_columns_from_one_draw(scm):
    frame, latents = scm.sample_with_latents(N, seed=0)
    assert list(frame) == ["y", "xz", "x", "z"] and len(frame) == N
    np.testing.assert_array_equal(frame["x"], latents["x"].ravel())
    typed = Table(
        {
            **NODES,
            "amount": Column(Node(LinearEdge("y"), noise=None), marginal=Uniform(), missing=0.1),
            "segment": Column(NODES["segment"], "categorical", categories=("a", "b", "c")),
            "when": Column(
                Node(LinearEdge("z"), noise=None), "timestamp", marginal=DEFAULT_CALENDAR
            ),
        }
    )
    frame = typed.sample(N, seed=0)
    assert list(frame) == ["segment", "amount", "when"]
    assert frame["when"].dtype == "datetime64[ns]" and set(typed.hidden) == set(NODES) - {"segment"}
    assert set(frame["segment"]) == {"a", "b", "c"} and 0.05 < frame["amount"].isna().mean() < 0.15
    mnar = Table({**NODES, "y": Column(NODES["y"], missing="hidden")}).sample_with_latents(
        N, seed=0
    )
    frame, latents = mnar
    assert frame["y"].isna().to_numpy().tolist() == (latents["hidden"][:, 1] == 1.0).tolist()
    assert latents["y"][frame["y"].isna()].mean() > latents["y"][frame["y"].notna()].mean()
    with pytest.raises(ValueError, match="two-class"):
        Table({**NODES, "c": Column(NODES["y"], missing="nobody")})
    with pytest.raises(ValueError, match="a key, a column or a hidden cause"):
        Table({"x": "y"})
    with pytest.raises(TypeError):
        Table({"x": Node()}, {"x": Column(Node())})


def test_a_table_holds_its_keys_and_the_edges_that_cross_them():
    customers = Table({"id": PrimaryKey(), "spend": Column(Node())})
    orders = Table(
        {
            "customer_id": ForeignKey("customers"),
            "amount": Column(Node(LinearEdge(Foreign("customer_id", "spend"), 2.0), noise=None)),
        }
    )
    schema = Schema({"customers": customers, "orders": orders})
    assert schema.keys["orders", "customer_id"].parent == "customers"
    assert orders.nodes["amount"].parents == ()
    frames = schema.sample({"customers": 20, "orders": 50}, seed=0)
    keys = frames["orders"]["customer_id"].to_numpy(dtype=int)
    np.testing.assert_allclose(frames["orders"]["amount"], 2.0 * frames["customers"]["spend"][keys])
    with pytest.raises(ValueError, match="need the tables of a Schema"):
        orders.sample(5, seed=0)
    with pytest.raises(ValueError, match="need the tables of a Schema"):
        Table({"k": ForeignKey("table"), "x": Column(Node())}).sample(5, seed=0)
    across = LinearEdge(Foreign("customer_id", "spend"))
    assert Node(across, dim=3, noise=None).dim == 3 and Node(across, noise=None).dim == 1
    assert Node(across, bias=(0.0, 1.0), noise=None).dim == 2
    wide = Table({"customer_id": ForeignKey("customers"), "w": Node(across, dim=3, noise=None)})
    latents = Schema({"customers": customers, "orders": wide}).sample_with_latents(
        {"customers": 5, "orders": 5}, seed=0
    )[1]
    assert latents["orders"]["w"].shape == (5, 3)


ROWS = {"customers": 300, "orders": 2000, "employees": 150}
EMBEDDING = np.arange(9.0).reshape(3, 3)


def copy(dim=1):
    """A node whose value is exactly what its crossing edges bring."""
    return Node(dim=dim, noise=None)


def customers():
    return Table(
        {
            "segment": Column(
                Node(bias=(0.0, 0.5, -0.5), onehot=True, noise=Gumbel()),
                categories=("a", "b", "c"),
            ),
            "value": Column(Node()),
            "n_orders": Column(copy()),
            "spend": copy(),
            "churn": Column(
                Node((LinearEdge("spend", -0.1), LinearEdge("value")), noise=Normal(std=0.1))
            ),
        }
    )


def orders():
    return Table(
        {
            "segment": copy(3),
            "value": Column(copy()),
            "embedding": Node((MatrixEdge("segment", EMBEDDING),), noise=None),
            "amount": Column(
                Node(
                    (LinearEdge("value", 2.0), MatrixEdge("embedding", np.ones((3, 1)))),
                    noise=Normal(std=0.5),
                )
            ),
        }
    )


def employees():
    return Table(
        {
            "level": Column(Node()),
            "manager_level": copy(),
            "pay": Column(
                Node((LinearEdge("level"), LinearEdge("manager_level", 0.5)), noise=Normal(std=0.1))
            ),
        }
    )


FKEYS = (
    (
        "orders",
        "customer_id",
        ForeignKey("customers", HSBMLink((2,), (2,)), nullable=0.1, fill=0.0),
    ),
    ("employees", "manager_id", ForeignKey("employees", TreeLink(roots=0.2), fill=0.0)),
)
CROSSINGS = {
    ("customers", "n_orders"): (LinearEdge(Summary("orders", "customer_id", "amount", "count")),),
    ("customers", "spend"): (LinearEdge(Summary("orders", "customer_id", "amount", "sum")),),
    ("orders", "segment"): (LinearEdge(Foreign("customer_id", "segment"), dim=3),),
    ("orders", "value"): (LinearEdge(Foreign("customer_id", "value")),),
    ("employees", "manager_level"): (LinearEdge(Foreign("manager_id", "level")),),
}


def tables():
    return {"customers": customers(), "orders": orders(), "employees": employees()}


@pytest.fixture
def schema():
    return wired(tables(), FKEYS, CROSSINGS)


def test_sample_propagates_latents_in_both_directions(schema):
    frames, latents = schema.sample_with_latents(ROWS, seed=0)
    assert set(frames) == set(ROWS) and all(len(frames[t]) == n for t, n in ROWS.items())
    assert schema.order.index(("orders", "amount")) < schema.order.index(("customers", "spend"))
    fk = frames["orders"]["customer_id"]
    assert fk.dtype == "Int64" and 0.05 < fk.isna().mean() < 0.15
    linked = fk.notna().to_numpy()
    index = fk.to_numpy(dtype=float, na_value=-1).astype(int)
    np.testing.assert_array_equal(
        latents["orders"]["value"][linked, 0], latents["customers"]["value"][index[linked], 0]
    )
    assert not latents["orders"]["value"][~linked].any()
    np.testing.assert_array_equal(
        latents["orders"]["embedding"],
        EMBEDDING[latents["customers"]["segment"][index].argmax(1)] * linked[:, None],
    )
    counts = np.bincount(index[linked], minlength=ROWS["customers"])
    np.testing.assert_array_equal(frames["customers"]["n_orders"], counts)
    spend = np.zeros(ROWS["customers"])
    np.add.at(spend, index[linked], latents["orders"]["amount"][linked, 0])
    np.testing.assert_allclose(latents["customers"]["spend"][:, 0], spend)
    assert np.corrcoef(spend, frames["customers"]["churn"])[0, 1] < -0.3
    manager = frames["employees"]["manager_id"]
    roots = manager.isna().to_numpy()
    assert roots[0] and (manager.dropna().to_numpy() < np.flatnonzero(~roots)).all()
    level = latents["employees"]["level"][:, 0]
    np.testing.assert_array_equal(
        latents["employees"]["manager_level"][~roots, 0],
        level[manager.dropna().to_numpy().astype(int)],
    )
    assert not latents["employees"]["manager_level"][roots].any()


def test_keys_read_integer_parents_as_floats():
    parent = Table({"x": Node()})
    child = Table(
        {
            "k": ForeignKey("p", nullable=0.5, fill=0.5),
            "y": Node(LinearEdge(Foreign("k", "x"), 2.0), noise=None),
        }
    )
    schema = Schema({"p": parent, "c": child})
    x = np.arange(4)[:, None]
    frames, latents = schema.sample_with_latents({"p": 4, "c": 200}, seed=0, held={"p": {"x": x}})
    null = frames["c"]["k"].isna().to_numpy()
    assert null.any() and (latents["c"]["y"][null] == 1.0).all()
    assert latents["c"]["y"].dtype == float


def test_sampling_is_deterministic(schema):
    frames, _ = schema.sample_with_latents(ROWS, seed=0)
    again, _ = schema.sample_with_latents(ROWS, seed=0)
    for table in ROWS:
        pd.testing.assert_frame_equal(frames[table], again[table])
    with pytest.raises(ValueError, match="no key column"):
        Table({"x": Node((LinearEdge(Foreign("k", "y")),))}).sample(3, seed=0)


def test_aggregates_handle_empty_groups():
    values = np.array([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])
    index = np.array([0, 0, 2])
    nan = np.nan
    expected = {
        "count": [[2.0], [0.0], [1.0]],
        "sum": [[4.0, 40.0], [0.0, 0.0], [5.0, 50.0]],
        "mean": [[2.0, 20.0], [nan, nan], [5.0, 50.0]],
        "max": [[3.0, 30.0], [nan, nan], [5.0, 50.0]],
        "min": [[1.0, 10.0], [nan, nan], [5.0, 50.0]],
    }
    assert set(expected) == set(AGGREGATES)
    for name, aggregate in AGGREGATES.items():
        np.testing.assert_array_equal(aggregate(values, index, 3), expected[name])
    schema = wired(
        {"a": Table({"x": Node()}), "b": Table({"x": Node(dim=2)})},
        (("b", "a_id", ForeignKey("a", nullable=0.5)),),
    )
    latents = {"a": {"x": values[:, :1]}, "b": {"x": values}}

    def resolve(table, tail, links):
        run = Run(schema, {"a": 3, "b": 3}, root=0)
        run.latents.update(latents)
        run.links.update(links)
        return run.resolve(table, tail)

    links = {("b", "a_id"): index}
    with pytest.raises(ValueError, match="fill"):
        resolve("a", Summary("b", "a_id", "x", "mean"), links)
    np.testing.assert_array_equal(
        resolve("a", Summary("b", "a_id", "x", "mean", fill=-1.0), links)[1], [-1.0, -1.0]
    )
    np.testing.assert_array_equal(
        resolve("a", Summary("b", "a_id", "x", "sum"), links), expected["sum"]
    )
    with pytest.raises(ValueError, match="fill"):
        resolve("b", Foreign("a_id", "x"), {("b", "a_id"): np.array([0, -1, 2])})
    np.testing.assert_array_equal(
        resolve("b", Foreign("a_id", "x"), {("b", "a_id"): np.array([2, 0, 1])}),
        [[5.0], [1.0], [3.0]],
    )


def test_schema_validation():
    with pytest.raises(ValueError):
        wired(tables(), (("orders", "customer_id", ForeignKey("shops")),))
    with pytest.raises(ValueError, match="no key column"):
        wired(tables(), FKEYS[1:], CROSSINGS)
    twice = FKEYS + (("orders", "referrer_id", ForeignKey("customers", RandomLink())),)
    referred = {**CROSSINGS, ("orders", "value"): (LinearEdge(Foreign("referrer_id", "value")),)}
    schema = wired(tables(), twice, referred)
    assert schema.source("orders", Foreign("referrer_id", "value")) == ("customers", "value")
    for bad, message in (
        ({("orders", "value"): (LinearEdge(Foreign("nothing", "value")),)}, "no key column"),
        ({("orders", "value"): (LinearEdge(Foreign("customer_id", "nothing")),)}, "unknown node"),
        (
            {("orders", "value"): (LinearEdge(Summary("orders", "customer_id", "amount", "sum")),)},
            "does not point",
        ),
        ({("orders", "value"): (LinearEdge(("customers", "value")),)}, "not a Foreign"),
    ):
        with pytest.raises(ValueError, match=message):
            wired(tables(), FKEYS, {**CROSSINGS, **bad})
    with pytest.raises(ValueError):
        Summary("orders", "customer_id", "amount", "median")
    with pytest.raises(ValueError):
        Summary("orders", "customer_id", "amount", "count", fill=0.0)
    with pytest.raises(ValueError):
        ("orders", "customer_id", ForeignKey("customers", nullable=1.0))
    with pytest.raises(ValueError):
        ("orders", "customer_id", ForeignKey("customers", fill=np.inf))
    looped = {
        **CROSSINGS,
        ("customers", "value"): (LinearEdge(Summary("orders", "customer_id", "value", "mean")),),
    }
    with pytest.raises(ValueError, match="acyclic"):
        wired(tables(), FKEYS, looped)
    schema = wired(tables(), FKEYS, CROSSINGS)
    with pytest.raises(ValueError):
        schema.sample({"customers": 10, "orders": 10})
    empty = schema.sample({"customers": 5, "orders": 0, "employees": 0}, seed=0)
    assert len(empty["orders"]) == 0 and list(empty["orders"]) == ["value", "amount", "customer_id"]
    assert not empty["customers"]["n_orders"].any()


def test_order_puts_every_node_after_its_parents(schema):
    position = {node: k for k, node in enumerate(schema.order)}
    assert set(position) == {
        (t, v)
        for t, scm in schema.tables.items()
        for v in (*scm.nodes, *map(Recorded, (*scm.columns, *scm.derived)), *map(Linked, scm.fkeys))
    }
    for table, scm in schema.tables.items():
        for name, reads in scm.graph.items():
            for parent in reads:
                assert position[table, parent] < position[table, name]
    for (table, name), edges in schema.crossings.items():
        for edge in edges:
            assert position[schema.source(table, edge.parent)] < position[table, name]


def test_influence_flows_child_to_parent_to_other_child():
    tables = {
        "a": Table({"total": Column(copy())}),
        "b": Table({"x": Column(Node())}),
        "c": Table({"from_a": Column(copy())}),
        "d": Table({"from_b": Column(copy()), "from_c": Column(copy())}),
    }
    fkeys = (
        ("b", "a_id", ForeignKey("a")),
        ("c", "a_id", ForeignKey("a")),
        ("d", "b_id", ForeignKey("b")),
        ("d", "c_id", ForeignKey("c")),
    )
    crossings = {
        ("a", "total"): (LinearEdge(Summary("b", "a_id", "x", "sum")),),
        ("c", "from_a"): (LinearEdge(Foreign("a_id", "total")),),
        ("d", "from_b"): (LinearEdge(Foreign("b_id", "x")),),
        ("d", "from_c"): (LinearEdge(Foreign("c_id", "from_a")),),
    }
    schema = wired(tables, fkeys, crossings)
    positions = [
        schema.order.index(node)
        for node in (("b", "x"), ("a", "total"), ("c", "from_a"), ("d", "from_c"))
    ]
    assert positions == sorted(positions)
    rows = {"a": 20, "b": 500, "c": 100, "d": 1000}
    frames, latents = schema.sample_with_latents(rows, seed=0)
    total = np.zeros(rows["a"])
    np.add.at(total, frames["b"]["a_id"].to_numpy(), latents["b"]["x"][:, 0])
    np.testing.assert_allclose(frames["a"]["total"], total)
    np.testing.assert_allclose(frames["c"]["from_a"], total[frames["c"]["a_id"].to_numpy()])
    np.testing.assert_allclose(
        frames["d"]["from_c"], frames["c"]["from_a"].to_numpy()[frames["d"]["c_id"].to_numpy()]
    )
    np.testing.assert_allclose(
        frames["d"]["from_b"], frames["b"]["x"].to_numpy()[frames["d"]["b_id"].to_numpy()]
    )


def test_edges_read_through_the_key_they_name():
    buyer_seller = Table({"buyer_value": Column(copy()), "seller_value": Column(copy())})
    both = Table({"value": Node(), "bought": Column(copy()), "sold": Column(copy())})
    fkeys = (
        ("orders", "buyer_id", ForeignKey("customers")),
        ("orders", "seller_id", ForeignKey("customers")),
    )
    crossings = {
        ("orders", "buyer_value"): (LinearEdge(Foreign("buyer_id", "value")),),
        ("orders", "seller_value"): (LinearEdge(Foreign("seller_id", "value")),),
        ("customers", "bought"): (
            LinearEdge(Summary("orders", "buyer_id", "buyer_value", "count")),
        ),
        ("customers", "sold"): (
            LinearEdge(Summary("orders", "seller_id", "seller_value", "count")),
        ),
    }
    schema = wired({"customers": both, "orders": buyer_seller}, fkeys, crossings)
    rows = {"customers": 50, "orders": 2000}
    frames, latents = schema.sample_with_latents(rows, seed=0)
    value = latents["customers"]["value"][:, 0]
    buyer = frames["orders"]["buyer_id"].to_numpy()
    seller = frames["orders"]["seller_id"].to_numpy()
    assert not np.array_equal(buyer, seller)
    np.testing.assert_array_equal(frames["orders"]["buyer_value"], value[buyer])
    np.testing.assert_array_equal(frames["orders"]["seller_value"], value[seller])
    np.testing.assert_array_equal(frames["customers"]["bought"], np.bincount(buyer, minlength=50))
    np.testing.assert_array_equal(frames["customers"]["sold"], np.bincount(seller, minlength=50))
    assert Table({"x": Column(Node())}).sample(5, seed=0).shape == (5, 1)
    assert Table({}).sample(4, seed=0).shape == (4, 0)


class BadLink:
    def __init__(self, index):
        self.index = index

    def sample(self, n_child, n_parent, rng):
        return self.index


def test_orphans_and_bad_inputs_surface_instead_of_looking_like_data():
    customers = Table(
        {"segment": Node(bias=(0.0, 0.0, 0.0), onehot=True, noise=Gumbel()), "value": Node()}
    )
    orders = Table(
        {
            "segment": Column(copy(3), categories=("a", "b", "c")),
            "amount": Column(copy(), marginal=LogNormal()),
        }
    )
    crossings = {
        ("orders", "segment"): (LinearEdge(Foreign("customer_id", "segment"), dim=3),),
        ("orders", "amount"): (LinearEdge(Foreign("customer_id", "value")),),
    }
    fkeys = (("orders", "customer_id", ForeignKey("customers", nullable=0.3, fill=0.0)),)
    schema = wired({"customers": customers, "orders": orders}, fkeys, crossings)
    frames = schema.sample({"customers": 20, "orders": 1000}, seed=0)
    orphan = frames["orders"]["customer_id"].isna()
    assert 0.2 < orphan.mean() < 0.4
    pd.testing.assert_series_equal(frames["orders"]["segment"].isna(), orphan, check_names=False)
    amount = frames["orders"]["amount"].mask(orphan)
    assert amount.isna().to_numpy().tolist() == orphan.tolist() and (amount.dropna() > 0).all()
    with pytest.raises(ValueError, match="integers"):
        schema.sample({"customers": 20.0, "orders": 10}, seed=0)
    unfilled = (("orders", "customer_id", ForeignKey("customers", nullable=0.3)),)
    with pytest.raises(ValueError, match="fill"):
        wired({"customers": customers, "orders": orders}, unfilled, crossings).sample(
            {"customers": 20, "orders": 10}, seed=0
        )
    complete = (("orders", "customer_id", ForeignKey("customers")),)
    assert (
        wired({"customers": customers, "orders": orders}, complete, crossings)
        .sample({"customers": 20, "orders": 10}, seed=0)["orders"]
        .notna()
        .all()
        .all()
    )
    childless = Table({**customers.nodes, "mean": copy()})
    unfilled_summary = {
        **crossings,
        ("customers", "mean"): (LinearEdge(Summary("orders", "customer_id", "amount", "mean")),),
    }
    with pytest.raises(ValueError, match="fill"):
        wired({"customers": childless, "orders": orders}, complete, unfilled_summary).sample(
            {"customers": 20, "orders": 10}, seed=0
        )
    with pytest.raises(ValueError, match="self-referential"):
        wired(tables(), (("orders", "customer_id", ForeignKey("customers", TreeLink())),))
    for bad in (np.zeros(10), np.zeros(9, dtype=int), np.full(10, 20), np.full(10, -2)):
        broken = wired(
            {"customers": customers, "orders": orders},
            (("orders", "customer_id", ForeignKey("customers", BadLink(bad), fill=0.0)),),
            crossings,
        )
        with pytest.raises(ValueError, match="link"):
            broken.sample({"customers": 20, "orders": 10}, seed=0)


def test_child_events_follow_their_parent_events():
    customers = Table({"signup": Column(Node(noise=DEFAULT_CALENDAR), "timestamp")})
    orders = Table(
        {
            "signup": copy(),
            "when": Column(
                Node((LinearEdge("signup"),), noise=Exponential(30 * 24 * 3600.0)), "timestamp"
            ),
        },
        time_column="when",
    )
    schema = wired(
        {"customers": customers, "orders": orders},
        (("orders", "customer_id", ForeignKey("customers")),),
        {("orders", "signup"): (LinearEdge(Foreign("customer_id", "signup")),)},
    )
    frames = schema.sample({"customers": 50, "orders": 500}, seed=0)
    signup = frames["customers"]["signup"].to_numpy()[frames["orders"]["customer_id"].to_numpy()]
    when = frames["orders"]["when"].to_numpy()
    assert (when >= signup).all() and frames["orders"]["when"].dtype == "datetime64[ns]"
    assert frames["customers"]["signup"].is_monotonic_increasing


def test_crossing_terms_join_a_standardized_signal():
    parent = Table({"id": PrimaryKey(), "x": Node(noise=Normal(5.0, 10.0))})
    child = Table({"id": PrimaryKey(), "y": Node(dim=1, noise=None, standardize=True)})
    crossings = {("c", "y"): (LinearEdge(Foreign("p_id", "x"), 3.0),)}
    schema = wired({"p": parent, "c": child}, (("c", "p_id", ForeignKey("p")),), crossings)
    frames, latents = schema.sample_with_latents({"p": 50, "c": 400}, seed=1)
    read = latents["p"]["x"][frames["c"]["p_id"].to_numpy(dtype=int)]
    assert np.allclose(latents["c"]["y"], standardize(3.0 * read))


def test_an_affinity_key_links_rows_by_their_nodes_and_never_in_a_cycle():
    parent = Table(
        {"id": PrimaryKey(), "u": Node(dim=2), "x": Node(MatrixEdge("u", np.ones((2, 1))))}
    )
    child = Table({"id": PrimaryKey(), "v": Node(dim=2), "y": Node(dim=1)})
    key = (("c", "p_id", ForeignKey("p", AffinityLink("v", "u", strength=5.0))),)
    schema = wired({"p": parent, "c": child}, key, {("c", "y"): LinearEdge(Foreign("p_id", "x"))})
    assert schema.order.index(("c", Linked("p_id"))) > schema.order.index(("c", "v"))
    frames, latents = schema.sample_with_latents({"p": 200, "c": 2000}, seed=0)
    chosen = latents["p"]["u"][frames["c"]["p_id"].to_numpy(dtype=int)]
    assert np.einsum("ij,ij->i", latents["c"]["v"], chosen).mean() > 1.0
    with pytest.raises(ValueError, match="acyclic"):
        wired(
            {"p": parent, "c": child},
            key,
            {("c", "v"): MatrixEdge(Foreign("p_id", "u"), np.eye(2))},
        )
    for link in (AffinityLink("y", "u"), AffinityLink("v", "nothing")):
        with pytest.raises(ValueError, match="equally wide"):
            wired({"p": parent, "c": child}, (("c", "p_id", ForeignKey("p", link)),))


def test_the_short_forms_mean_the_same_tables():
    matrix = np.array([[1.0, -1.0]])
    short = Table(
        {
            "x": Column(Node()),
            "y": Column(Node(LinearEdge("x", 2.0)), marginal=Uniform()),
            "k": Column(
                Node(MatrixEdge("x", matrix), onehot=True, noise=Gumbel()), categories=("a", "b")
            ),
        }
    )
    spelled = Table(
        {
            "x": Column(Node(), "numeric"),
            "y": Column(Node((LinearEdge("x", 2.0),)), "numeric", marginal=Uniform()),
            "k": Column(
                Node((MatrixEdge("x", matrix),), onehot=True, noise=Gumbel()),
                "categorical",
                categories=("a", "b"),
            ),
        }
    )
    expected = wired({"table": spelled}).sample({"table": 50}, seed=0)["table"]
    pd.testing.assert_frame_equal(short.sample(50, seed=0), expected)
    with pytest.raises(ValueError, match="one tuple"):
        Node(LinearEdge("x"), LinearEdge("y"))
    parent = Table({"id": PrimaryKey(), "x": Column(Node())})
    child = Table({"y": Column(Node(noise=None))})
    edge = LinearEdge(Foreign("k", "x"))
    one, tupled = (
        wired(
            {"p": parent, "c": child}, (("c", "k", ForeignKey("p")),), {("c", "y"): edges}
        ).sample({"p": 5, "c": 9}, seed=0)
        for edges in (edge, (edge,))
    )
    pd.testing.assert_frame_equal(one["c"], tupled["c"])


def test_a_history_reads_the_earlier_rows_of_the_same_parent_in_time():
    def orders(spend, **when):
        return {
            "customer_id": ForeignKey("customers", link=BurstLink("when", "rate", excitation=0.6)),
            "when": Timestamp("2020-01-01", "2021-01-01", **when),
            "shock": Hidden(),
            "spend": spend,
        }

    customers = Table({"id": PrimaryKey(), "rate": Hidden()})
    spend = Numeric(causes={"shock": 1.0, History("customer_id", "shock", 0.8): 1.0}, noise=0)
    schema = Schema({"customers": customers, "orders": Table(orders(spend), time_column="when")})
    assert "earlier shock by customer_id (decay 0.8)" in schema.explain()
    frames, latents = schema.sample_with_latents({"customers": 40, "orders": 600}, seed=0)
    frame, shock = frames["orders"], latents["orders"]["shock"][:, 0]
    assert not frame["when"].is_monotonic_increasing
    expected = shock.copy()
    for _, rows in frame.groupby("customer_id"):
        earlier = 0.0
        for row in rows.sort_values("when").index:
            expected[row] += earlier
            earlier = shock[row] + 0.8 * earlier
    np.testing.assert_allclose(latents["orders"]["spend"][:, 0], expected)
    loop = Numeric(causes={History("customer_id", "spend"): 1.0})
    for tables, error in (
        ({"orders": Table(orders(spend))}, "no time column"),
        ({"orders": Table(orders(loop), time_column="when")}, "acyclic"),
    ):
        with pytest.raises(ValueError, match=error):
            Schema({"customers": customers, **tables})
    wrong = Numeric(causes={History("buyer_id", "shock"): 1.0})
    with pytest.raises(ValueError, match="no key column 'buyer_id'"):
        Schema({"customers": customers, "orders": Table(orders(wrong), time_column="when")})
    blank = Table(orders(spend, missing=0.1), time_column="when")
    with pytest.raises(ValueError, match="needs every row's 'when'"):
        Schema({"customers": customers, "orders": blank}).sample(
            {"customers": 40, "orders": 600}, seed=0
        )
    with pytest.raises(ValueError, match="decay"):
        History("customer_id", "shock", 1.0)


def test_a_key_never_points_at_a_parent_created_after_the_row():
    customers = Table(
        {
            "id": PrimaryKey(),
            "rate": Node(),
            "joined": Column(Node(noise=DEFAULT_CALENDAR), "timestamp"),
        }
    )
    later = replace(DEFAULT_CALENDAR, start=pd.Timestamp("2010-01-01"))
    orders = Table(
        {"when": Column(Node(noise=later), "timestamp"), "taste": Node()}, time_column="when"
    )
    tables = {"customers": customers, "orders": orders}
    marginal = Column(Node(noise=DEFAULT_CALENDAR), "timestamp", marginal=Uniform(6.3e8, 1.7e9))
    given = Real(pd.date_range("1990-01-01", periods=100, freq="90D"))
    variants = (
        (tables, RandomLink()),
        (tables, HSBMLink((2,), (3,))),
        (tables, AffinityLink("taste", "rate")),
        (tables, BurstLink("when", "rate")),
        (
            {**tables, "customers": customers.like({**customers.table, "joined": marginal})},
            RandomLink(),
        ),
        (
            {**tables, "customers": customers.like({**customers.table, "joined": given})},
            RandomLink(),
        ),
    )
    for declared, link in variants:
        key = ForeignKey("customers", link, created="joined")
        schema = wired(declared, (("orders", "customer_id", key),))
        frames = schema.sample({"customers": 100, "orders": 2000}, seed=0)
        picked = frames["orders"]["customer_id"].to_numpy()
        joined = frames["customers"]["joined"].to_numpy()[picked]
        assert (frames["orders"]["when"].to_numpy() >= joined).all()
        ranks = frames["customers"]["joined"].rank().to_numpy()[picked]
        assert declared is not tables or ranks.mean() < 45
    for created in ("nothing", "id"):
        with pytest.raises(ValueError, match="creation times"):
            wired(tables, (("orders", "customer_id", ForeignKey("customers", created=created)),))
    tasted = ForeignKey("customers", BurstLink("taste", "rate"), created="joined")
    with pytest.raises(ValueError, match="orders its rows by the time column"):
        wired(tables, (("orders", "customer_id", tasted),))
    with pytest.raises(ValueError, match="created gates"):
        ForeignKey("customers", TreeLink(), created="joined")
    static = {"customers": customers, "orders": Table({"taste": Node()})}
    with pytest.raises(ValueError, match="no time column"):
        wired(static, (("orders", "customer_id", ForeignKey("customers", created="joined")),))
    with pytest.raises(ValueError, match="created gates"):
        ForeignKey("customers", unique=True, created="joined")
    early = replace(DEFAULT_CALENDAR, end=pd.Timestamp("1991-01-01"))
    first = {
        **tables,
        "orders": Table({"when": Column(Node(noise=early), "timestamp")}, time_column="when"),
    }
    schema = wired(first, (("orders", "customer_id", ForeignKey("customers", created="joined")),))
    with pytest.raises(ValueError, match="before any parent"):
        schema.sample({"customers": 100, "orders": 2000}, seed=0)


def test_a_key_with_ended_parents_raises_or_leaves_rows_empty_when_none_is_open():
    customers = Table(
        {
            "id": PrimaryKey(),
            "joined": Node(noise=Uniform(0.0, 5.0)),
            "left": Node(ReadEdge("joined"), noise=None, bias=(1.0,)),
            "back": Node(noise=None, bias=(0.0,)),
        }
    )
    when = Column(Node(noise=Uniform(5.0, 20.0)), "timestamp")
    orders = Table({"when": when}, time_column="when")
    lives = dict(created="joined", ended="left", returns="back")
    rows = {"customers": 50, "orders": 400}
    for unmatched in ("raise", "null"):
        key = ForeignKey("customers", unmatched=unmatched, **lives)
        schema = wired(
            {"customers": customers, "orders": orders}, (("orders", "customer_id", key),)
        )
        if unmatched == "raise":
            with pytest.raises(ValueError, match="no parent of 'customer_id' is open"):
                schema.sample(rows, seed=0)
            continue
        frames, latents = schema.sample_with_latents(rows, seed=0)
        times, ended = latents["orders"]["when"][:, 0], latents["customers"]["left"][:, 0]
        picked = frames["orders"]["customer_id"]
        empty = picked.isna().to_numpy()
        assert empty.any() and (times[empty] >= ended.min()).all()
        assert (times[~empty] < ended[picked[~empty].astype(int)]).all()
    with pytest.raises(ValueError, match="ended and returns go together"):
        ForeignKey("customers", created="joined", ended="left")


def test_replicated_rows_share_hidden_latents_and_differ_by_column_noise():
    counts = Affine(Poisson(2.0), loc=1.0)
    entries = {
        "h": Node(dim=2, standardize=True),
        "x": Column(Node(MatrixEdge("h", np.ones((2, 1))), noise=Normal(0.0, 0.1))),
        "y": Column(Node(MatrixEdge("h", np.ones((2, 1))), noise=None)),
        "after": Node(ReadEdge("x"), noise=Normal()),
    }
    table = Table(entries, replicates=counts)
    assert table.shared == {"h"}
    frame, latents = table.sample_with_latents(N, seed=0)
    units, sizes = np.unique(latents["h"], axis=0, return_inverse=True, return_counts=True)[1:]
    assert sizes.max() > 1 and len(sizes) < N / 2
    assert frame.groupby(units)["y"].nunique().max() == 1
    assert frame["x"].nunique() == len(np.unique(latents["after"])) == N
    alone = Table(entries).sample_with_latents(N, seed=0)[1]["h"]
    assert len(np.unique(alone, axis=0)) == N
    with pytest.raises(ValueError, match="whole counts"):
        Table(entries, replicates=Normal()).sample(N, seed=0)
    timed = {**entries, "t": Column(Node(noise=DEFAULT_CALENDAR), "timestamp")}
    for bad in (
        {"table": timed, "time_column": "t", "replicates": counts},
        {"table": {**entries, "p_id": ForeignKey("p")}, "replicates": counts},
        {"table": entries, "replicates": 3},
    ):
        with pytest.raises(ValueError, match="replicates"):
            Table(**bad)
