from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from plurel.distributions import (
    AutoRegressive,
    Ball,
    Beta,
    Correlated,
    Dirichlet,
    Exponential,
    Gamma,
    Grid,
    Laplace,
    LogNormal,
    Mixture,
    NegativeBinomial,
    Normal,
    Pareto,
    Poisson,
    Regimes,
    StudentT,
    TimeSeries,
    Uniform,
)
from plurel.draw import Run
from plurel.graph import (
    REDUCTIONS,
    Foreign,
    ForestEdge,
    FourierEdge,
    History,
    LinearEdge,
    LookupEdge,
    MatrixEdge,
    MLPEdge,
    NearestEdge,
    ProductEdge,
    QuadraticEdge,
    QuantileEdge,
    ReadEdge,
    SeasonEdge,
    SoftClusterEdge,
    Summary,
    TreeEdge,
    bin_levels,
    level_edges,
)
from plurel.io import create_database
from plurel.layouts import Layered, ReverseRandomTree
from plurel.links import RETURN_SPANS, AffinityLink, BurstLink, TreeLink
from plurel.prior import (
    CALENDARS,
    COUNTS,
    HEAVY,
    LEAST_ROWS,
    LIFE,
    CategoryPrior,
    Choices,
    ColumnPrior,
    DagPrior,
    DerivedPrior,
    EdgePrior,
    GatherPrior,
    GroupPrior,
    IntegersRange,
    KeyPrior,
    LinkPrior,
    LogIntegersRange,
    LogRange,
    MissingPrior,
    NodePrior,
    Range,
    ReadoutPrior,
    SchemaPrior,
    SelfReferencePrior,
    SeriesPrior,
    SimplexPrior,
    SizePrior,
    TablePrior,
    TablesPrior,
    TimedPrior,
    TimePrior,
    _grow,
)
from plurel.random import generator

GROUPS = ("group", "subgroup")


def _derived(name: str) -> bool:
    return name[0] == "d" and name[1:].isdigit()


def test_choices_and_ranges_draw_within_their_declarations():
    rng = np.random.default_rng(0)
    weighted = Choices(("a", "b", "c"), (0.0, 1.0, 3.0))
    draws = [weighted.draw(rng) for _ in range(2000)]
    assert "a" not in draws and 0.6 < draws.count("c") / 2000 < 0.9
    assert Choices((7,)).draw(rng) == 7
    log_ints = [LogIntegersRange(1, 32).draw(rng) for _ in range(4000)]
    assert min(log_ints) == 1 and max(log_ints) == 32 and np.median(log_ints) < 8
    counts = np.bincount([IntegersRange(2, 4).draw(rng) for _ in range(6000)], minlength=5)[2:]
    assert (abs(counts / 6000 - 1 / 3) < 0.03).all()
    floats = [Range(-1.0, 1.0).draw(rng) for _ in range(2000)]
    assert -1.0 <= min(floats) and max(floats) < 1.0 and abs(np.mean(floats)) < 0.1
    logs = [LogRange(0.01, 100.0).draw(rng) for _ in range(2000)]
    assert 0.01 <= min(logs) and max(logs) < 100.0 and 0.5 < np.median(logs) < 2.0
    for bad in (
        lambda: Choices(()),
        lambda: Choices((1, 2), (1.0,)),
        lambda: Choices((1, 2), (0.0, 0.0)),
        lambda: Range(2.0, 1.0),
        lambda: LogRange(0.0, 1.0),
        lambda: LogIntegersRange(0, 4),
    ):
        with pytest.raises(ValueError):
            bad()


def observed(scm, column):
    """Share of the rows a prior table's column is observed in."""
    if isinstance(column.missing, str):
        return scm.nodes[column.missing].edges[0].probabilities[0]
    return 1.0 - column.missing


def scarce(scm):
    """The largest group of a prior table's columns blank on the same rows in 90% or more."""
    groups: dict[str, list[str]] = {}
    for name, column in scm.columns.items():
        if isinstance(column.missing, str) and observed(scm, column) <= 0.1:
            groups.setdefault(column.missing, []).append(name)
    return max(groups.values(), key=len, default=[])


def by_own_value(scm, column):
    """Whether a prior table's column is blank in a block whose indicator reads a column."""
    if not isinstance(column.missing, str):
        return False
    return scm.nodes[scm.nodes[column.missing].parents[0]].parents[0] in scm.columns


def bound(schema):
    """Each key of the schema with the table and column holding it."""
    return [
        SimpleNamespace(table=table, column=column, parent=fk.parent, nullable=fk.nullable)
        for (table, column), fk in schema.keys.items()
    ]


def test_table_prior_realizes_valid_diverse_tables():
    prior = TablePrior()
    families, kinds, ops, noises, missing, calendars = (set() for _ in range(6))
    for seed in range(120):
        time = seed % 2 == 1
        scm = prior.realize(seed, time=time)
        assert prior.realize(seed, time=time).order == scm.order
        frame = scm.sample(200, seed=seed)
        assert frame.equals(scm.sample(200, seed=seed)) and len(frame) == 200
        extra = sum(n in frame for n in GROUPS) + sum(map(_derived, frame))
        assert scm.pkey_column == "id" and 3 <= len(frame.columns) - extra <= 2002
        assert 2 <= sum(name.startswith("n") for name in scm.nodes) <= 32
        for name, node in scm.nodes.items():
            if node.op == "concat":
                assert node.dim == sum(scm.nodes[p].dim for p in node.parents)
            elif name[0] == "f":
                assert node.dim == scm.nodes[scm.nodes[node.parents[0]].parents[0]].dim
            elif name[0] != "s":
                assert 1 <= node.dim <= 32
            families.update(type(edge) for edge in node.edges if not isinstance(edge, ReadEdge))
            ops.add(node.op)
            if not node.parents and not node.onehot and name not in ("time", "parts"):
                noises.add(type(node.noise))
                assert time or not isinstance(node.noise, TimeSeries)
        for name, column in scm.columns.items():
            kinds.add(column.kind)
            if column.kind != "key":
                missing.add("block" if isinstance(column.missing, str) else column.missing > 0)
        if time:
            calendars.add(scm.nodes["time"].noise)
    assert families == {
        LinearEdge,
        LookupEdge,
        MatrixEdge,
        NearestEdge,
        MLPEdge,
        TreeEdge,
        ForestEdge,
        FourierEdge,
        QuadraticEdge,
        SeasonEdge,
        SoftClusterEdge,
        ProductEdge,
        QuantileEdge,
    }
    assert kinds == {"key", "numeric", "categorical", "timestamp"}
    assert ops == set(REDUCTIONS)
    assert noises == {
        Normal,
        Uniform,
        Mixture,
        Beta,
        Exponential,
        LogNormal,
        Pareto,
        Poisson,
        Laplace,
        StudentT,
        Gamma,
        NegativeBinomial,
        TimeSeries,
        Ball,
        Correlated,
    }
    assert missing == {False, True, "block"}
    assert len(calendars) > 1


def test_table_prior_knobs_are_respected():
    never = Range(0.0, 0.0)
    plain = TablePrior(
        nodes=NodePrior(categorical_share=never),
        categories=CategoryPrior(binned_share=never),
        missing=None,
        groups=None,
        time=TimePrior(series=SeriesPrior(share=never), drift=None, seasons=None),
    )
    for seed in range(10):
        scm = plain.realize(seed, time=True)
        assert not any(m.onehot for m in scm.nodes.values())
        assert not any(isinstance(m.noise, TimeSeries) for m in scm.nodes.values())
        assert all(c.kind != "categorical" for c in scm.columns.values())
        assert all(c.missing == 0.0 for c in scm.columns.values())
        assert not scm.sample(50, seed=seed).isna().any().any()
    seasonal = TablePrior(
        time=TimePrior(series=SeriesPrior(share=Range(1.0, 1.0))),
        nodes=NodePrior(categorical_share=never),
    )
    parts = set()
    for seed in range(5):
        scm = seasonal.realize(seed, time=True)
        roots = [
            n
            for n, m in scm.nodes.items()
            if n[0] == "n"
            and not m.onehot
            and not set(m.parents) - {"time", "clock", "g", f"r{n[1:]}"}
        ]
        assert roots
        for n in roots:
            node, raw = scm.nodes[n], scm.nodes[f"r{n[1:]}"].noise
            assert isinstance(raw, TimeSeries) and node.standardize and node.noise is None
            assert any(isinstance(e, SeasonEdge) for e in node.edges)
            parts |= {type(raw.noise)} | {("persistent", s.persistent) for s in raw.shocks}
            if isinstance(raw.noise, Regimes):
                parts.add(("clustered", raw.noise.vol_scale > 0))
        assert not any(
            isinstance(m.noise, TimeSeries) for m in seasonal.realize(seed).nodes.values()
        )
    single = TablePrior(
        time=TimePrior(series=SeriesPrior(share=Range(1.0, 1.0))),
        dag=DagPrior(count=IntegersRange(1, 1)),
        nodes=NodePrior(categorical_share=never),
    )
    assert all(
        {"r0", "time"} <= set(single.realize(s, time=True).nodes["n0"].parents) for s in range(8)
    )
    assert parts == {AutoRegressive, Regimes} | {
        (part, flag) for part in ("persistent", "clustered") for flag in (True, False)
    }
    fitted = TablePrior(edges=EdgePrior(families=Choices(("lookup", "nearest", "matrix"))))
    for seed in range(10):
        scm = fitted.realize(seed)
        for node in scm.nodes.values():
            for edge in node.edges:
                width = scm.nodes[edge.parent].dim if node.op == "concat" else node.dim
                if isinstance(edge, LookupEdge):
                    assert scm.nodes[edge.parent].dim == 1 and width == 1 and not node.onehot
                if isinstance(edge, NearestEdge):
                    assert edge.dim == width >= 2
        scm.sample(50, seed=seed)
    for families in (("linear",), ("lookup", "nearest")):
        with pytest.raises(ValueError, match="fits any widths"):
            TablePrior(edges=EdgePrior(families=Choices(families)))
    with pytest.raises(ValueError, match="class_count starts at two"):
        NodePrior(class_count=IntegersRange(1, 5))
    with pytest.raises(ValueError, match="bin_count starts at two"):
        CategoryPrior(bin_count=IntegersRange(1, 5))
    wide = TablePrior(
        nodes=NodePrior(class_count=IntegersRange(5, 8)),
        categories=CategoryPrior(bin_count=IntegersRange(5, 8)),
    )
    for seed in range(10):
        columns = wide.realize(seed).columns.values()
        assert all(len(c.categories) >= 5 for c in columns if c.kind == "categorical")
    single = TablePrior(
        dag=DagPrior(count=IntegersRange(1, 1)),
        columns=ColumnPrior(count=IntegersRange(1, 1)),
        categories=CategoryPrior(binned_share=never),
        missing=None,
        groups=None,
    )
    scm = single.realize(0)
    assert len(scm.hidden) <= 2 and set(scm.nodes["n0"].parents) <= {"g"}
    assert scm.sample(5, seed=0).shape[0] == 5


def test_table_prior_columns_read_the_hidden_blocks():
    for seed in range(20):
        scm = TablePrior().realize(seed, time=seed % 2 == 1)
        latents = scm.sample_with_latents(2000, seed=seed)[1]
        for name, column in scm.columns.items():
            if column.kind == "key" or not column.node.parents or _derived(name):
                continue
            assert column.node.parents[0] in scm.hidden
            block, edge = latents[column.node.parents[0]], column.node.edges[0]
            if isinstance(edge, ReadEdge):
                read = block if edge.slot is None else block[:, [edge.slot]]
                np.testing.assert_array_equal(latents[name], read)
            elif (block @ edge.matrix).std() > 0:
                noise = column.node.noise
                expected = 1.0 / np.hypot(1.0, noise.scale if noise else 0.0)
                corr = np.corrcoef(latents[name][:, 0], (block @ edge.matrix)[:, 0])[0, 1]
                assert corr > expected - 0.1


def test_table_prior_columns_past_the_slots_are_projections():
    prior = TablePrior(
        dag=DagPrior(count=IntegersRange(2, 2), width=IntegersRange(2, 2)),
        nodes=NodePrior(ops=Choices(("sum",)), categorical_share=Range(0.0, 0.0)),
        columns=ColumnPrior(count=IntegersRange(10, 10), irrelevant_share=Range(0.0, 0.0)),
        derived=DerivedPrior(share=Range(0.0, 0.0)),
        simplex=None,
    )
    for seed in range(5):
        scm = prior.realize(seed)
        edges = [
            c.node.edges[0] for n, c in scm.columns.items() if c.kind != "key" and n not in GROUPS
        ]
        assert len(edges) == 10 and sum(isinstance(edge, ReadEdge) for edge in edges) <= 4
        scm.sample(50, seed=seed)
    narrow = replace(prior, dag=replace(prior.dag, width=IntegersRange(1, 1))).realize(0)
    assert len(set(narrow.columns) - set(GROUPS)) == 11


def test_table_prior_nodes_are_at_most_as_wide_as_the_columns_reading_them():
    wide = 0
    for seed in range(40):
        scm = TablePrior().realize(seed)
        latents = scm.sample_with_latents(50, seed=seed)[1]
        reads: dict[str, int] = {}
        for column in scm.columns.values():
            for parent in column.node.parents if column.kind != "key" else ():
                parent = scm.nodes[parent].parents[0] if parent[0] == "s" else parent
                reads[parent] = reads.get(parent, 0) + 1
        for name, count in reads.items():
            if name[0] == "n" and name[1:].isdigit() and not scm.nodes[name].onehot:
                assert latents[name].shape[1] <= count
                wide += latents[name].shape[1] > 1
    assert wide >= 10


def _dense(scm, name: str) -> bool:
    """Whether a frame column, or every column a derived one reads, is observed in half the rows."""
    inputs = scm.derived[name].inputs if name in scm.derived else (name,)
    return all(observed(scm, scm.columns[i]) >= 0.5 for i in inputs)


def test_table_prior_columns_are_almost_never_constant():
    constant, columns = 0, 0
    for seed in range(120):
        scm = TablePrior().realize(seed)
        frame = scm.sample(500, seed=seed)
        dense = [n for n in frame if _dense(scm, n)]
        constant += int(frame[dense].nunique().le(1).sum())
        columns += len(dense)
    assert constant <= columns / 1000


def test_narrow_tables_draw_few_nodes_unless_the_ratio_is_off():
    def drawn(scm) -> int:
        return sum(1 for name in scm.nodes if name[0] == "n" and name[1:].isdigit())

    narrow = TablePrior(
        columns=ColumnPrior(count=IntegersRange(2, 4)), dag=DagPrior(count=IntegersRange(2, 32))
    )
    assert all(drawn(narrow.realize(seed)) <= 6 for seed in range(30))
    two = replace(narrow, columns=ColumnPrior(count=IntegersRange(2, 2)))
    assert drawn(two.realize(0)) <= 3
    free = replace(narrow, dag=DagPrior(count=IntegersRange(8, 8), column_ratio=None))
    assert drawn(free.realize(0)) == 8
    one = replace(narrow, dag=DagPrior(count=IntegersRange(1, 1)))
    assert drawn(one.realize(0)) == 1
    for ratio in (0.0, np.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            TablePrior(dag=DagPrior(column_ratio=ratio))
    with pytest.raises(ValueError, match="dag.count starts above"):
        replace(free, dag=replace(free.dag, column_ratio=1.5))


def test_table_prior_caps_concat_widths():
    concat_heavy = DagPrior(
        count=IntegersRange(16, 16), column_ratio=None, width=LogIntegersRange(1, 4)
    )
    nodes = NodePrior(ops=Choices(("concat", "sum"), (1.0, 1.0)))
    free = [TablePrior(dag=concat_heavy, nodes=nodes).realize(seed) for seed in range(30)]
    assert max(m.dim for scm in free for m in scm.nodes.values() if not m.onehot) > 16
    capped = replace(concat_heavy, max_width=16)
    capped = [TablePrior(dag=capped, nodes=nodes).realize(seed) for seed in range(30)]
    assert all(m.dim <= 16 for scm in capped for m in scm.nodes.values() if not m.onehot)
    # concat nodes wider than any drawn width remain
    assert any(m.op == "concat" and m.dim > 4 for scm in capped for m in scm.nodes.values())
    for seed, scm in enumerate(capped):
        scm.sample(50, seed=seed)


def test_missing_blocks_blank_each_column_where_their_indicator_is_highest_at_its_own_rate():
    always = Range(1.0, 1.0)
    prior = TablePrior(missing=MissingPrior(share=always, structured_share=always))
    sizes, counts, rates, owned = [], set(), [], 0
    for seed in range(20):
        scm = prior.realize(seed)
        frame, latents = scm.sample_with_latents(2000, seed=seed)
        blocks: dict[str, list[str]] = {}
        for name, column in scm.columns.items():
            if (
                column.kind != "key"
                and name not in GROUPS
                and column.node.parents
                and "parts" not in column.node.parents
            ):
                assert isinstance(column.missing, str)
                blocks.setdefault(scm.nodes[column.missing].parents[0], []).append(name)
        sparse = any(observed(scm, column) <= 0.1 for column in scm.columns.values())
        assert len(blocks) <= 3 + sparse
        masks = {block: frame[names[0]].isna().to_numpy() for block, names in blocks.items()}
        assert len({mask.tobytes() for mask in masks.values()}) == len(masks)
        counts.add(len(blocks))
        for indicator, names in blocks.items():
            assert scm.nodes[indicator].dim == 1 and len(scm.nodes[indicator].parents) == 1
            if by_own_value(scm, scm.columns[names[0]]):
                assert scm.nodes[indicator].parents[0] == names[0]
                owned += 1
            score = latents[indicator][:, 0]
            for name in names:
                blank = frame[name].isna().to_numpy()
                assert score[blank].min() >= score[~blank].max()
                assert abs(blank.mean() - (1.0 - observed(scm, scm.columns[name]))) < 0.01
            sizes.append(len(names))
            seen = np.array([observed(scm, scm.columns[name]) for name in names])
            assert np.ptp(np.log(seen / (1.0 - seen))) <= 2.0 + 1e-9
            rates.append(len(set(seen)))
    assert max(sizes) > 5 and {1, 2, 3} <= counts and owned > 2 and max(rates) > 2


def test_columns_of_a_prior_table_read_distinct_slots():
    for seed in range(100):
        scm = TablePrior().realize(seed)
        reads = [
            (column.node.edges[0].parent, column.node.edges[0].slot)
            for name, column in scm.columns.items()
            if column.kind != "key"
            and name not in GROUPS
            and column.node.parents
            and not _derived(name)
            and isinstance(column.node.edges[0], ReadEdge)
        ]
        assert len(reads) == len(set(reads))


def test_fitted_edges_are_trees_grown_on_a_drawn_function():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 3))
    y = np.stack([np.sin(x[:, 0]) + x[:, 1], x[:, 2] ** 2], axis=1)
    error = {}
    for depth in (2, 10):
        tree = ForestEdge("h", *(part[None] for part in _grow(x, y, depth, rng)))
        reached = tree.apply(x)
        assert len(np.unique(reached[:, 0])) <= 2**depth
        for value in np.unique(reached, axis=0):
            rows = (reached == value).all(1)
            np.testing.assert_allclose(y[rows].mean(0), value)
        error[depth] = ((reached - y) ** 2).mean()
    assert error[10] < 0.5 * error[2]

    class AtTheTop:
        def integers(self, n):
            return 0

        def uniform(self, low, high):
            return high

    leaf = _grow(x, y, 3, AtTheTop())
    assert (leaf[0] == -1).all() and np.allclose(leaf[2][0], y.mean(0))
    fitted = TablePrior(edges=EdgePrior(families=Choices(("fitted",))))
    constant, columns = 0, 0
    for seed in range(20):
        scm = fitted.realize(seed)
        frame = scm.sample(400, seed=seed).select_dtypes("number")
        dense = [name for name in frame if _dense(scm, name)]
        constant += int(frame[dense].nunique().le(1).sum())
        columns += len(dense)
    assert constant <= columns / 1000


def test_a_prior_needs_a_weighted_family_that_fits_any_widths():
    with pytest.raises(ValueError, match="positive weight"):
        TablePrior(edges=EdgePrior(families=Choices(("linear", "mlp"), (1.0, 0.0))))


def test_a_negated_shaped_range_mirrors_its_shape():
    rng = np.random.default_rng(0)
    assert np.mean([(-Range(0.0, 1.0, shape=(9.0, 1.0))).draw(rng) for _ in range(2000)]) < -0.85


def test_warping_gives_each_realization_its_own_style():
    rng = np.random.default_rng(0)
    tight = Range(0.0, 1.0, shape=(1000.0, 1000.0))
    assert all(abs(tight.draw(rng) - 0.5) < 0.1 for _ in range(100))
    skewed = LogIntegersRange(1, 32, shape=(0.5, 20.0))
    assert np.median([skewed.draw(rng) for _ in range(500)]) == 1
    warped = IntegersRange(2, 8).warp(rng)
    assert warped.shape is not None and all(2 <= warped.draw(rng) <= 8 for _ in range(200))
    choices = Choices(("a", "b", "c"), (1.0, 1.0, 0.0)).warp(rng)
    assert choices.values == ("a", "b", "c") and choices.weights[2] == 0.0
    prior = TablePrior().warp(rng)
    assert prior.dag.count.shape is not None and prior.edges.families.weights is not None
    assert prior.edges.fourier_frequency_count == TablePrior().edges.fourier_frequency_count
    assert prior.groups == TablePrior().groups, "fixed settings are not warped"
    cheap = TablePrior(
        edges=EdgePrior(families=Choices(("matrix",))),
        columns=ColumnPrior(count=IntegersRange(2, 100)),
    )
    meta = [np.mean([m.dim for m in cheap.realize(seed).nodes.values()]) for seed in range(300)]
    flat = [
        np.mean(
            [m.dim for m in cheap.build(np.random.default_rng(seed), time=False).nodes.values()]
        )
        for seed in range(300)
    ]
    assert np.var(meta) > 1.5 * np.var(flat)


def test_warps_nest_so_tables_follow_their_database():
    rng = np.random.default_rng(0)
    database = Range(0.0, 1.0, shape=(9000.0, 1000.0))  # prefers 0.9
    locations = [(lambda s: s[0] / sum(s))(database.warp(rng).shape) for _ in range(200)]
    assert abs(np.median(locations) - 0.9) < 0.02
    edge = Range(0.0, 1.0, shape=(1e-9, 1.0))  # a preference all at 0
    assert all(0.0 < edge.warp(rng).shape[0] for _ in range(50))
    loose = Range(0.0, 1.0, shape=(0.05, 0.05))  # a database with a weak preference
    nested = [(lambda s: s[0] / sum(s))(loose.warp(rng).shape) for _ in range(400)]
    assert np.mean([min(x, 1 - x) < 0.05 for x in nested]) < 0.2, "tables pushed to the ends"
    database = SchemaPrior().warp(rng)
    assert database.table_prior.edges.families.weights is not None
    assert database.table_prior.dag.count.shape is not None


SMALL = dict(
    sizes=SizePrior(entity=IntegersRange(60, 120), activity=IntegersRange(300, 600)),
    links=LinkPrior(level_count=IntegersRange(1, 3)),
)


def summarized(schema, table):
    """Nodes with a summary among their ancestors, which no key may read."""
    scm, tainted = schema.tables[table], set()
    for name in scm.order:
        edges = schema.crossings.get((table, name), ())
        if any(isinstance(e.parent, Summary) for e in edges) or any(
            p in tainted for p in scm.nodes[name].parents
        ):
            tainted.add(name)
    return tainted


def ancestors(scm, name):
    """The nodes a node reads within its table, directly or through others."""
    found, stack = set(), list(scm.nodes[name].parents)
    while stack:
        if (node := stack.pop()) not in found:
            found.add(node)
            stack += scm.nodes[node].parents
    return found


def test_schema_prior_realizes_databases_that_influence_each_other_both_ways():
    prior = SchemaPrior(**SMALL)
    seen = set()
    for seed in range(25):
        schema = prior.realize(seed)
        assert prior.realize(seed).order == schema.order
        rows = prior.rows(schema, seed)
        referenced = {fk.parent for fk in bound(schema) if fk.parent != fk.table}
        for table, count in rows.items():
            scm = schema.tables[table]
            assert table in referenced or scm.time_column == "time"
            assert scm.time_column or not any(n.startswith("time") for n in scm.nodes)
            if table not in referenced:
                assert 300 <= count <= 600
                continue
            least = prior.least(schema, table)
            assert LEAST_ROWS <= least <= count <= 120
            static = [
                k.table
                for k in bound(schema)
                if k.parent == table and schema.tables[k.table].time_column is None
            ]
            assert all(count <= max(rows[s], least) for s in static if s != table)
            if count < 60:
                seen.add("lookup")
        frames, latents = schema.sample_with_latents(rows, seed=seed)
        for table, scm in schema.tables.items():
            timed = [fk for fk in bound(schema) if fk.table == table]
            timed = [fk for fk in timed if schema.tables[fk.parent].time_column]
            assert scm.time_column or not timed
            if timed:
                seen.add("timed parent" if len(timed) == 1 else "timed parents")
                assert scm.nodes["time"].op == "max"
                assert {e.parent for e in scm.nodes["time"].edges} == {
                    f"time_{fk.column}" for fk in timed
                }
                latest = np.datetime64(0, "ns")
                for fk in timed:
                    assert fk.nullable == 0.0 and fk.parent != table
                    (edge,) = scm.nodes[f"time_{fk.column}"].edges
                    assert edge.parent == Foreign(fk.column, "time")
                    parent_time = frames[fk.parent]["time"].to_numpy()[frames[table][fk.column]]
                    assert (frames[table]["time"].to_numpy() >= parent_time).all()
                    latest = np.maximum(latest, parent_time)
                if scm.nodes["time"].noise is None:
                    seen.add("same time")
                    assert (frames[table]["time"].to_numpy() == latest).all()
                if table in referenced:
                    seen.add("timed chain")
            if len(scm.fkeys) > 1 and set(frames[table]) == {*scm.fkeys, "time"}:
                seen.add("bridge")
        assert all(len(frames[t]) == n for t, n in rows.items())
        pairs = [(fk.table, fk.parent) for fk in bound(schema)]
        if len(pairs) > len(set(pairs)):
            seen.add("duplicate")
        summarized_keys = {
            (e.parent.table, e.parent.key)
            for edges in schema.crossings.values()
            for e in edges
            if isinstance(e.parent, Summary)
        }
        for fk in bound(schema):
            if fk.table != fk.parent and schema.tables[fk.table].time_column is None:
                seen.add("aggregate" if (fk.table, fk.column) in summarized_keys else "silent key")
        for (table, column), fk in schema.keys.items():
            if isinstance(fk.link, BurstLink):
                seen.add("burst")
                assert fk.link.child == schema.tables[table].time_column == "time"
                rate = schema.tables[fk.parent].nodes[fk.link.parent]
                assert rate.dim == 1 and not schema.tables[fk.parent].nodes[rate.parents[0]].parents
            if isinstance(fk.link, AffinityLink):
                seen.add("affinity")
                for side, node in ((table, fk.link.child), (fk.parent, fk.link.parent)):
                    anchor, *clock = schema.tables[side].nodes[node].parents
                    timed = schema.tables[side].time_column is not None
                    calendar = timed and not schema.tables[side].nodes["time"].edges
                    assert clock == (["clock"] if calendar else [])
                    for source in (anchor, *clock):
                        assert not schema.tables[side].nodes[source].parents
                        assert (side, source) not in schema.crossings
                    assert (side, node) not in schema.crossings
                    if clock:
                        seen.add("timed affinity")
                        assert isinstance(schema.tables[side].nodes["clock"].noise, TimeSeries)
        for (table, name), edges in schema.crossings.items():
            scm = schema.tables[table]
            if name.startswith("time_"):
                assert scm.time_column and edges == (ReadEdge(Foreign(name[5:], "time")),)
                continue
            assert name[0] in "nm" and name[1:].isdigit() or name.startswith(("via_", "x_"))
            for tail in (edge.parent for edge in edges):
                if isinstance(tail, Summary):
                    seen.add("aggregate")
                    assert scm.time_column is None
                    assert schema.tables[tail.table].time_column is None
                    assert (tail.fill is None) == (tail.how in ("count", "sum"))
                    if schema.tables[tail.table].nodes[tail.node].dim > 1:
                        seen.add("wide aggregate")
                elif isinstance(tail, History):
                    seen.add("history")
                    assert scm.time_column is not None and scm.nodes[name].parents
                    assert not scm.nodes[tail.node].parents and tail.node in ancestors(scm, name)
                    keys = {e.parent.key for e in edges if isinstance(e.parent, History)}
                    if len(keys) > 1:
                        seen.add("history over two keys")
                else:
                    seen.add("gather")
                    fk = schema.keys[table, tail.key]
                    assert tail.node not in summarized(schema, fk.parent)
                    assert name in scm.hidden
                    if isinstance(fk.link, TreeLink):
                        seen.add("self")
                        assert scm.time_column is None
        db = create_database(schema, frames)
        for share in np.linspace(0.05, 0.95, 7):
            cut = db.upto(db.min_timestamp + (db.max_timestamp - db.min_timestamp) * share)
            for table in cut.table_dict.values():
                for column, parent in table.fkey_col_to_pkey_table.items():
                    assert table.df[column].dropna().lt(len(cut.table_dict[parent].df)).all()
        entities = [t for t in sorted(referenced) if schema.tables[t].time_column is not None]
        for table in entities if seed % 3 == 0 else []:
            above, stack = {table}, [table]
            while stack:
                child = stack.pop()
                found = {fk.parent for fk in bound(schema) if fk.table == child} | {
                    e.parent.table
                    for (t, _), edges in schema.crossings.items()
                    for e in edges
                    if t == child and isinstance(e.parent, Summary)
                }
                found -= above
                above |= found
                stack += found
            more = {t: n if t in above else 2 * n for t, n in rows.items()}
            again = schema.sample(more, seed=seed)
            pd.testing.assert_frame_equal(again[table], frames[table])
    assert seen == {
        "gather",
        "aggregate",
        "silent key",
        "self",
        "duplicate",
        "wide aggregate",
        "affinity",
        "timed affinity",
        "burst",
        "history",
        "history over two keys",
        "timed parent",
        "timed parents",
        "timed chain",
        "same time",
        "bridge",
        "lookup",
    }


def test_schema_prior_gathers_observed_nodes_along_paths_of_keys():
    prior = SchemaPrior(
        **SMALL,
        tables=TablesPrior(
            count=IntegersRange(5, 7), layouts=Choices((ReverseRandomTree(), Layered(3, 0.1)))
        ),
        gathers=GatherPrior(
            count=IntegersRange(3, 3), observed_share=Range(1.0, 1.0), path_share=Range(0.7, 0.7)
        ),
    )
    lengths, sources, readers = [], [], []
    for seed in range(30):
        if seed >= 6 and set(lengths) == {2, 3}:
            break
        schema = prior.realize(seed)
        observed = {
            (table, p)
            for table, scm in schema.tables.items()
            for c in scm.nodes
            if c in scm.columns or c.startswith("o_")
            for p in scm.nodes[c].parents
        }
        for (table, name), edges in schema.crossings.items():
            if name.startswith("via_"):
                continue
            for tail in (e.parent for e in edges if isinstance(e.parent, Foreign)):
                parent = schema.keys[table, tail.key].parent
                if parent != table and tail.node[0] in "nv":
                    readers.append((table, name) in observed)
                    if tail.node[0] == "n":
                        sources.append((parent, tail.node) in observed)
        read = {
            (schema.keys[table, e.parent.key].parent, e.parent.node)
            for (table, _), edges in schema.crossings.items()
            for e in edges
            if isinstance(e.parent, Foreign)
        }
        for table, scm in schema.tables.items():
            for name in [n for n in scm.nodes if n.startswith("via_")]:
                assert name in scm.hidden
                length, node, at = 1, scm.nodes[name], table
                while at is not None:
                    (edge,) = node.edges
                    assert isinstance(edge, ReadEdge) and isinstance(edge.parent, Foreign)
                    at = schema.keys[at, edge.parent.key].parent
                    node, length = schema.tables[at].nodes[edge.parent.node], length + 1
                    assert node.dim == edge.dim
                    at = at if edge.parent.node.startswith("via_") else None
                if (table, name) in read:
                    lengths.append(length)
        schema.sample(prior.rows(schema, seed), seed=seed)
    assert set(lengths) == {2, 3}
    assert np.mean(sources) > 0.8 and np.mean(readers) > 0.8


def test_schema_prior_columns_read_a_term_one_parent_column_records():
    prior = SchemaPrior(
        **SMALL,
        tables=TablesPrior(count=IntegersRange(3, 5)),
        readout=ReadoutPrior(share=Range(1.0, 1.0), weight=Range(1.0, 1.0)),
    )
    agree, covered, fresh = [], [], 0
    for seed in range(6):
        schema = prior.realize(seed)
        frames, latents = schema.sample_with_latents(prior.rows(schema, seed), seed=seed)
        for table, scm in schema.tables.items():
            if not any(fk.parent != table for fk in scm.fkeys.values()):
                continue
            for name, column in scm.columns.items():
                own = scm.nodes.get(f"o_{name}", scm.nodes.get(name))
                if own is None or not own.parents:
                    continue
                if not all(p[0] == "n" and p[1:].isdigit() for p in own.parents):
                    continue
                gathered = f"x_{name}"
                covered.append(gathered in ancestors(scm, name))
                if not covered[-1]:
                    continue
                (edge,) = schema.crossings[table, gathered]
                key, read = edge.parent.key, edge.parent.node
                parent = schema.keys[table, key].parent
                above = schema.tables[parent]
                assert parent != table and read in above.hidden
                assert any(read in ancestors(above, c) for c in above.columns if c in above.nodes)
                assert read not in summarized(schema, parent)
                if read != f"p_{table}_{name}":
                    continue
                assert not above.nodes[read].parents and (parent, read) not in schema.crossings
                assert sum(read in above.nodes[n].parents for n in above.nodes) == 1
                gathering = [
                    n
                    for (t, n), edges in schema.crossings.items()
                    if t == table and any(e.parent == Foreign(key, read) for e in edges)
                ]
                assert gathering == [gathered]
                fresh += 1
                values = frames[table][name]
                if column.kind == "numeric" and values.nunique() > 20:
                    linked = frames[table][key].notna().to_numpy() & values.notna().to_numpy()
                    rows = frames[table][key][linked].astype(int).to_numpy()
                    agree.append(
                        abs(
                            np.corrcoef(
                                values[linked].rank().to_numpy(),
                                latents[parent][read][rows, 0],
                            )[0, 1]
                        )
                    )
    assert np.mean(covered) > 0.9 and fresh > 20 and len(agree) > 20
    assert np.nanmedian(agree) > 0.3


def test_schema_prior_knobs_switch_cross_table_structure_off():
    quiet = SchemaPrior(
        **SMALL,
        entities=None,
        gathers=GatherPrior(count=IntegersRange(0, 0)),
        self_reference=None,
        keys=KeyPrior(nullable_share=Range(0.0, 0.0), duplicate_share=Range(0.0, 0.0)),
        affinity=None,
        bursts=None,
        timed=TimedPrior(share=Range(0.0, 0.0), bridge_share=Range(0.0, 0.0)),
        readout=None,
        aggregates=None,
    )
    for seed in range(8):
        schema = quiet.realize(seed)
        assert not schema.crossings
        referenced = {fk.parent for fk in bound(schema)}
        assert all(set(scm.columns) - {*scm.fkeys, "time"} for scm in schema.tables.values())
        assert all(
            (scm.time_column is None) == (t in referenced) for t, scm in schema.tables.items()
        )
        links = [type(fk.link) for fk in schema.keys.values()]
        assert AffinityLink not in links and BurstLink not in links
        assert len({(fk.table, fk.parent) for fk in bound(schema)}) == len(bound(schema))
        assert all(fk.nullable == 0.0 for fk in bound(schema))
        assert all(fk.table != fk.parent for fk in bound(schema))
        frames = schema.sample(quiet.rows(schema, seed), seed=seed)
        lived = {(t, c) for (t, c), fk in schema.keys.items() if fk.ended is not None}
        assert all(
            frames[fk.table][fk.column].notna().all()
            for fk in bound(schema)
            if (fk.table, fk.column) not in lived
        )


def test_schema_prior_edge_cases():
    single = SchemaPrior(
        **SMALL,
        tables=TablesPrior(count=IntegersRange(1, 1)),
        self_reference=SelfReferencePrior(share=Range(1.0, 1.0)),
    )
    for seed in range(6):
        schema = single.realize(seed)
        assert len(schema.tables) == 1 and not bound(schema)
        assert schema.tables["t0"].time_column is not None
        schema.sample(single.rows(schema, seed), seed=seed)
    tiny = SchemaPrior(
        **SMALL,
        tables=TablesPrior(count=IntegersRange(2, 2)),
        self_reference=SelfReferencePrior(share=Range(1.0, 1.0)),
        gathers=GatherPrior(count=IntegersRange(3, 3)),
        timed=TimedPrior(share=Range(0.0, 0.0)),
        table_prior=TablePrior(dag=DagPrior(count=IntegersRange(1, 2))),
    )
    for seed in range(12):
        schema = tiny.realize(seed)
        assert not any(fk.table == fk.parent for fk in bound(schema))
        assert all(fk.ended == "ended" for fk in schema.keys.values())
        for (table, name), edges in schema.crossings.items():
            scm = schema.tables[table]
            for tail in (edge.parent for edge in edges):
                if isinstance(tail, Foreign) and schema.keys[table, tail.key].parent == table:
                    assert tail.node != name and not scm.nodes[tail.node].parents
        schema.sample(tiny.rows(schema, seed), seed=seed)
    with pytest.raises(ValueError, match="clusters"):
        SchemaPrior(sizes=SizePrior(entity=IntegersRange(5, 10), activity=IntegersRange(5, 10)))
    early = replace(CALENDARS[0], end=CALENDARS[0].end - pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="share their end"):
        SchemaPrior(
            table_prior=TablePrior(time=TimePrior(calendars=Choices((CALENDARS[0], early))))
        )


def test_binned_columns_feed_their_bins_back_to_the_children():
    seen = 0
    for seed in range(30):
        scm = TablePrior(categories=CategoryPrior(binned_share=Range(1.0, 1.0))).realize(seed)
        frame, latents = scm.sample_with_latents(600, seed=seed)
        for name, node in scm.nodes.items():
            if not name.startswith("f"):
                continue
            column, source = scm.columns[f"col{name[1:]}"], f"s{name[1:]}"
            assert node.parents == (source,) and column.node.parents == (source,)
            codes = column.codes(latents[f"col{name[1:]}"])
            levels = np.unique(latents[name], axis=0, return_inverse=True)[1].ravel()
            assert len({(a, b) for a, b in zip(codes, levels)}) == len(set(codes))
            moved = scm.nodes[source].parents[0]
            assert not any(moved in other.parents for n, other in scm.nodes.items() if n[0] in "nm")
            seen += 1
    assert seen > 40


def test_derived_columns_are_near_copies_and_ratios_of_other_columns():
    copies, same, ratios = [], 0, 0
    for seed in range(60):
        scm = TablePrior(derived=DerivedPrior(share=Range(0.3, 0.3))).realize(seed)
        frame = scm.sample(1000, seed=seed)
        for name, derived in scm.derived.items():
            numerator, denominator = (frame[c] for c in derived.inputs)
            assert _derived(derived.inputs[1]) and denominator.min() >= 0.5
            both = numerator.notna() & denominator.notna()
            assert frame[name].notna().eq(both).all()
            np.testing.assert_allclose(
                frame[name][both], (numerator / denominator)[both], atol=1e-6
            )
            ratios += 1
        for name, column in scm.columns.items():
            if _derived(name):
                source = column.node.parents[0]
                assert scm.columns[source].kind == "numeric"
                same += column.marginal == scm.columns[source].marginal
                copies.append(frame[name].corr(frame[source], method="spearman"))
    assert ratios > 30 and len(copies) > 60 and np.nanmedian(copies) > 0.95
    assert len(copies) / 5 < same < len(copies)
    off = TablePrior(derived=DerivedPrior(share=Range(0.0, 0.0)))
    assert not any(_derived(n) for s in range(20) for n in off.realize(s).table)
    with pytest.raises(ValueError, match="below 1"):
        TablePrior(derived=DerivedPrior(share=Range(0.5, 1.0)))


def test_simplex_columns_sum_to_one_and_feed_the_table():
    prior = TablePrior(simplex=SimplexPrior(share=1.0), missing=MissingPrior(share=Range(0.5, 0.5)))
    for seed in range(10):
        scm = prior.realize(seed)
        parts = [n for n in scm.columns if n.startswith("part")]
        assert 2 <= len(parts) <= 8 and scm.nodes["parts"].dim == len(parts)
        assert any("parts" in ancestors(scm, n) for n in scm.nodes if n[0] == "n")
        frame = scm.sample(300, seed=seed)
        values = frame[parts].to_numpy()
        assert (values >= 0).all() and np.allclose(values.sum(1), 1.0)
    assert not any("parts" in TablePrior(simplex=None).realize(s).nodes for s in range(5))
    database = SchemaPrior(**SMALL, table_prior=prior)
    schema = database.realize(0)
    frames = schema.sample(database.rows(schema, 0), seed=0)
    composed = [f.filter(regex=r"^part\d+$") for f in frames.values()]
    assert any(c.shape[1] for c in composed)
    assert all(np.allclose(c.sum(1), 1.0) for c in composed if c.shape[1])
    with pytest.raises(ValueError, match="share in"):
        TablePrior(simplex=SimplexPrior(share=1.5))
    with pytest.raises(ValueError, match="positive"):
        Dirichlet((1.0, 0.0))


def test_coded_and_count_columns_record_integers():
    coded = TablePrior(
        categories=CategoryPrior(binned_share=Range(1.0, 1.0), coded_share=Range(1.0, 1.0))
    )
    numbered = 0
    for seed in range(20):
        scm = coded.realize(seed)
        frame = scm.sample(400, seed=seed)
        for name, column in scm.columns.items():
            if getattr(column, "probabilities", None) is None:
                continue
            assert column.numbered and len(set(column.categories)) == len(column.categories)
            assert frame[name].dtype == float
            assert set(frame[name].dropna()) <= set(map(float, column.categories))
            numbered += 1
    assert numbered > 100
    plain = TablePrior(
        categories=CategoryPrior(binned_share=Range(1.0, 1.0), coded_share=Range(0.0, 0.0))
    )
    columns = [c for s in range(10) for c in plain.realize(s).columns.values()]
    assert not any(getattr(c, "numbered", False) for c in columns)
    counts = TablePrior(
        categories=CategoryPrior(binned_share=Range(0.0, 0.0)),
        groups=None,
        derived=DerivedPrior(share=Range(0.0, 0.0)),
        columns=ColumnPrior(marginals=Choices(COUNTS), heavy_share=Range(-1.0, 0.0)),
        simplex=None,
    )
    checked = 0
    for seed in range(10):
        numeric = counts.realize(seed).sample(300, seed=seed).select_dtypes("number")
        for name in numeric.columns.drop("id"):
            values = numeric[name].dropna()
            assert (values % 1 == 0).all(), (seed, name)
            checked += len(values)
    assert checked > 10_000


def test_irrelevant_columns_read_unread_roots_across_a_schema():
    correlations = []
    for seed in range(8):
        scm = TablePrior(columns=ColumnPrior(irrelevant_share=Range(1.0, 1.0))).realize(seed)
        observed = [n for n, c in scm.columns.items() if c.kind != "key" and n not in GROUPS]
        assert all(not scm.columns[n].node.parents for n in observed)
        assert not any(n in node.parents for node in scm.nodes.values() for n in observed)
        frame = scm.sample(800, seed=seed)[observed].apply(lambda s: s.astype("category").cat.codes)
        ranks = frame.rank().corr().to_numpy()
        correlations += list(np.abs(ranks[np.triu_indices(len(observed), 1)]))
    assert np.nanmean(correlations) < 0.05
    some = SchemaPrior(
        table_prior=TablePrior(columns=ColumnPrior(irrelevant_share=Range(0.5, 0.5)))
    )
    for seed in range(4):
        schema = some.realize(seed)
        assert any(
            not c.node.parents
            for t in schema.tables.values()
            for c in t.columns.values()
            if c.kind != "key"
        )
        schema.sample(some.rows(schema, seed), seed=seed)
    none = TablePrior(columns=ColumnPrior(irrelevant_share=Range(0.0, 0.0)))
    for seed in range(10):
        scm = none.realize(seed, time=True)
        assert all(
            c.node.parents for n, c in scm.columns.items() if c.kind != "key" and n != "time"
        )


def point_masses(scm):
    return {
        name: marginal.weights[0]
        for name, column in scm.columns.items()
        if isinstance(marginal := getattr(column, "marginal", None), Mixture)
        and marginal.components[0] == Normal(0.0, 0.0)
    }


def test_point_mass_columns_hold_their_drawn_share_at_zero():
    zeros, weights, without = [], [], 0
    prior = TablePrior(missing=None)
    for seed in range(60):
        scm = prior.realize(seed)
        spikes = point_masses(scm)
        without += not spikes
        if spikes:
            frame = scm.sample(2000, seed=seed)[list(spikes)]
            zeros += [float((frame[n] == 0).mean()) for n in spikes]
            weights += list(spikes.values())
    gaps = np.array(zeros) - np.array(weights)
    assert len(zeros) > 100 and without > 3
    assert 0.2 <= min(weights) and max(weights) <= 0.95
    assert abs(np.median(gaps)) < 0.01 and gaps.min() > -0.05
    off = TablePrior(columns=ColumnPrior(point_mass_share=Range(0.0, 0.0)))
    assert not any(point_masses(off.realize(seed)) for seed in range(30))


def heavy_marginals(scm):
    heavy = []
    for column in scm.columns.values():
        if column.kind != "numeric":
            continue
        marginal = column.marginal
        if isinstance(marginal, Mixture) and marginal.components[0] == Normal(0.0, 0.0):
            marginal = marginal.components[1]
        heavy.append(marginal in HEAVY)
    return heavy


def test_very_heavy_tails_are_an_event_of_some_tables():
    drawn = [heavy_marginals(TablePrior().realize(seed)) for seed in range(60)]
    assert 10 < sum(any(h) for h in drawn) < 45
    off = TablePrior(columns=ColumnPrior(heavy_share=Range(-1.0, 0.0)))
    assert not any(any(heavy_marginals(off.realize(seed))) for seed in range(30))
    every = TablePrior(
        columns=ColumnPrior(heavy_share=Range(1.0, 1.0)),
        categories=CategoryPrior(binned_share=Range(-1.0, -1.0)),
        groups=None,
        derived=DerivedPrior(share=Range(-1.0, -1.0)),
        simplex=None,
    )
    kurtosis = []
    for seed in range(5):
        scm = every.realize(seed)
        assert all(heavy_marginals(scm))
        frame = scm.sample(2000, seed=seed).select_dtypes("number").drop(columns="id")
        kurtosis += list(frame.kurt())
    assert np.mean(np.array(kurtosis) > 20) > 0.7


def test_sparse_tables_coarse_high_cardinality_and_rare_event_columns_appear():
    sparse, sparse_columns, coarse, wide, binary, rare = 0, 0, 0, 0, 0, 0
    tops, targets = [], []
    for seed in range(200):
        scm = TablePrior().realize(seed)
        sparse += any(observed(scm, column) <= 0.1 for column in scm.columns.values())
        rares = []
        for name, column in scm.columns.items():
            if column.kind == "key" or name == "time":
                continue
            coarse += isinstance(column.marginal, Grid)
            wide += column.categories is not None and len(column.categories) >= 200
            binary += column.categories is not None and len(column.categories) == 2
            shares = column.probabilities or (0.0,)
            if max(shares) >= 0.95 and len(shares) > 2:
                rares.append(name)
            sparse_columns += observed(scm, column) <= 0.1
        rare += len(rares)
        if rares:
            assert (scm.sample(100, seed=seed)[rares].nunique() > 1).all(), seed
            frame, latents = scm.sample_with_latents(2000, seed=seed)
            continuous = [
                n
                for n in rares
                if scm.columns[n].node.parents
                and all(
                    len(np.unique(latents[p], axis=0)) >= 500 for p in scm.columns[n].node.parents
                )
            ]
            tops += [frame[n].value_counts(normalize=True).max() for n in continuous]
            targets += [max(scm.columns[n].probabilities) for n in continuous]
    assert sparse >= 3 and sparse_columns >= 6 and coarse > 50 and wide > 15
    assert binary > 1000 and rare > 18
    assert abs(np.mean(tops) - np.mean(targets)) < 0.002
    scm, sparse_names = next(
        (scm, names)
        for scm in map(TablePrior().realize, range(200))
        if len(names := scarce(scm)) > 2
    )
    seen = scm.sample(2000, seed=0)[sparse_names].notna()
    assert seen.mean().max() <= 0.1 and (seen.eq(seen.iloc[:, 0], axis=0)).all().all()
    coarse_only = TablePrior(
        columns=ColumnPrior(marginals=Choices((Grid(3),)), heavy_share=Range(-1.0, 0.0)),
        categories=CategoryPrior(coded_share=Range(0, 0)),
        derived=DerivedPrior(share=Range(0, 0)),
    )
    frame = coarse_only.realize(0).sample(300, seed=0)
    numeric = frame.select_dtypes("number").drop(columns="id")
    assert (numeric.nunique() <= 3).all()
    for bad in ({"levels": 2.5}, {"levels": 1}, {"step": 0.0}):
        with pytest.raises(ValueError):
            Grid(**bad)


def test_grouped_tables_shift_and_scale_nodes_by_the_nested_groups_their_columns_record():
    grouped, nested, related, sloped = 0, 0, 0, 0
    for seed in range(80):
        scm = TablePrior().realize(seed, time=seed % 2 == 1)
        if "group" not in scm.columns:
            continue
        grouped += 1
        frame, latents = scm.sample_with_latents(800, seed=seed)
        products = [node.edges for n, node in scm.nodes.items() if n[0] == "w"]
        assert all(edges[0].parent != "g" for edges in products)
        gains = [gain for edges in products for gain in edges[1:]]
        related += any(
            edge.parent[0] in "nfw"
            for n, node in scm.nodes.items()
            if n[0] == "n" and node.op == "sum"
            for edge in node.edges
        )
        sloped += all(
            any(g.parent == "g" and g.probabilities == scm.columns[n].probabilities for g in gains)
            for n in GROUPS
            if n in scm.columns
        )
        codes = {n: scm.columns[n].codes(latents[n]) for n in GROUPS if n in scm.columns}
        effects = [
            edge
            for node in scm.nodes.values()
            for edge in node.edges
            if isinstance(edge, QuantileEdge) and edge.parent == "g"
        ]
        assert {e.probabilities for e in effects} == {scm.columns[n].probabilities for n in codes}
        for edge in effects:
            levels = bin_levels(
                latents["g"][:, 0], level_edges(latents["g"][:, 0], edge.probabilities)
            )
            assert any((levels == c).all() for c in codes.values())
        if "subgroup" in codes:
            nested += 1
            within = pd.crosstab(codes["subgroup"], codes["group"]).gt(0).sum(axis=1)
            assert (within == 1).all()
        assert frame["group"].nunique() > 1
    assert 5 < grouped < 40 and 0 < nested < grouped and sloped == related > grouped / 2
    unbinned = TablePrior(
        categories=CategoryPrior(binned_share=Range(-1.0, -1.0)), groups=GroupPrior(share=1.0)
    )
    assert all("group" in unbinned.realize(seed).columns for seed in range(5))
    ungrouped = TablePrior(groups=None)
    assert not any("group" in ungrouped.realize(seed).columns for seed in range(20))
    for share in (-0.1, 1.5):
        with pytest.raises(ValueError, match="share is a share"):
            TablePrior(groups=GroupPrior(share=share))
    with pytest.raises(ValueError, match="drift is a DriftPrior or None"):
        TablePrior(time=TimePrior(drift=0))
    with pytest.raises(ValueError, match="time is a TimePrior"):
        TablePrior(time=None)


def test_event_tables_drift_along_a_clock_of_their_rows():
    drifting = 0
    for seed in range(20):
        scm = TablePrior().realize(seed, time=True)
        frame, latents = scm.sample_with_latents(400, seed=seed)
        assert (np.diff(latents["clock"][:, 0]) > 0).all() and frame["time"].is_monotonic_increasing
        products = [name for name in scm.nodes if name[0] == "w"]
        drifting += bool(products)
        for name in products:
            edge, *gains = scm.nodes[name].local
            assert scm.nodes[name].op == "product" and {g.parent for g in gains} <= {"clock", "g"}
            scale = np.prod([gain.apply(latents[gain.parent]) for gain in gains], axis=0)
            assert np.allclose(latents[name], edge.apply(latents[edge.parent]) * scale)
            reader = name[1:].rsplit("_", 1)[0]
            assert ReadEdge(name, dim=edge.dim) in scm.nodes[reader].edges
    assert drifting >= 15
    static = TablePrior(time=TimePrior(drift=None))
    assert not any("clock" in static.realize(seed, time=True).nodes for seed in range(20))
    unseries = TablePrior(time=TimePrior(series=SeriesPrior(share=Range(0.0, 0.0))))
    assert all("clock" in unseries.realize(seed, time=True).nodes for seed in range(5))
    assert not any("clock" in TablePrior().realize(seed).nodes for seed in range(20))


def test_event_tables_are_seasonal_in_the_calendar_time_of_their_rows():
    links = []
    for seed in range(60):
        scm = TablePrior().realize(seed, time=True)
        readers = {
            name: edge
            for name, node in scm.nodes.items()
            for edge in node.edges
            if isinstance(edge, SeasonEdge)
        }
        assert readers and all(edge.parent == "time" for edge in readers.values())
        series = [
            f"n{n[1:]}"
            for n, node in scm.nodes.items()
            if n[0] == "r" and isinstance(node.noise, TimeSeries)
        ]
        assert set(series) <= set(readers)
        assert all(scm.nodes[n].standardize for n in series)
        alone = [n for n in readers if n not in series and len(scm.nodes[n].edges) == 1]
        assert not any(scm.nodes[n].standardize for n in alone)
        latents = scm.sample_with_latents(2000, seed=seed)[1]
        for n in series:
            assert np.allclose(
                latents[n].std(0), np.asarray(scm.nodes[n].gains) * scm.nodes[n].scale
            )
        name, edge = next(iter(readers.items()))
        phase = edge.season.values(latents["time"][:, 0])
        links.append(abs(np.corrcoef(phase, latents[name] @ np.asarray(edge.direction))[0, 1]))
    assert np.nanmedian(links) > 0.2
    for seed in range(4):
        for scm in SchemaPrior().realize(seed).tables.values():
            seasons = [
                e for node in scm.nodes.values() for e in node.edges if isinstance(e, SeasonEdge)
            ]
            timed = scm.time_column is not None
            calendar = timed and not scm.nodes["time"].edges and len(scm.nodes) > 1
            assert bool(seasons) == calendar
            assert all(e.parent == scm.time_column for e in seasons)
    static = TablePrior(time=TimePrior(seasons=None))
    for seed in range(20):
        for prior, time in ((static, True), (TablePrior(), False)):
            nodes = prior.realize(seed, time=time).nodes.values()
            assert not any(isinstance(e, SeasonEdge) for node in nodes for e in node.edges)


def test_noise_spreads_follow_a_parent_or_the_level_of_a_time_series():
    spread, numeric = 0, 0
    for seed in range(20):
        nodes = TablePrior().realize(seed).nodes
        for name, node in nodes.items():
            if name[0] == "n" and node.parents and not node.onehot:
                numeric += 1
                spread += node.spread is not None
                read = {e.parent for e in node.local}
                read |= {nodes[p].local[0].parent for p in read if p[0] == "w"}
                assert node.spread is None or node.spread.parent in read
    assert 0.5 < spread / numeric < 0.9
    rng = np.random.default_rng(0)
    prior = TablePrior().warp(rng)
    spreads = np.array([prior.series(prior.time.series, rng).spread for _ in range(300)])
    assert 0.5 < np.mean(spreads != 0.0) < 0.9 and np.mean(spreads < 0.0) < np.mean(spreads > 0.0)
    spreads = 0
    for seed in range(3):
        schema = SchemaPrior(**SMALL).realize(seed)
        spreads += sum(
            node.spread is not None
            for table in schema.tables.values()
            for node in table.nodes.values()
        )
        latents = schema.sample_with_latents(SchemaPrior(**SMALL).rows(schema, seed), seed=seed)[1]
        assert all(np.isfinite(v).all() for table in latents.values() for v in table.values())
    assert spreads


def test_event_tables_of_a_database_share_a_span_and_draw_their_own_volume():
    prior, seen = SchemaPrior(**SMALL), 0
    for seed in range(8):
        schema = prior.realize(seed)
        calendars = [
            scm.nodes["time"].noise
            for scm in schema.tables.values()
            if scm.time_column and not scm.nodes["time"].edges
        ]
        assert len({(c.start, c.end) for c in calendars}) == 1
        assert all(c.wander is not None and np.isfinite(c.growth) for c in calendars)
        for scm in schema.tables.values():
            seasons = [
                e.season for n in scm.nodes.values() for e in n.edges if isinstance(e, SeasonEdge)
            ]
            if scm.time_column and seasons:
                rate = scm.nodes["time"].noise.season
                assert rate.periods == seasons[0].periods and rate.peak <= 1.0 + 1e-9
                seen += 1
    assert seen


def test_schema_prior_links_rows_only_to_entities_alive_at_their_time():
    prior, checked = SchemaPrior(**SMALL), 0
    for seed in range(30):
        schema = prior.realize(seed)
        rows = prior.rows(schema, seed)
        run = Run(schema, dict(rows), int(generator(seed).integers(2**63))).propagate({})
        for (table, column), fk in schema.keys.items():
            if fk.created is None:
                continue
            checked += 1
            assert (fk.created, fk.ended, fk.returns) == ("created", "ended", "returns")
            assert schema.tables[fk.parent].time_column is None
            assert not set(LIFE) & set(schema.tables[fk.parent].columns)
            links = run.links[table, column]
            rows_, parents = np.flatnonzero(links >= 0), links[links >= 0]
            times = run.recorded[table][schema.tables[table].time_column][rows_]
            born, ended, chance = (run.latents[fk.parent][n][:, 0] for n in LIFE)
            draws = run.stream("returns", fk.parent, "returns").random((len(born), RETURN_SPANS))
            back = draws < chance[:, None]
            span = np.floor((times - ended[parents]) / (ended - born)[parents]).astype(int)
            after = span >= 0
            assert (times >= born[parents]).all()
            assert (span < RETURN_SPANS).all()
            assert back[parents[after], span[after]].all()
    assert checked >= 20
