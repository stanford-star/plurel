import numpy as np
import pytest

import plurel.links as links
from plurel.distributions import Pareto, Uniform
from plurel.links import (
    RETURN_SPANS,
    AffinityLink,
    BurstLink,
    Gate,
    HSBMLink,
    Link,
    NodeLink,
    RandomLink,
    TreeLink,
    clusters,
)

EXAMPLES = {
    "random": RandomLink(),
    "hsbm": HSBMLink((2, 3), (2, 2), popularity=Pareto(2.5), inactive=0.3),
    "tree": TreeLink(roots=0.2),
}


class Weights:
    def __init__(self, *values):
        self.values = values

    def sample(self, n, rng):
        return np.resize(np.asarray(self.values, dtype=float), n)


def test_every_link_meets_the_contract():
    for name, link in EXAMPLES.items():
        assert isinstance(link, Link)
        n_parent = 1000 if name == "tree" else 400
        parents = link.sample(1000, n_parent, np.random.default_rng(0))
        np.testing.assert_array_equal(
            parents, link.sample(1000, n_parent, np.random.default_rng(0))
        )
        assert parents.shape == (1000,) and parents.dtype == np.int64
        assert parents.min() >= -1 and parents.max() < n_parent
        empty = link.sample(0, 0, np.random.default_rng(0))
        assert empty.shape == (0,) and empty.dtype == np.int64


def test_hsbm_links_within_blocks_with_skewed_and_inactive_parents():
    rng = np.random.default_rng(0)
    link = HSBMLink((2,), (2,))
    parents = link.sample(4000, 400, rng)
    draws = np.random.default_rng(0)
    parent_labels = link.labels(400, (2,), draws)[:, 0]
    child_labels = link.labels(4000, (2,), draws)[:, 0]
    assert (parent_labels[parents] == child_labels).mean() > 0.95
    assert abs(np.corrcoef(child_labels, np.arange(4000))[0, 1]) < 0.1
    assert abs(np.corrcoef(parents, np.arange(4000))[0, 1]) < 0.1
    second = link.sample(4000, 400, np.random.default_rng(1))
    assert (parent_labels[second] == child_labels).mean() > 0.95
    skewed = HSBMLink(popularity=Pareto(1.5), inactive=0.5).sample(4000, 400, rng)
    degrees = np.bincount(skewed, minlength=400)
    assert (degrees == 0).sum() >= 200 and degrees.max() > 5 * degrees[degrees > 0].mean()
    excluded = HSBMLink(popularity=Weights(0.0, 1.0)).sample(2000, 10, rng)
    assert not (excluded % 2 == 0).any()


def test_cluster_shares_set_unequal_sizes():
    equal = [[0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 1], [1, 1]]
    np.testing.assert_array_equal(clusters(7, (2, 2)), equal)
    skewed = [[0, 0], [0, 1], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]]
    np.testing.assert_array_equal(clusters(7, (2, 2), shares=(1, 1, 1, 4)), skewed)
    link = HSBMLink((4,), (4,), between=Uniform(1e-6, 2e-6), cluster_weights=Pareto(1.0))
    parents = link.sample(4000, 400, np.random.default_rng(0))
    draws = np.random.default_rng(0)
    parent_labels = link.labels(400, (4,), draws)[:, 0]
    child_labels = link.labels(4000, (4,), draws)[:, 0]
    sizes = np.bincount(parent_labels, minlength=4)
    assert sizes.min() >= 1 and sizes.max() > 3 * sizes.min()
    assert (parent_labels[parents] == child_labels).mean() > 0.95


def test_tree_links_point_to_earlier_rows_or_nowhere():
    parents = TreeLink(roots=0.2).sample(1000, 1000, np.random.default_rng(0))
    assert parents[0] == -1 and abs((parents == -1).mean() - 0.2) < 0.05
    linked = np.flatnonzero(parents >= 0)
    assert (parents[linked] < linked).all()
    assert (TreeLink(roots=1.0).sample(20, 20, np.random.default_rng(0)) == -1).all()
    with pytest.raises(ValueError):
        TreeLink().sample(10, 20, np.random.default_rng(0))
    with pytest.raises(ValueError):
        TreeLink(roots=0.0)


def test_links_reject_unexpected_sizes_shares_and_parameters():
    rng = np.random.default_rng(0)
    for link in (RandomLink(), HSBMLink()):
        assert not link.sample(50, 1, rng).any()
        with pytest.raises(ValueError):
            link.sample(50, 0, rng)
        with pytest.raises(ValueError):
            link.sample(-1, 10, rng)
    for kwargs in (
        {"parent_clusters": ()},
        {"parent_clusters": (0,), "child_clusters": (1,)},
        {"parent_clusters": (2,), "child_clusters": (2, 2)},
        {"within": 0.0},
        {"inactive": 1.0},
    ):
        with pytest.raises(ValueError):
            HSBMLink(**kwargs)
    for shares in ((1, 1, 1), (1, 0, 1, 1), (1, np.nan, 1, 1)):
        with pytest.raises(ValueError):
            clusters(7, (2, 2), shares=shares)
    for link, n_child, n_parent in (
        (HSBMLink((4,), (4,)), 100, 3),
        (HSBMLink((2,), (2,), within=Uniform(-1.0, 1.0)), 100, 10),
        (HSBMLink((2,), (2,), between=Uniform(-1.0, 1.0)), 100, 10),
        (HSBMLink((1,), (4,)), 3, 100),
        (HSBMLink((2,), (2,), inactive=0.9), 100, 3),
        (HSBMLink(cluster_weights=Weights(np.nan)), 100, 10),
        (HSBMLink(popularity=Weights(np.inf)), 100, 10),
        (HSBMLink(popularity=Weights(0.0)), 100, 10),
        (HSBMLink(popularity=Weights(-1.0, 1.0)), 100, 10),
    ):
        with pytest.raises(ValueError):
            link.sample(n_child, n_parent, rng)


def test_cluster_bounds_always_cover_every_row():
    rng = np.random.default_rng(0)
    for _ in range(200):
        shares = rng.pareto(0.3, 16) + 1e-9
        labels = clusters(1000, (4, 4), shares)
        base = labels[:, 0] * 4 + labels[:, 1]
        assert (np.diff(base) >= 0).all() and np.bincount(base, minlength=16).min() >= 1


def test_hsbm_raises_when_exclusions_leave_no_linkable_parent():
    link = HSBMLink(popularity=Weights(1.0, 0.0), inactive=0.5)
    outcomes = set()
    for seed in range(10):
        try:
            parents = link.sample(100, 2, np.random.default_rng(seed))
        except ValueError:
            outcomes.add("raised")
        else:
            outcomes.add("linked")
            assert not parents.any()
    assert outcomes == {"raised", "linked"}


def test_hsbm_matches_the_closed_form_distribution():
    link = HSBMLink(
        (2, 3),
        (2, 2),
        within=Uniform(0.4, 0.9),
        between=Pareto(1.0, 0.01),
        popularity=Pareto(2.0),
    )
    n_child, n_parent = 30_000, 6
    parents = link.sample(n_child, n_parent, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    parent_labels = link.labels(n_parent, link.parent_clusters, rng)
    child_labels = link.labels(n_child, link.child_clusters, rng)
    levels = [
        np.log(link.block_affinity(p, c, rng))
        for p, c in zip(link.parent_clusters, link.child_clusters)
    ]
    log_p = link.log_weights(n_parent, rng)[:, None] + sum(
        level[parent_labels[:, i][:, None], child_labels[:, i][None, :]]
        for i, level in enumerate(levels)
    )
    expected = np.exp(log_p) / np.exp(log_p).sum(axis=0)
    base = child_labels[:, 0] * 2 + child_labels[:, 1]
    for block in np.unique(base):
        rows = np.flatnonzero(base == block)
        observed = np.bincount(parents[rows], minlength=n_parent) / len(rows)
        np.testing.assert_allclose(observed, expected[:, rows[0]], atol=0.02)


def test_links_hold_their_invariants_under_random_configurations():
    rng = np.random.default_rng(11)
    for _ in range(60):
        depth = int(rng.integers(1, 4))
        link = HSBMLink(
            tuple(int(c) for c in rng.integers(1, 4, depth)),
            tuple(int(c) for c in rng.integers(1, 4, depth)),
            within=float(rng.uniform(0.3, 1.0)),
            cluster_weights=Pareto(1.5) if rng.random() < 0.5 else None,
            popularity=Pareto(2.0) if rng.random() < 0.5 else None,
            inactive=float(rng.uniform(0.0, 0.6)),
        )
        n_parent = int(rng.integers(np.prod(link.parent_clusters), 200))
        n_child = 0 if rng.random() < 0.1 else int(rng.integers(np.prod(link.child_clusters), 500))
        seed = int(rng.integers(1 << 30))
        parents = link.sample(n_child, n_parent, np.random.default_rng(seed))
        assert parents.shape == (n_child,) and parents.dtype == np.int64
        np.testing.assert_array_equal(
            parents, link.sample(n_child, n_parent, np.random.default_rng(seed))
        )
        if n_child == 0:
            continue
        assert parents.min() >= 0 and parents.max() < n_parent
        draws = np.random.default_rng(seed)
        link.labels(n_parent, link.parent_clusters, draws)
        link.labels(n_child, link.child_clusters, draws)
        for p, c in zip(link.parent_clusters, link.child_clusters):
            link.block_affinity(p, c, draws)
        assert np.isfinite(link.log_weights(n_parent, draws)[parents]).all()


def test_affinities_can_vary_per_block_and_per_pair():
    rng = np.random.default_rng(0)
    fixed = HSBMLink().block_affinity(3, 3, rng)
    assert (np.diag(fixed) == 0.9).all() and (fixed[~np.eye(3, dtype=bool)] < 0.9).all()
    varied = HSBMLink(within=Uniform(0.2, 0.9), between=Pareto(1.0, 0.01)).block_affinity(3, 3, rng)
    diagonal = np.diag(varied)
    assert (0.2 <= diagonal).all() and (diagonal <= 0.9).all() and len(set(diagonal)) == 3
    off = varied[~np.eye(3, dtype=bool)]
    assert off.min() > 0 and off.max() > 10 * off.min()


def test_affinity_links_attach_children_to_compatible_parents(monkeypatch):
    rng = np.random.default_rng(0)
    child, parent = rng.normal(size=(3000, 3)), rng.normal(size=(300, 3))
    picks = AffinityLink("a", "b", strength=4.0).between(child, parent, rng)
    assert picks.dtype == np.int64 and picks.min() >= 0 and picks.max() < 300
    assert isinstance(AffinityLink("a", "b"), NodeLink)
    whole = AffinityLink("a", "b", 2.0).between(child, parent, np.random.default_rng(1))
    monkeypatch.setattr(links, "AFFINITY_CELLS", 7 * 300)
    chunked = AffinityLink("a", "b", 2.0).between(child, parent, np.random.default_rng(1))
    assert np.array_equal(whole, chunked)
    monkeypatch.setattr(links, "AFFINITY_CELLS", 1)
    assert np.array_equal(
        whole, AffinityLink("a", "b", 2.0).between(child, parent, np.random.default_rng(1))
    )
    alignment = np.einsum("ij,ij->i", child, parent[picks])
    blind = AffinityLink("a", "b", strength=0.0).between(child, parent, rng)
    assert alignment.mean() > 2.0 > 0.2 > abs(np.einsum("ij,ij->i", child, parent[blind]).mean())
    assert np.bincount(blind, minlength=300).std() < 5
    skewed = AffinityLink("a", "b", 1.0, popularity=Pareto(1.5), inactive=0.5)
    degrees = np.bincount(skewed.between(child, parent, rng), minlength=300)
    assert (degrees == 0).sum() >= 150 and degrees.max() > 5 * degrees[degrees > 0].mean()
    assert AffinityLink("a", "b").between(child[:0], parent, rng).shape == (0,)
    assert AffinityLink("a", "b").between(child[:0], parent[:0], rng).shape == (0,)
    for bad in ({"strength": -1.0}, {"strength": np.inf}, {"inactive": 1.0}):
        with pytest.raises(ValueError):
            AffinityLink("a", "b", **bad)
    with pytest.raises(ValueError, match="equally wide"):
        AffinityLink("a", "b").between(child, parent[:, :2], rng)
    with pytest.raises(ValueError, match="no parent rows"):
        AffinityLink("a", "b").between(child, parent[:0], rng)


def test_burst_links_time_each_parents_rows_in_bursts_and_spans():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0.0, 1e6, 20000))[:, None]
    rates = rng.normal(size=(400, 1))

    def variation(picks):
        gaps = np.concatenate([np.diff(times[picks == p, 0]) for p in range(400)])
        return gaps.std() / gaps.mean()

    plain = BurstLink("t", "r", strength=0.0, excitation=0.0)
    picks = plain.between(times, rates, np.random.default_rng(1))
    assert isinstance(plain, NodeLink) and picks.dtype == np.int64
    assert picks.min() >= 0 and picks.max() < 400 and 0.9 < variation(picks) < 1.1
    bursty = BurstLink("t", "r", strength=0.0, excitation=0.8, memory=3.0)
    assert variation(bursty.between(times, rates, np.random.default_rng(1))) > 2.0
    once = bursty.between(times, rates, np.random.default_rng(2))
    np.testing.assert_array_equal(once, bursty.between(times, rates, np.random.default_rng(2)))
    shuffled = rng.permutation(len(times))
    np.testing.assert_array_equal(
        bursty.between(times[shuffled], rates, np.random.default_rng(2)), once[shuffled]
    )
    rated = BurstLink("t", "r", strength=1.5, excitation=0.0).between(times, rates, rng)
    assert np.corrcoef(np.log1p(np.bincount(rated, minlength=400)), rates[:, 0])[0, 1] > 0.8
    churning = BurstLink("t", "r", 0.0, 0.0, on_share=0.4, switching=0.1, periods=20)
    period = np.minimum(times[:, 0] / times[-1, 0] * 20, 19).astype(int)
    seen = np.zeros((400, 20), dtype=bool)
    seen[churning.between(times, rates, rng), period] = True
    assert 0.3 < seen.mean() < 0.5 and (seen[:, 1:] == seen[:, :-1]).mean() > 0.85
    skewed = BurstLink("t", "r", 0.0, 0.5, popularity=Pareto(1.5), inactive=0.5)
    assert (np.bincount(skewed.between(times, rates, rng), minlength=400) == 0).sum() >= 200
    assert BurstLink("t", "r").between(times[:0], rates, rng).shape == (0,)
    tied = BurstLink("t", "r").between(np.zeros((50, 1)), rates, rng)
    assert tied.shape == (50,) and tied.max() < 400
    for bad in (
        {"strength": -1.0},
        {"excitation": 1.0},
        {"memory": 0.0},
        {"on_share": 0.0},
        {"switching": 1.5},
        {"periods": 0},
        {"periods": 2.5},
        {"inactive": 1.0},
    ):
        with pytest.raises(ValueError):
            BurstLink("t", "r", **bad)
    with pytest.raises(ValueError, match="one time"):
        BurstLink("t", "r").between(np.zeros((5, 2)), rates, rng)
    with pytest.raises(ValueError, match="no parent rows"):
        BurstLink("t", "r").between(times, rates[:0], rng)
    never = BurstLink("t", "r", on_share=0.01, switching=0.01, periods=4)
    with pytest.raises(ValueError, match="no parent with weight"):
        never.between(times, rates[:2], np.random.default_rng(0))


def test_every_link_points_each_row_only_at_parents_created_by_its_time():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0.0, 1e6, 3000))
    created = np.r_[0.0, rng.uniform(0.0, 1e6, 399)]
    gate = Gate.created(times, created)
    nodes = rng.normal(size=(3000, 2)), rng.normal(size=(400, 2))
    drawn = {
        "random": RandomLink().sample(3000, 400, rng, gate),
        "hsbm": HSBMLink((2, 3), (2, 2), popularity=Pareto(2.5)).sample(3000, 400, rng, gate),
        "affinity": AffinityLink("c", "p", 2.0).between(*nodes, rng, gate),
        "burst": BurstLink("t", "r", 0.5, 0.8, 3.0).between(
            times[:, None], nodes[1][:, :1], rng, gate
        ),
    }
    for name, picks in drawn.items():
        assert (times >= created[picks]).all(), name
        assert len(np.unique(picks)) > 200, name
        assert np.corrcoef(times, created[picks])[0, 1] > 0.3, name
    with pytest.raises(ValueError, match="before any parent"):
        Gate.created(times, created + times[0] + 1.0)
    with pytest.raises(ValueError, match="every row's time"):
        Gate.created(np.r_[np.nan, times], created)
    with pytest.raises(ValueError, match="no creation gate"):
        TreeLink().sample(400, 400, rng, Gate.every(400, 400))


def test_a_lived_gate_picks_what_a_scan_of_every_parent_picks(monkeypatch):
    rng = np.random.default_rng(3)
    created = np.r_[-1e6, rng.uniform(-5e5, 1e6, 299)]
    ended = created + rng.lognormal(np.log(5e3), 1.0, 300)
    life, k = ended - created, rng.integers(0, 40, 300)
    edges = np.r_[created, ended, ended + k * life, ended + RETURN_SPANS * life][::3]
    times = np.r_[rng.uniform(0.0, 1e6, 1600), edges, edges[:100]]
    gate = Gate.created(times, created, ended, rng.random((300, RETURN_SPANS)) < 0.002)
    rows = rng.permutation(len(times))[:1500]
    draws = rng.random(1500)
    every = np.arange(300)[None, :]
    for weights in (rng.pareto(1.5, 300), rng.random((1500, 300))):
        held = weights[..., gate.born] * gate.admits(rows[:, None], every)
        drawn = (np.cumsum(held, 1) <= (draws * held.sum(1))[:, None]).sum(1)
        scanned = np.where(held.sum(1) > 0, gate.born[np.minimum(drawn, 299)], -1)
        for cells in (2**22, 300, 1):
            monkeypatch.setattr(links, "AFFINITY_CELLS", cells)
            assert np.array_equal(gate.pick(weights, draws, rows), scanned), cells
            for part, ranks, whole in gate.windows(rows):
                assert len(part) == 1 or len(part) * len(ranks) <= cells, cells
                assert gate.admits(rows[part][:, None], ranks[whole][None, :]).all()
    assert (scanned < 0).any() and (scanned >= 0).mean() > 0.5
    assert any(whole.any() for _, _, whole in gate.windows(rows))
    with pytest.raises(ValueError, match="finite"):
        gate.pick(np.r_[np.nan, np.ones(299)], draws, rows)


def test_every_link_points_after_a_parents_end_only_in_spans_it_is_back():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0.0, 1e6, 3000))
    created = np.r_[-1e6, rng.uniform(-5e5, 1e6, 399)]
    ended = created + rng.lognormal(np.log(1e5), 1.0, 400)
    back = rng.random((400, RETURN_SPANS)) < 0.1
    gate = Gate.created(times, created, ended, back)
    nodes = rng.normal(size=(3000, 2)), rng.normal(size=(400, 2))
    drawn = {
        "random": RandomLink().sample(3000, 400, rng, gate),
        "hsbm": HSBMLink((2, 3), (2, 2), popularity=Pareto(2.5)).sample(3000, 400, rng, gate),
        "affinity": AffinityLink("c", "p", 2.0).between(*nodes, rng, gate),
        "burst": BurstLink("t", "r", 0.5, 0.8, 30.0).between(
            times[:, None], nodes[1][:, :1], rng, gate
        ),
    }
    for name, picks in drawn.items():
        life = ended[picks] - created[picks]
        span = np.floor((times - ended[picks]) / life).astype(int)
        after = span >= 0
        assert (times >= created[picks]).all(), name
        assert back[picks[after], np.minimum(span[after], RETURN_SPANS - 1)].all(), name
        assert (span < RETURN_SPANS).all() and 0.0 < after.mean() < 0.5, name
    with pytest.raises(ValueError, match="finite time after its creation"):
        Gate.created(times, created, created, back)
    with pytest.raises(ValueError, match="one row of returns"):
        Gate.created(times, created, ended, back[:5])
    early = Gate.created(times, created + 1.5e6, ended + 1.5e6, back)
    late = {
        "random": RandomLink().sample(3000, 400, rng, early),
        "hsbm": HSBMLink((2, 3), (2, 2)).sample(3000, 400, rng, early),
        "affinity": AffinityLink("c", "p", 2.0).between(*nodes, rng, early),
        "burst": BurstLink("t", "r", 0.5, 0.8, 30.0).between(
            times[:, None], nodes[1][:, :1], rng, early
        ),
    }
    for name, picks in late.items():
        assert (picks[times < 5e5] < 0).all() and (picks >= 0).any(), name
