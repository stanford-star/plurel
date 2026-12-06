from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from plurel.distributions import Distribution, Uniform

AFFINITY_CELLS = 2**22
RETURN_SPANS = 1024


@runtime_checkable
class Link(Protocol):
    def sample(
        self, n_child: int, n_parent: int, rng: np.random.Generator, gate: "Gate | None" = None
    ) -> np.ndarray: ...


@runtime_checkable
class NodeLink(Protocol):
    """A link that picks each child row's parent from the values of node `child` of the child
    table and node `parent` of the parent table."""

    @property
    def child(self) -> str: ...

    @property
    def parent(self) -> str: ...

    def between(
        self,
        child: np.ndarray,
        parent: np.ndarray,
        rng: np.random.Generator,
        gate: "Gate | None" = None,
    ) -> np.ndarray: ...


def _check_sizes(n_child: int, n_parent: int) -> None:
    if n_child < 0 or n_parent < 0:
        raise ValueError("table sizes must be non-negative")
    if n_child and not n_parent:
        raise ValueError("no parent rows to link to")


def _check_counts(counts: tuple[int, ...]) -> None:
    if not counts or min(counts) < 1:
        raise ValueError("at least one cluster per level")


@dataclass(frozen=True)
class Gate:
    """Per child row, how many parents of the creation order `born` are open to it. With `ended`,
    each parent's end of activity in creation order, a parent is closed to a row at or after its
    end unless `back` holds for the span of its own lifetime, counted from its end, that the
    row's time falls in, and a row that no parent with weight is open to points at none; `times`
    are the rows' times and `life` the parents' lifetimes."""

    born: np.ndarray
    open: np.ndarray
    times: np.ndarray | None = None
    ended: np.ndarray | None = None
    life: np.ndarray | None = None
    back: np.ndarray | None = None

    @classmethod
    def every(cls, n_child: int, n_parent: int) -> "Gate":
        """Every parent open to every row."""
        return cls(np.arange(n_parent), np.full(n_child, n_parent))

    @classmethod
    def created(
        cls,
        times: np.ndarray,
        created: np.ndarray,
        ended: np.ndarray | None = None,
        back: np.ndarray | None = None,
    ) -> "Gate":
        """Each row open to the parents created at or before its time and, with `ended` and
        `back`, one row of return spans per parent, not ended by then or back in that span."""
        if np.isnan(times).any() or np.isnan(created).any():
            raise ValueError("a creation gate needs every row's time and every parent's creation")
        born = np.argsort(created, kind="stable")
        open = np.searchsorted(created[born], times, side="right")
        if ended is None:
            if len(times) and open.min() == 0:
                raise ValueError("a row comes before any parent it may point at is created")
            return cls(born, open)
        finite = np.isfinite(ended).all() and (ended > created).all()
        if back is None or back.shape[0] != len(created) or not finite:
            raise ValueError(
                "every parent ends at a finite time after its creation, with one row of returns"
            )
        life = (ended - created)[born]
        return cls(born, open, times, ended[born], life, back[born])

    def admits(self, rows: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        """Whether each parent, by its place in creation order, is open to the row beside it,
        the two broadcast together."""
        created = ranks < self.open[rows]
        if self.ended is None:
            return created
        span = np.floor((self.times[rows] - self.ended[ranks]) / self.life[ranks])
        spans = self.back.shape[1]
        back = (span < spans) & self.back[ranks, np.clip(span, 0, spans - 1).astype(np.int64)]
        return created & ((span < 0) | back)

    def opens(self, rows: np.ndarray, parents: np.ndarray) -> np.ndarray:
        """Whether each parent row, none for -1, is open to the child row beside it."""
        ranks = np.empty(len(self.born), dtype=np.int64)
        ranks[self.born] = np.arange(len(self.born))
        return (parents >= 0) & self.admits(rows, ranks[parents])

    def pick(self, weights: np.ndarray, draws: np.ndarray, rows: slice | np.ndarray) -> np.ndarray:
        """The parents of `rows`, drawn by `weights`, one vector or one per row, among the open."""
        if not np.isfinite(weights).all():
            raise ValueError("weights must be finite")
        if self.ended is not None:
            rows = np.arange(len(self.open))[rows]
            out = np.empty(len(rows), dtype=np.int64)
            for part, ranks, whole in self.windows(rows):
                if not len(ranks):
                    out[part] = -1
                    continue
                parents = self.born[ranks]
                held = weights[parents] if weights.ndim == 1 else weights[np.ix_(part, parents)]
                admitted = np.ones((len(part), len(ranks)), dtype=bool)
                some = ~whole
                admitted[:, some] = self.admits(rows[part][:, None], ranks[some][None, :])
                cdf = np.cumsum(held * admitted, axis=-1)
                drawn = _drawn(cdf, draws[part])
                out[part] = np.where(drawn < 0, -1, parents[np.maximum(drawn, 0)])
            return out
        cdf = np.cumsum(weights[..., self.born], axis=-1)
        last = self.open[rows] - 1
        if cdf.ndim == 1:
            total = cdf[last]
        else:
            total = np.take_along_axis(cdf, last[:, None], 1)[:, 0]
        if not (total > 0).all():
            raise ValueError("a row has no parent with weight created by its time")
        target = draws * total
        if cdf.ndim == 1:
            return self.born[np.searchsorted(cdf, target, side="right")]
        return self.born[(cdf <= target[:, None]).sum(1)]

    def windows(self, rows: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Runs of `rows`, as positions in `rows`, in time order, each with the creation ranks,
        ascending, of every parent open to some row of it and whether it is open to all of them,
        a run's rows times its spans held to `AFFINITY_CELLS` but for single rows."""
        order = np.argsort(self.times[rows], kind="stable")
        times = self.times[rows][order]
        starts, stops, ranks, hairs = self.spans
        reaches = np.searchsorted(starts, times, side="right")
        active, added, begin = np.empty(0, dtype=np.int64), 0, 0
        while begin < len(order):
            active = active[stops[active] > times[begin]]
            base = len(active) - added
            size = bisect_right(
                range(1, len(order) - begin + 1),
                AFFINITY_CELLS,
                key=lambda k: k * (base + max(added, reaches[begin + k - 1])),
            )
            end = begin + max(1, size)
            reach = max(added, reaches[end - 1])
            active = np.r_[active, np.arange(added, reach)]
            active, added = active[stops[active] > times[begin]], reach
            inside = starts[active] + 2.0 * hairs[active] <= times[begin]
            inside &= stops[active] - 2.0 * hairs[active] > times[end - 1]
            sort = np.argsort(ranks[active], kind="stable")
            held, inside = ranks[active][sort], inside[sort]
            first = np.flatnonzero(np.diff(held, prepend=-1))
            whole = np.logical_or.reduceat(inside, first) if len(first) else inside
            yield order[begin:end], held[first], whole
            begin = end

    @cached_property
    def spans(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Each parent's runs of open time up to the last row's time, its life and the return
        spans it is back in after it, widened by a hair and sorted by start: starts, stops,
        creation ranks and hairs."""
        n, spans = self.back.shape
        last = self.times.max(initial=-np.inf)
        reach = np.clip(np.floor((last - self.ended) / self.life) + 1, 0, spans)
        held = np.zeros((n, spans + 3), dtype=bool)
        held[:, 1] = True
        held[:, 2:-1] = self.back & (np.arange(spans) < reach[:, None])
        edges = np.diff(held.view(np.int8), axis=1)
        parent, first = np.nonzero(edges == 1)
        close = np.nonzero(edges == -1)[1] - 1
        life, ended = self.life[parent], self.ended[parent]
        starts = np.where(first == 0, ended - life, ended + (first - 1) * life)
        stops = ended + close * life
        hair = 1e-6 * life + 1e-12 * np.abs(stops)
        order = np.argsort(starts - hair, kind="stable")
        return (starts - hair)[order], (stops + hair)[order], parent[order], hair[order]


def _drawn(cdf: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Per row of a cumulative `cdf`, the position its uniform draw falls in; -1 for a row of
    no weight."""
    total = cdf[:, -1]
    return np.where(total > 0, (cdf <= (draws * total)[:, None]).sum(1), -1)


def log_popularity(
    popularity: Distribution | None, inactive: float, n_parent: int, rng: np.random.Generator
) -> np.ndarray:
    """Each parent's log weight: its drawn popularity, and -inf for a drawn `inactive` share."""
    log_weight = np.zeros(n_parent)
    if popularity is not None:
        weight = popularity.sample(n_parent, rng)
        if not (np.isfinite(weight).all() and weight.min() >= 0 and weight.max() > 0):
            raise ValueError("popularity must draw finite non-negative weights, some positive")
        with np.errstate(divide="ignore"):
            log_weight += np.log(weight)
    n_inactive = round(n_parent * inactive)
    if n_inactive >= n_parent:
        raise ValueError("inactive share leaves no active parent")
    log_weight[rng.permutation(n_parent)[:n_inactive]] = -np.inf
    if not np.isfinite(log_weight).any():
        raise ValueError("no active parent with positive weight")
    return log_weight


def clusters(n: int, counts: tuple[int, ...], shares: np.ndarray | None = None) -> np.ndarray:
    _check_counts(counts)
    shares = np.ones(int(np.prod(counts))) if shares is None else np.asarray(shares, dtype=float)
    if len(shares) != np.prod(counts) or not (np.isfinite(shares) & (shares > 0)).all():
        raise ValueError("one positive finite share per base cluster")
    k = len(shares)
    if n < k:
        raise ValueError("fewer rows than base clusters")
    cumulative = np.cumsum(shares)
    bounds = np.round(cumulative / cumulative[-1] * (n - k)) + np.arange(1, k + 1)
    base = np.searchsorted(bounds, np.arange(n), side="right")
    strides = np.cumprod((1, *counts[:0:-1]))[::-1]
    return (base[:, None] // strides[None, :]) % np.asarray(counts)[None, :]


@dataclass(frozen=True)
class RandomLink:
    def sample(
        self, n_child: int, n_parent: int, rng: np.random.Generator, gate: Gate | None = None
    ) -> np.ndarray:
        _check_sizes(n_child, n_parent)
        if n_child == 0:
            return np.empty(0, dtype=np.int64)
        if gate is not None:
            return gate.pick(np.ones(n_parent), rng.random(n_child), slice(None))
        return rng.integers(0, n_parent, n_child)


@dataclass(frozen=True)
class HSBMLink:
    parent_clusters: tuple[int, ...] = (1,)
    child_clusters: tuple[int, ...] = (1,)
    within: float | Distribution = 0.9
    between: Distribution = Uniform(0.001, 0.002)
    cluster_weights: Distribution | None = None
    popularity: Distribution | None = None
    inactive: float = 0.0

    def __post_init__(self) -> None:
        _check_counts(self.parent_clusters)
        _check_counts(self.child_clusters)
        if len(self.parent_clusters) != len(self.child_clusters):
            raise ValueError("one cluster count per level on both sides")
        if not isinstance(self.within, Distribution) and self.within <= 0:
            raise ValueError("within affinity must be positive")
        if not 0.0 <= self.inactive < 1.0:
            raise ValueError("inactive must be in [0, 1)")

    def labels(self, n: int, counts: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
        shares = None
        if self.cluster_weights is not None:
            shares = self.cluster_weights.sample(int(np.prod(counts)), rng)
        # rows follow time, and labels must not; the same order for a table's every key keeps
        # its blocks shared across them
        return clusters(n, counts, shares)[np.random.default_rng(n).permutation(n)]

    def block_affinity(self, parent: int, child: int, rng: np.random.Generator) -> np.ndarray:
        block_affinity = self.between.sample(parent * child, rng).reshape(parent, child)
        index = np.arange(max(parent, child))
        within = self.within
        if isinstance(within, Distribution):
            within = within.sample(len(index), rng)
        block_affinity[index % parent, index % child] = within
        if not (np.isfinite(block_affinity).all() and block_affinity.min() > 0):
            raise ValueError("affinities must draw finite positive values")
        return block_affinity

    def log_weights(self, n_parent: int, rng: np.random.Generator) -> np.ndarray:
        return log_popularity(self.popularity, self.inactive, n_parent, rng)

    def sample(
        self, n_child: int, n_parent: int, rng: np.random.Generator, gate: Gate | None = None
    ) -> np.ndarray:
        _check_sizes(n_child, n_parent)
        if n_child == 0:
            return np.empty(0, dtype=np.int64)
        gate = Gate.every(n_child, n_parent) if gate is None else gate
        parent_labels = self.labels(n_parent, self.parent_clusters, rng)
        child_labels = self.labels(n_child, self.child_clusters, rng)
        levels = [
            np.log(self.block_affinity(parent, child, rng))
            for parent, child in zip(self.parent_clusters, self.child_clusters)
        ]
        log_weight = self.log_weights(n_parent, rng)
        codes, membership = np.unique(
            np.ravel_multi_index(child_labels.T, self.child_clusters), return_inverse=True
        )
        groups = np.stack(np.unravel_index(codes, self.child_clusters), axis=1)
        order = np.argsort(membership, kind="stable")
        bounds = np.searchsorted(membership[order], np.arange(len(groups) + 1))
        draws = rng.uniform(0.0, 1.0, n_child)
        parents = np.empty(n_child, dtype=np.int64)
        for group, label in enumerate(groups):
            log_p = log_weight + sum(
                level[parent_labels[:, index], label[index]] for index, level in enumerate(levels)
            )
            members = order[bounds[group] : bounds[group + 1]]
            parents[members] = gate.pick(np.exp(log_p - log_p.max()), draws[members], members)
        return parents


@dataclass(frozen=True)
class AffinityLink:
    """Each child row picks a parent with log-odds `strength` times the dot product of the two nodes
    over the root of their width, plus the parent's log popularity; an `inactive` share of the
    parents get no children."""

    child: str
    parent: str
    strength: float = 1.0
    popularity: Distribution | None = None
    inactive: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength < np.inf:
            raise ValueError("strength must be non-negative and finite")
        if not 0.0 <= self.inactive < 1.0:
            raise ValueError("inactive must be in [0, 1)")

    def between(
        self,
        child: np.ndarray,
        parent: np.ndarray,
        rng: np.random.Generator,
        gate: Gate | None = None,
    ) -> np.ndarray:
        """The parent row of each child row, from the child's and the parents' node values."""
        _check_sizes(len(child), len(parent))
        if child.shape[1] != parent.shape[1]:
            raise ValueError("affinity nodes of child and parent must be equally wide")
        if not len(child):
            return np.empty(0, dtype=np.int64)
        gate = Gate.every(len(child), len(parent)) if gate is None else gate
        log_weight = log_popularity(self.popularity, self.inactive, len(parent), rng)
        draws = rng.uniform(0.0, 1.0, len(child))
        scaled = parent.T * (self.strength / np.sqrt(parent.shape[1]))
        out = np.empty(len(child), dtype=np.int64)
        chunk = max(1, AFFINITY_CELLS // len(parent))
        for start in range(0, len(child), chunk):
            rows = slice(start, start + chunk)
            logits = child[rows] @ scaled + log_weight
            out[rows] = gate.pick(np.exp(logits - logits.max(1, keepdims=True)), draws[rows], rows)
        return out


@dataclass(frozen=True)
class BurstLink:
    """Child rows, in the order of their times, node `child`, are the events of one self-exciting
    process per parent, timed in rows. A row repeats the parent of an earlier row with the share
    of the Hawkes intensity the earlier rows excite: `excitation` offspring per row, each `k` rows
    later with weight decaying as exp(-k / `memory`). Otherwise it picks a parent that is on, with
    log-odds `strength` times node `parent` plus the parent's log popularity. Each parent is on or
    off over `periods` equal spans of rows, a Markov chain on an `on_share` of them that switches
    at `switching` speed, 1 for fresh draws each span; an `inactive` share of the parents gets no
    rows."""

    child: str
    parent: str
    strength: float = 1.0
    excitation: float = 0.5
    memory: float = 10.0
    on_share: float = 1.0
    switching: float = 1.0
    periods: int = 32
    popularity: Distribution | None = None
    inactive: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength < np.inf:
            raise ValueError("strength must be non-negative and finite")
        if not 0.0 <= self.excitation < 1.0:
            raise ValueError("excitation must be in [0, 1)")
        if not 0.0 < self.memory < np.inf:
            raise ValueError("memory must be positive and finite")
        if not (0.0 < self.on_share <= 1.0 and 0.0 < self.switching <= 1.0):
            raise ValueError("on_share and switching must be in (0, 1]")
        if not isinstance(self.periods, int) or self.periods < 1:
            raise ValueError("periods is a whole number, at least one")
        if not 0.0 <= self.inactive < 1.0:
            raise ValueError("inactive must be in [0, 1)")

    def between(
        self,
        child: np.ndarray,
        parent: np.ndarray,
        rng: np.random.Generator,
        gate: Gate | None = None,
    ) -> np.ndarray:
        """The parent row of each child row, from the child rows' times and the parents' rates."""
        _check_sizes(len(child), len(parent))
        if child.shape[1] != 1 or parent.shape[1] != 1:
            raise ValueError("a burst link reads one time per child row and one rate per parent")
        n = len(child)
        gate = Gate.every(n, len(parent)) if gate is None else gate
        order = np.argsort(child[:, 0], kind="stable")
        log_rate = log_popularity(self.popularity, self.inactive, len(parent), rng)
        log_rate = log_rate + self.strength * parent[:, 0]
        rate = np.exp(log_rate - log_rate.max())
        on = self.activity(len(parent), rng)
        bounds = np.searchsorted(np.arange(n) * self.periods // max(n, 1), range(self.periods + 1))
        draws = rng.random(n)
        picks = np.empty(n, dtype=np.int64)
        for k in np.flatnonzero(np.diff(bounds)):
            rows = slice(bounds[k], bounds[k + 1])
            picks[rows] = gate.pick(rate * on[:, k], draws[rows], order[rows])
        root = self.sources(n, rng)
        while not np.array_equal(deeper := root[root], root):
            root = deeper
        repeated = picks[root]
        lapsed = ~gate.opens(order, repeated)
        repeated[lapsed] = picks[lapsed]
        out = np.empty(n, dtype=np.int64)
        out[order] = repeated
        return out

    def activity(self, n_parent: int, rng: np.random.Generator) -> np.ndarray:
        """Whether each parent is on in each period: its stationary share at first, then each
        period flipping on to off at `switching` times the off share and back at it times the on
        share."""
        on = np.empty((n_parent, self.periods), dtype=bool)
        on[:, 0] = rng.random(n_parent) < self.on_share
        for k in range(1, self.periods):
            flip = np.where(on[:, k - 1], 1.0 - self.on_share, self.on_share) * self.switching
            on[:, k] = on[:, k - 1] ^ (rng.random(n_parent) < flip)
        return on

    def sources(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Each row's own position in time order, or that of the earlier row it repeats: excited
        by the kernel's mass over the rows before it against a base of one minus `excitation`,
        and that row drawn by its kernel weight."""
        own = np.arange(n)
        decay = -1.0 / self.memory
        reach = -np.expm1(own * decay)
        excited = rng.random(n) * (1.0 - self.excitation * (1.0 - reach)) < self.excitation * reach
        lag = 1 + np.floor(np.log1p(-rng.random(n) * reach) / decay).astype(np.int64)
        return np.where(excited, own - np.minimum(lag, own), own)


@dataclass(frozen=True)
class TreeLink:
    roots: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 < self.roots <= 1.0:
            raise ValueError("roots must be in (0, 1]")

    def sample(
        self, n_child: int, n_parent: int, rng: np.random.Generator, gate: Gate | None = None
    ) -> np.ndarray:
        _check_sizes(n_child, n_parent)
        if n_child != n_parent:
            raise ValueError("a tree links a table to itself")
        if gate is not None:
            raise ValueError("a tree links each row to an earlier row: no creation gate")
        parents = np.floor(rng.uniform(0.0, 1.0, n_child) * np.arange(n_child)).astype(np.int64)
        roots = rng.random(n_child) < self.roots
        roots[:1] = True
        return np.where(roots, -1, parents)


def matched(
    child: np.ndarray, parent: np.ndarray, log_weights: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """For each child row, a parent row of the same group drawn by weight, each group's weights
    taken relative to its heaviest so none vanishes: a group is an integer, -1 for none, and -1 is
    returned where no parent of its group has weight."""
    eligible = np.flatnonzero((parent >= 0) & np.isfinite(log_weights))
    order = eligible[np.argsort(parent[eligible], kind="stable")]
    groups = parent[order]
    draws = rng.random(len(child))
    out = np.full(len(child), -1, dtype=np.int64)
    if not len(order):
        return out
    heads = np.flatnonzero(np.diff(groups, prepend=-2))
    heaviest = np.maximum.reduceat(log_weights[order], heads)
    segment = np.repeat(np.arange(len(heads)), np.diff(np.append(heads, len(order))))
    cumulative = np.cumsum(np.exp(log_weights[order] - heaviest[segment]))
    start = np.searchsorted(groups, child, side="left")
    end = np.searchsorted(groups, child, side="right")
    found = (child >= 0) & (end > start)
    start, end = start[found], end[found]
    before = np.where(start > 0, cumulative[np.maximum(start - 1, 0)], 0.0)
    target = before + draws[found] * (cumulative[end - 1] - before)
    pick = np.clip(np.searchsorted(cumulative, target, side="right"), start, end - 1)
    out[found] = order[pick]
    return out


def counted(
    weights: np.ndarray,
    mean: float,
    total: int | None,
    rng: np.random.Generator,
    most: int | None = None,
    least: int = 0,
) -> np.ndarray:
    """The parent row of each child row, the rows in random order: a given `total` split among the
    parents in proportion to their weights, or else each parent's Poisson count around `mean`
    times its weight over the average weight. Every parent takes from `least` to `most`: a
    Poisson count clipped to them, or `least` each and the rest split, its excess over `most`
    dealt again among the parents with room."""
    if not len(weights):
        if total:
            raise ValueError("no parent rows to give children to")
        return np.empty(0, dtype=np.int64)
    share = weights / weights.sum()
    if total is None:
        counts = np.clip(rng.poisson(mean * len(weights) * share), least, most)
    else:
        if total < least * len(weights):
            raise ValueError(
                f"{total} rows cannot give {len(weights)} parents at least {least} each"
            )
        weighed = int((share > 0).sum())  # a parent of no weight takes `least` rows and no more
        if most is not None and total > least * len(weights) + (most - least) * weighed:
            raise ValueError(
                f"{total} rows cannot go to {len(weights)} parents at most {most} each, of which"
                f" {len(weights) - weighed} have no weight and take only {least}"
                if weighed < len(weights)
                else f"{total} rows cannot go to {weighed} parents at most {most} each"
            )
        counts = least + rng.multinomial(total - least * len(weights), share)
        while most is not None and (excess := int(np.maximum(counts - most, 0).sum())):
            counts = np.minimum(counts, most)
            room = share * (counts < most)
            counts += rng.multinomial(excess, room / room.sum())
    return rng.permutation(np.repeat(np.arange(len(weights)), counts))


DISTINCT_ROUNDS = 8  # redraws of repeated rows before a group is drawn whole, without replacement


def joint_codes(columns: list[np.ndarray], n: int) -> np.ndarray:
    """One integer per row, equal where every column agrees: -1 where any is blank (NaN or -1)."""
    joint = np.zeros(n, dtype=np.int64)
    for values in columns:
        codes = pd.factorize(values)[0]
        joint = np.where((joint < 0) | (codes < 0), -1, joint * (codes.max(initial=0) + 1) + codes)
        joint = np.where(joint < 0, -1, pd.factorize(joint)[0])
    return joint


def repeats(group: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """The rows whose pick an earlier row of their group already holds; group -1 is no group."""
    rows = np.flatnonzero((group >= 0) & (picks >= 0))
    rows = rows[np.lexsort((picks[rows], group[rows]))]
    same = (group[rows][1:] == group[rows][:-1]) & (picks[rows][1:] == picks[rows][:-1])
    out = np.zeros(len(group), dtype=bool)
    out[rows[1:][same]] = True
    return out


def distinct(
    child: np.ndarray,
    parent: np.ndarray,
    log_weights: np.ndarray,
    together: np.ndarray,
    rng: np.random.Generator,
    leave: bool = False,
) -> np.ndarray:
    """`matched`, with no two rows of one `together` group (-1: none) on the same parent. Repeats
    are redrawn a few rounds; a group still repeating, or with more rows than parents, is then
    drawn whole, without replacement, by Gumbel keys, so a full group costs its pool once. Rows a
    group has no parent left for point at nothing if `leave`, and raise otherwise."""
    blank = [np.where(codes < 0, np.nan, codes) for codes in (child, together)]
    group = joint_codes(blank, len(child))
    eligible = np.flatnonzero((parent >= 0) & np.isfinite(log_weights))
    pool = eligible[np.argsort(parent[eligible], kind="stable")]
    size = np.bincount(
        parent[pool], minlength=max(child.max(initial=-1), parent.max(initial=-1)) + 1
    )
    demand = np.bincount(group[group >= 0], minlength=group.max(initial=-1) + 1)
    first = np.full(len(demand), -1)
    first[group[group >= 0][::-1]] = np.flatnonzero(group >= 0)[::-1]
    supply = size[child[first]] if len(demand) else np.empty(0, dtype=np.int64)
    short = demand > supply
    if short.any() and not leave:
        worst = int(np.flatnonzero(short)[0])
        raise ValueError(
            f"{demand[worst]} rows that must not repeat a parent share only {supply[worst]}"
            " parents to point at"
        )
    picks = matched(child, parent, log_weights, rng)
    open_ = np.ones(len(group), dtype=bool)
    open_[group >= 0] = ~short[group[group >= 0]]
    for _ in range(DISTINCT_ROUNDS):
        clash = repeats(group, picks) & open_
        if not clash.any():
            break
        picks[clash] = matched(child[clash], parent, log_weights, rng)
    hard = np.union1d(np.unique(group[repeats(group, picks)]), np.flatnonzero(short))
    if not len(hard):
        return picks
    lengths, take = supply[hard], np.minimum(demand[hard], supply[hard])
    starts = np.searchsorted(parent[pool], child[first[hard]], side="left")
    owner = np.repeat(hard, lengths)
    offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    candidates = pool[np.repeat(starts, lengths) + offset]
    keys = log_weights[candidates] + rng.gumbel(size=len(candidates))
    candidates = candidates[np.lexsort((-keys, owner))]
    chosen = candidates[offset < np.repeat(take, lengths)]
    rows = np.flatnonzero(np.isin(group, hard))
    rows = rows[np.lexsort((rng.random(len(rows)), group[rows]))]
    rank = np.arange(len(rows)) - np.repeat(np.cumsum(demand[hard]) - demand[hard], demand[hard])
    served = rank < np.repeat(take, demand[hard])
    picks[rows] = -1
    picks[rows[served]] = chosen
    return picks
