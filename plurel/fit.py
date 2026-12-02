"""Realizing fits a database to one draw of its rows: each scored column's bias to its shares, then
every level cut pinned where that draw puts it. A table of more given rows than `CALIBRATION_ROWS`
takes part with a random `CALIBRATION_ROWS` of them, so the draw stays small however large the
real tables are."""

from collections.abc import Mapping
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter

import numpy as np
import pandas as pd
from scipy.stats import poisson

from plurel.columns import Column
from plurel.declare import ForeignKey, PrimaryKey
from plurel.graph import Edge, LookupEdge, Node, level_edges
from plurel.random import lane

CALIBRATION_ROWS = 4096  # rows of the draw that realizing fits a table's edges and scores to
CALIBRATION_PASSES = 100
CALIBRATION_TOLERANCE = 0.01  # the largest bias step, in noise units, at which a fit stops


def fit_bias(
    column: Column, latents: Mapping[str, np.ndarray], rng: np.random.Generator
) -> tuple[float, ...]:
    """The bias under which a scored column meets its shares: a fixed point on one draw and fresh
    Gumbel noise, each pass shifting a level by the noise scale times the log of its wanted over
    its seen share."""
    node, n = column.node, len(next(iter(latents.values())))
    scores = sum(edge.apply(latents[edge.parent]) for edge in node.edges)
    noise = rng.gumbel(0.0, node.noise.scale, size=(n, node.dim))
    wanted, biases = np.asarray(column.fit_shares), np.zeros(node.dim)
    for _ in range(CALIBRATION_PASSES):
        codes = np.argmax(scores + biases + noise, axis=1)
        shares = np.bincount(codes, minlength=node.dim) / n
        step = node.noise.scale * np.log(wanted / np.maximum(shares, 1.0 / n))
        if np.abs(step).max() < CALIBRATION_TOLERANCE * node.noise.scale:
            break
        biases += step
    return tuple(float(b) for b in biases - biases.mean())


def biased(table, name: str, bias: tuple[float, ...]):
    """The table with its scored column `name` under `bias`."""
    column = table.columns[name]
    return table.like({**table.table, name: replace(column, node=replace(column.node, bias=bias))})


def cut(table, latents: Mapping[str, np.ndarray]):
    """The table with every binned column cut at fixed edges, its latent's quantiles at its shares,
    and what reads its levels cut there too. Rows sharing a parent are not independent, so a column
    that depends on a key keeps cutting each draw at its shares."""
    edges = {
        name: tuple(float(e) for e in level_edges(latents[name], column.category_probabilities))
        for name, column in table.columns.items()
        if column.kind == "categorical" and column.values is None and column.node.dim == 1
        if name not in table.crossing
    }

    def read(edge: Edge) -> Edge:
        if isinstance(edge, LookupEdge) and edge.parent in edges:
            return replace(edge, edges=edges[edge.parent])
        return edge

    def fixed(node: Node) -> Node:
        spread = node.spread and read(node.spread)
        return replace(node, edges=tuple(map(read, node.edges)), spread=spread)

    entries: dict[str, object] = {}
    for name, entry in table.table.items():
        if isinstance(entry, Column) and entry.values is None:
            entry = replace(entry, node=fixed(entry.node), binning=edges.get(name))
        elif isinstance(entry, Node):
            entry = fixed(entry)
        entries[name] = entry
    return table.like(entries)


def fits(table) -> bool:
    """Whether realizing fits anything of a table to a draw: a scored column, or a level cut of a
    generated table's categorical that depends on no key, as `cut` pins."""
    for name, column in table.columns.items():
        if not isinstance(column, Column) or column.values is not None:
            continue
        cuttable = column.kind == "categorical" and column.node.dim == 1
        if column.fit_shares or table.size is None and cuttable and name not in table.crossing:
            return True
    return False


def clipped_mean(mean: float, least: int, most: int | None) -> float:
    """The mean of a Poisson count around `mean` clipped to `least` and `most`."""
    top = most if most is not None else int(mean + 12 * np.sqrt(mean) + 12)
    k = np.arange(top + 1)
    pmf = poisson.pmf(k, mean)
    return float((pmf * np.clip(k, least, most)).sum() + (1.0 - pmf.sum()) * top)


def calibration_rows(schema, given: Mapping[str, int] | None) -> dict[str, int]:
    """Row counts of the calibration draw: those given, else each table's given rows, else
    `CALIBRATION_ROWS`; a table whose rows a key counts takes what the counts give, and one with a
    key unique on its own takes at most its parent's rows, a counted parent then taking the total
    its counts give on average."""
    given = dict(given or {})
    rows = {
        t: CALIBRATION_ROWS if scm.size is None else scm.size
        for t, scm in schema.tables.items()
        if t not in schema.sized
    }
    for fk in schema.keys.values():
        if (
            fk.values is not None
            and fk.parent in rows
            and schema.parent_keys(fk) is None
            and fk.values.notna().any()
        ):
            rows[fk.parent] = max(rows[fk.parent], int(fk.values.max()) + 1)
    rows |= given
    for (table, _), fk in schema.keys.items():
        if fk.unique is not True or fk.nullable or table in given or table not in rows:
            continue
        if fk.parent not in rows and fk.parent in schema.sized:
            counts = schema.keys[fk.parent, schema.sized[fk.parent]]
            if counts.parent in rows:
                spec = counts.counts
                total = round(clipped_mean(spec.mean, spec.least, spec.most) * rows[counts.parent])
                rows[fk.parent] = max(1, min(total, CALIBRATION_ROWS))
        if fk.parent in rows:
            rows[table] = min(rows[table], rows[fk.parent])
    return rows


def kept_rows(schema, seed: int) -> dict[str, np.ndarray]:
    """The rows each table of given rows keeps in the calibration draw, by position, for the tables
    that change: a random `CALIBRATION_ROWS` of a larger one, and of a table whose given keys point
    into a table that changed, the rows pointing at kept parent rows or nowhere. Parents go first."""
    real = {t: scm for t, scm in schema.tables.items() if scm.size is not None}
    parents = {
        t: {
            fk.parent
            for fk in scm.fkeys.values()
            if fk.values is not None and fk.parent in real and fk.parent != t
        }
        for t, scm in real.items()
    }
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError:
        order = tuple(real)  # keys in a cycle: a key into a later table is remapped, not filtered
    keep: dict[str, np.ndarray] = {}
    for table in order:
        scm, rows = real[table], np.arange(real[table].size)
        reads_changed = False
        for fk in scm.fkeys.values():
            if fk.values is None or fk.parent not in keep or fk.parent == table:
                continue
            reads_changed = True
            positions = parent_positions(schema, fk)
            rows = rows[
                fk.values.isna().to_numpy()[rows] | np.isin(positions[rows], keep[fk.parent])
            ]
        if len(rows) > CALIBRATION_ROWS:
            chosen = lane(seed, "fit rows", schema.identity[table]).choice(
                rows, CALIBRATION_ROWS, replace=False
            )
            rows = np.sort(chosen)
        if reads_changed or len(rows) < scm.size:
            keep[table] = rows
    for table, scm in real.items():  # given keys into a table that changed are remapped
        if table not in keep and any(
            fk.values is not None and fk.parent in keep for fk in scm.fkeys.values()
        ):
            keep[table] = np.arange(scm.size)
    return keep


def parent_positions(schema, fk: ForeignKey) -> np.ndarray:
    """The parent row each given key value names, -1 where blank."""
    keys = schema.parent_keys(fk)
    index = pd.RangeIndex(schema.tables[fk.parent].size) if keys is None else pd.Index(keys)
    return index.get_indexer(fk.values)


def sliced(schema, table: str, keep: Mapping[str, np.ndarray]):
    """`table` with only its kept rows, its given keys pointing at its parents' kept rows: a key
    whose parent row was left out is blank."""
    scm, rows = schema.tables[table], keep[table]
    entries: dict[str, object] = {}
    for name, entry in scm.table.items():
        if isinstance(entry, ForeignKey) and entry.values is not None:
            values = entry.values.iloc[rows].reset_index(drop=True)
            if entry.parent in keep:
                old = parent_positions(schema, entry)[rows]
                new = pd.Series(np.arange(len(keep[entry.parent])), index=keep[entry.parent])
                kept = pd.Series(old).map(new)
                if schema.parent_keys(entry) is None:
                    values = kept.astype("Int64")
                else:
                    values = values.where(kept.notna().to_numpy())
            entry = replace(entry, values=values)
        elif isinstance(entry, Column | PrimaryKey) and entry.values is not None:
            entry = replace(entry, values=entry.values.iloc[rows].reset_index(drop=True))
        entries[name] = entry
    return scm.like(entries)


def fitted(schema, seed: int, given: Mapping[str, int] | None = None):
    """The schema with its scores and level cuts fit to one draw, each scored column after those
    it reads; a schema with nothing to fit is itself. The draw takes `calibration_rows`. Every fit
    draws from streams named by its table and column, so adding a column moves no other fit. Given
    rows cut each draw: they are all the rows there are."""
    if not any(fits(scm) for scm in schema.tables.values()):
        return schema
    tables, rebuilt = dict(schema.tables), type(schema)
    keep = kept_rows(schema, seed)
    # the calibration draw's tables: the same, those of many given rows cut once to their kept rows
    small = {t: sliced(schema, t, keep) if t in keep else scm for t, scm in tables.items()}
    rows = calibration_rows(
        rebuilt(small), {t: n for t, n in (given or {}).items() if t not in keep}
    )

    def draw(stream):
        try:
            return rebuilt(small).sample_with_latents(rows, seed=stream)[1]
        except ValueError as error:
            raise ValueError(
                f"realizing fits to one draw of {rows} rows, which failed: {error}. If those"
                " sizes cannot be drawn, pass feasible ones to realize(seed, rows)"
            ) from error

    for table, scm in schema.tables.items():
        for name in scm.order:
            if getattr(scm.columns.get(name), "fit_shares", None):
                identity = schema.identity[table]
                latents = draw(lane(seed, "fit", identity, name))
                noise = lane(seed, "fit noise", identity, name)
                bias = fit_bias(small[table].columns[name], latents[table], noise)
                tables[table] = biased(tables[table], name, bias)
                small[table] = biased(small[table], name, bias) if table in keep else tables[table]
    latents = draw(lane(seed, "fit cuts"))
    return rebuilt(
        {t: scm if scm.size is not None else cut(scm, latents[t]) for t, scm in tables.items()}
    )
