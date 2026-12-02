"""Decision boundaries of tables drawn by `TablePrior`, as in the README.

For each table seed, takes the first of up to three categorical columns, coded ones included,
whose recorded classes are 2 to 6 above 3% and none above 80%, with two numeric scalar causes
upstream among its first four pairs whose map has 2 to 6 classes, none above 80%, changes along
both axes and little speckle. The two causes are held on a grid over their 2-98% quantiles and
every other source node at its median, so the map is the mechanism's own boundary, not a fitted
classifier; each cell shows the class drawn most often over several data seeds. A categorical
source is held at its most common level instead of a median. Pairs are searched on a coarse grid
and drawn on a fine one, and the six largest classes of each map get colours, the rest a neutral
grey. Table seeds are scanned from 0 until enough maps are clear, up to a fixed limit, so the
figure follows the prior as it changes. Needs matplotlib; takes about a minute for the default
eight maps, and PLUREL_QUICK=1 draws one table on a small grid."""

import argparse
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from threadpoolctl import threadpool_limits

from plurel import TablePrior

SURFACE = "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
OTHER = "#c9c9c4"
QUICK = os.environ.get("PLUREL_QUICK") == "1"
SEARCH = (40, 5)
DRAW = (60, 8) if QUICK else (300, 25)
MAX_SEED = 500
COLUMNS, PAIRS = 3, 4


def majority(labels: np.ndarray, size: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(labels, size // 2, mode="edge"), (size, size)
    ).reshape(*labels.shape, size * size)
    return np.stack([(windows == c).sum(-1) for c in range(-1, labels.max() + 1)]).argmax(0) - 1


def ancestors(table, name: str) -> set[str]:
    found, stack = set(), [name]
    while stack:
        for parent in table.nodes[stack.pop()].parents:
            if parent not in found:
                found.add(parent)
                stack.append(parent)
    return found


def typical(table, name: str, values: np.ndarray) -> np.ndarray:
    if table.nodes[name].onehot:
        return np.eye(values.shape[1])[np.bincount(values.argmax(1)).argmax()]
    return np.median(values, axis=0)


def classes(table, column, a, b, natural, sources, grid, draws) -> np.ndarray:
    xs, ys = (np.linspace(*np.quantile(natural[n][:, 0], [0.02, 0.98]), grid) for n in (a, b))
    held = {s: np.tile(typical(table, s, natural[s]), (grid * grid, 1)) for s in sources}
    held[a], held[b] = (v.reshape(-1, 1) for v in np.meshgrid(xs, ys))
    samples = [
        table.sample_with_latents(grid * grid, seed=seed, held=held)[0][column]
        for seed in range(draws)
    ]
    levels = sorted(set().union(*(set(s.dropna()) for s in samples)))
    votes = np.stack([pd.Categorical(s, categories=levels).codes for s in samples])
    counts = np.stack([(votes == c).sum(0) for c in range(len(levels))])
    mode = np.where(counts.max(0) > 0, counts.argmax(0), -1)
    return mode.reshape(grid, grid)


def balanced(recorded: pd.Series) -> bool:
    shares = recorded.value_counts(normalize=True)
    return 2 <= (shares > 0.03).sum() <= 6 and shares.max() < 0.8


def clear(labels: np.ndarray) -> bool:
    known = labels[labels >= 0]
    shares = np.bincount(known) / max(known.size, 1)
    smooth = majority(labels, 3)
    across, along = ((np.diff(smooth, axis=k) != 0).mean() for k in (1, 0))
    return (
        2 <= (shares > 0.03).sum() <= 6
        and shares.max() < 0.8
        and min(across, along) > 0.2 * max(across, along)
        and (smooth != labels).mean() < 0.06
    )


def boundary(seed: int) -> np.ndarray | None:
    table = TablePrior().realize(seed)
    frame, natural = table.sample_with_latents(4000, seed=0)
    sources = [n for n, node in table.nodes.items() if not node.edges]
    candidates = [
        (column, entry)
        for column, entry in table.columns.items()
        if getattr(entry, "kind", None) == "categorical"
        and entry.node.edges
        and balanced(frame[column])
    ]
    for column, entry in candidates[:COLUMNS]:
        upstream = ancestors(table, entry.node.edges[0].parent)
        scalars = sorted(
            n for n in upstream if table.nodes[n].dim == 1 and not table.nodes[n].onehot
        )
        for a, b in itertools.islice(itertools.combinations(scalars, 2), PAIRS):
            if clear(classes(table, column, a, b, natural, sources, *SEARCH)):
                return classes(table, column, a, b, natural, sources, *DRAW)
    return None


def image(labels: np.ndarray, tint: float = 0.22) -> np.ndarray:
    labels = majority(labels, 3)
    known = labels >= 0
    order = np.argsort(-np.bincount(labels[known]), kind="stable")
    colours = [to_rgb(SERIES[r]) if r < len(SERIES) else to_rgb(OTHER) for r in np.argsort(order)]
    palette = np.array(colours) * (1 - tint) + tint
    rgb = np.full((*labels.shape, 3), to_rgb(SURFACE))
    rgb[known] = palette[labels[known]]
    smooth = majority(labels, 5)
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= smooth[:, 1:] != smooth[:, :-1]
    edge[1:, :] |= smooth[1:, :] != smooth[:-1, :]
    rgb[edge] = 1.0
    return rgb


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--count", type=int, default=1 if QUICK else 8)
parser.add_argument("--out", default="decision_boundaries.png")
args = parser.parse_args()

with threadpool_limits(1):
    found = (m for m in map(boundary, range(MAX_SEED)) if m is not None)
    maps = list(itertools.islice(found, args.count))
if len(maps) < args.count:
    raise ValueError(f"only {len(maps)} tables among seeds below {MAX_SEED} have a clear boundary")
cols = min(4, len(maps))
rows = -(-len(maps) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), facecolor=SURFACE, squeeze=False)
for ax in axes.flat:
    ax.set_axis_off()
for ax, labels in zip(axes.flat, maps):
    ax.imshow(image(labels), origin="lower", interpolation="nearest")
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.04, hspace=0.04)
fig.savefig(args.out, dpi=220, facecolor=SURFACE)
print(f"{len(maps)} tables drawn to {args.out}")
