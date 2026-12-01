from collections.abc import Callable

import numpy as np

from plurel.graph import ROWWISE, TRANSFORM_NAMES, Function, Power, apply_transform

ACTIVATIONS = tuple(name for name in TRANSFORM_NAMES if name != "identity")
ELEMENTWISE = tuple(name for name in TRANSFORM_NAMES if name not in ROWWISE)
NARROW = tuple(name for name in ACTIVATIONS if name not in ROWWISE)
KERNEL_DIMS = 3

Sampler = Callable[[int, int, np.random.Generator], np.ndarray]


def _log_uniform(low: float, high: float, size, rng: np.random.Generator) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), size))


def power_law(size: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Weight vectors along the last axis, i^-q exp(sigma z) shuffled, at L2 norm sqrt(length)."""
    n = size[-1]
    q = _log_uniform(0.1 / np.log(n + 1), 6.0, (*size[:-1], 1), rng)
    sigma = _log_uniform(1e-4, 10.0, (*size[:-1], 1), rng)
    log_w = sigma * rng.standard_normal(size) - q * np.log(np.arange(1, n + 1))
    w = np.exp(log_w - log_w.max(-1, keepdims=True))
    w /= np.linalg.norm(w, axis=-1, keepdims=True)
    return np.sqrt(n) * rng.permuted(w, axis=-1)


def activation(rng: np.random.Generator, width: int = 2) -> Function:
    """A named activation two times in three, else a power; per-row ones only if `width` > 1."""
    pick = rng.integers(6)
    if pick < 4:
        return str(rng.choice(ACTIVATIONS if width > 1 else NARROW))
    return Power(float(_log_uniform(0.1, 10.0, None, rng)), signed=pick == 4)


def _gaussian(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((d_out, d_in))


def _power_law(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((d_out, d_in)) * power_law((d_out, d_in), rng)


def _singular_values(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    d = min(d_in, d_out)
    left = rng.standard_normal((d_out, d)) * power_law((d,), rng)
    return left @ rng.standard_normal((d, d_in))


def _kernel(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    k = min(int(_log_uniform(1.0, 16.0, None, rng)), 15)
    centers = rng.standard_normal((k, KERNEL_DIMS))
    spread = rng.standard_normal((k, KERNEL_DIMS, KERNEL_DIMS))
    spread *= power_law((k, KERNEL_DIMS), rng)[:, None, :]
    level, regime = rng.standard_normal(2)
    spread *= np.exp(level + regime * rng.standard_normal((k, 1, 1)))
    weights = power_law((k,), rng)
    component = rng.choice(k, d_out + d_in, p=weights / weights.sum())
    noise = rng.standard_normal((d_out + d_in, KERNEL_DIMS))
    points = centers[component] + np.einsum("nij,nj->ni", spread[component], noise)
    distance = np.linalg.norm(points[:d_out, None] - points[None, d_out:], axis=-1)
    gamma = _log_uniform(0.1, 10.0, None, rng)
    return np.exp(-gamma * distance) * rng.choice((-1.0, 1.0), (d_out, d_in))


def _activated(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    base = BASES[str(rng.choice(tuple(BASES)))](d_in, d_out, rng)
    entries = apply_transform(activation(rng, width=1), base.reshape(1, -1)).reshape(base.shape)
    return entries + 1e-3 * rng.standard_normal(base.shape)


def weights(name: str, d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    """A (d_in, d_out) matrix from the named sampler, each output's weights at unit L2 norm."""
    w = SAMPLERS[name](d_in, d_out, rng)
    w = w + 1e-6 * rng.standard_normal(w.shape)
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).T


BASES: dict[str, Sampler] = {
    "gaussian": _gaussian,
    "power_law": _power_law,
    "singular_values": _singular_values,
    "kernel": _kernel,
}
SAMPLERS: dict[str, Sampler] = {**BASES, "activated": _activated}
