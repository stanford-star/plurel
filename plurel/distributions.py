from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

BUSINESS_HOURS = (0.05,) * 7 + (0.5, 0.5) + (1.0,) * 9 + (0.5,) * 4 + (0.1,) * 2
CALENDAR_BATCH = 1_000_000
DAY, WEEK, YEAR = 86400.0, 7 * 86400.0, 365.2425 * 86400.0
LOG_VOLATILITY_SPREAD = 10.0
SPREAD_SPAN = 2.5  # log spreads are clipped here, to stay within decades
SERIES_WARP_SPAN = 3.5  # a series warp's log scale is softly capped here


@runtime_checkable
class Distribution(Protocol):
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray: ...


@dataclass(frozen=True)
class Normal:
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        if self.std < 0:
            raise ValueError("std must be non-negative")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(self.mean, self.std, n)


@dataclass(frozen=True)
class Uniform:
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if self.low >= self.high:
            raise ValueError("low must be below high")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, n)


@dataclass(frozen=True)
class Beta:
    alpha: float = 1.0
    beta: float = 1.0
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("alpha and beta must be positive")
        if self.low >= self.high:
            raise ValueError("low must be below high")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.low + (self.high - self.low) * rng.beta(self.alpha, self.beta, n)


@dataclass(frozen=True)
class LogNormal:
    mean: float = 0.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.lognormal(self.mean, self.sigma, n)


@dataclass(frozen=True)
class Exponential:
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.exponential(self.scale, n)


@dataclass(frozen=True)
class Pareto:
    """Lomax form, ``scale * pareto(alpha)``: the support starts at zero, not at ``scale``."""

    alpha: float = 2.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.scale <= 0:
            raise ValueError("alpha and scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.scale * rng.pareto(self.alpha, n)


@dataclass(frozen=True)
class Poisson:
    lam: float = 1.0

    def __post_init__(self) -> None:
        if self.lam <= 0:
            raise ValueError("lam must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.poisson(self.lam, n).astype(float)


@dataclass(frozen=True)
class Grid:
    """Evenly spaced levels, `step` apart and centered on zero, each equally likely."""

    levels: int = 2
    step: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.levels, int) or isinstance(self.levels, bool):
            raise ValueError("levels must be an integer")
        if self.levels < 2 or not 0.0 < self.step < np.inf:
            raise ValueError("at least two levels and a positive step")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return (rng.integers(self.levels, size=n) - (self.levels - 1) / 2.0) * self.step


@dataclass(frozen=True)
class Gumbel:
    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.gumbel(self.loc, self.scale, n)


@dataclass(frozen=True)
class Laplace:
    """Symmetric with heavier tails than the normal: a double exponential."""

    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.laplace(self.loc, self.scale, n)


@dataclass(frozen=True)
class StudentT:
    """Symmetric with power-law tails: the fewer the degrees of freedom, the more outliers."""

    df: float = 5.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.df <= 0 or self.scale <= 0:
            raise ValueError("df and scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.scale * rng.standard_t(self.df, n)


@dataclass(frozen=True)
class Gamma:
    """Positive and right-skewed, from exponential-like at shape 1 to near-normal at large shapes;
    the chi-square family is its shape-and-scale special case."""

    shape: float = 2.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.shape <= 0 or self.scale <= 0:
            raise ValueError("shape and scale must be positive")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.gamma(self.shape, self.scale, n)


@dataclass(frozen=True)
class NegativeBinomial:
    """Overdispersed counts: failures before ``successes`` successes at probability ``p``; the
    geometric family is its one-success case, the Poisson its limit."""

    successes: float = 2.0
    p: float = 0.5

    def __post_init__(self) -> None:
        if self.successes <= 0 or not 0.0 < self.p <= 1.0:
            raise ValueError("successes must be positive and p in (0, 1]")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.negative_binomial(self.successes, self.p, n).astype(float)


@dataclass(frozen=True)
class Affine:
    """``loc + scale * distribution``: a location and scale on any distribution; a negative scale
    mirrors it, which turns a right skew into a left one."""

    distribution: Distribution
    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scale == 0:
            raise ValueError("scale must be non-zero")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.loc + self.scale * self.distribution.sample(n, rng)


@dataclass(frozen=True)
class Mixture:
    components: tuple[Distribution, ...]
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.components) < 2:
            raise ValueError("a mixture needs at least two components")
        if self.weights is not None:
            if len(self.weights) != len(self.components):
                raise ValueError("one weight per component")
            if any(w <= 0 for w in self.weights) or not np.isclose(sum(self.weights), 1.0):
                raise ValueError("weights must be positive and sum to one")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        assignment = rng.choice(len(self.components), n, p=self.weights)
        draws = np.stack([component.sample(n, rng) for component in self.components])
        return draws[assignment, np.arange(n)]


@dataclass(frozen=True)
class Dirichlet:
    """Shares that sum to one: a node's dimensions are drawn jointly, one composition per row."""

    concentration: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.concentration) < 2:
            raise ValueError("a composition has at least two parts")
        if not all(0.0 < a < np.inf for a in self.concentration):
            raise ValueError("concentrations must be positive and finite")

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self.concentration) / sum(self.concentration)

    @property
    def std(self) -> np.ndarray:
        total = sum(self.concentration)
        return np.sqrt(self.mean * (1.0 - self.mean) / (total + 1.0))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.sample_rows(n, len(self.concentration), rng)[:, 0]

    def sample_rows(self, n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
        if dim != len(self.concentration):
            raise ValueError(f"concentration has {len(self.concentration)} parts, not {dim}")
        return rng.dirichlet(self.concentration, n)


@dataclass(frozen=True)
class Ball:
    """Uniform in the unit ball: a node's dimensions are drawn jointly, one point per row."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.sample_rows(n, 1, rng)[:, 0]

    def sample_rows(self, n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
        direction = rng.standard_normal((n, dim))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return rng.random((n, 1)) ** (1.0 / dim) * direction


@dataclass(frozen=True)
class Correlated:
    """Independent draws of `base` per dimension, mixed across a node's dimensions by `mixing`."""

    base: Distribution
    mixing: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.mixing, np.ndarray) or not np.isfinite(self.mixing).all():
            raise ValueError("mixing must be a finite array")
        if self.mixing.ndim != 2 or self.mixing.shape[0] != self.mixing.shape[1]:
            raise ValueError("mixing must be a square matrix, one row per dimension")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.sample_rows(n, 1, rng)[:, 0]

    def sample_rows(self, n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
        if len(self.mixing) != dim:
            raise ValueError(f"mixing is for {len(self.mixing)} dimensions, not {dim}")
        draws = np.stack([self.base.sample(n, rng) for _ in range(dim)], axis=1)
        return draws @ self.mixing.T


@dataclass(frozen=True)
class Trend:
    alpha: float = 1.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")

    def values(self, t: np.ndarray) -> np.ndarray:
        return self.scale * t**self.alpha


@dataclass(frozen=True)
class Cycle:
    periods: float = 1.0
    scale: float = 1.0
    phase: float = 0.0

    def __post_init__(self) -> None:
        if self.periods <= 0:
            raise ValueError("periods must be positive")

    def values(self, t: np.ndarray) -> np.ndarray:
        return self.scale * np.sin(2.0 * np.pi * self.periods * t + self.phase)


def recur(rho: float, inputs: np.ndarray) -> np.ndarray:
    """``x[t] = rho * x[t - 1] + inputs[t]`` from zero, as a scan over blocks short enough for the
    powers of `rho` to stay finite."""
    n = len(inputs)
    block = min(n, int(250.0 / -np.log10(rho))) if rho else 0
    if not block:
        return inputs
    powers = rho ** np.arange(1, block + 1)
    out, carry = np.empty(n), 0.0
    for start in range(0, n, block):
        steps = powers[: min(block, n - start)]
        out[start : start + block] = steps * (
            np.cumsum(inputs[start : start + block] / steps) + carry
        )
        carry = out[start + len(steps) - 1]
    return out


@dataclass(frozen=True)
class Seasonal:
    """Cycles over calendar time, a sine per period in seconds, plus a step on days of the year."""

    periods: tuple[float, ...] = ()
    scales: tuple[float, ...] = ()
    phases: tuple[float, ...] = ()
    holidays: tuple[int, ...] = ()
    holiday_scale: float = 0.0

    def __post_init__(self) -> None:
        if not len(self.periods) == len(self.scales) == len(self.phases):
            raise ValueError("one scale and one phase per period")
        if not np.isfinite([*self.periods, *self.scales, *self.phases, self.holiday_scale]).all():
            raise ValueError("periods, scales and phases must be finite")
        if any(p <= 0 for p in self.periods):
            raise ValueError("periods must be positive")
        if len(set(self.holidays)) < len(self.holidays) or any(
            not isinstance(day, int | np.integer) or not 0 <= day <= 365 for day in self.holidays
        ):
            raise ValueError("holidays are distinct days of the year, 0 to 365 from January 1")
        if bool(self.holidays) != (self.holiday_scale != 0):
            raise ValueError("holidays need a nonzero holiday_scale, and it needs holidays")

    @property
    def peak(self) -> float:
        """An upper bound of the values."""
        return float(np.abs(self.scales).sum() + max(self.holiday_scale, 0.0))

    def values(self, seconds: np.ndarray) -> np.ndarray:
        """The season at each time in epoch seconds."""
        seconds = np.asarray(seconds, dtype=float)
        out = np.zeros(seconds.shape)
        for period, scale, phase in zip(self.periods, self.scales, self.phases):
            out += scale * np.sin(2.0 * np.pi * (seconds % period) / period + phase)
        if self.holidays:
            days = np.floor(seconds / DAY).astype(np.int64).astype("datetime64[D]")
            day = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64)
            out += self.holiday_scale * np.isin(day, self.holidays)
        return out


@dataclass(frozen=True)
class AutoRegressive:
    rho: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        if self.scale < 0:
            raise ValueError("scale must be non-negative")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return recur(self.rho, rng.normal(0.0, self.scale, n))


@dataclass(frozen=True)
class Regimes:
    """An AR(1) that reverts at `rho` to the level of its regime, with that regime's volatility;
    it moves to another regime, drawn uniformly, `switches` times over the series in expectation,
    at most every step. Its log volatility also follows an AR(1) at `vol_rho` with innovations
    of `vol_scale`, a long-run spread of at most `LOG_VOLATILITY_SPREAD` so values stay finite;
    both start at their regime's or long-run spread."""

    levels: tuple[float, ...] = (0.0, 1.0)
    scales: tuple[float, ...] = (1.0, 1.0)
    rho: float = 0.9
    switches: float = 2.0
    vol_rho: float = 0.0
    vol_scale: float = 0.0

    def __post_init__(self) -> None:
        if len(self.levels) < 2 or len(self.scales) != len(self.levels):
            raise ValueError("at least two regimes, one level and one scale each")
        if not np.isfinite((*self.levels, *self.scales, self.switches, self.vol_scale)).all():
            raise ValueError("levels, scales, switches and vol_scale must be finite")
        if min(self.scales) < 0 or self.vol_scale < 0 or self.switches < 0:
            raise ValueError("scales and switches must be non-negative")
        if not (0.0 <= self.rho < 1.0 and 0.0 <= self.vol_rho < 1.0):
            raise ValueError("rho and vol_rho must be in [0, 1)")
        if self.vol_scale > LOG_VOLATILITY_SPREAD * np.sqrt(1.0 - self.vol_rho**2):
            raise ValueError(
                f"the log volatility's spread, vol_scale / sqrt(1 - vol_rho**2), is at most "
                f"{LOG_VOLATILITY_SPREAD}"
            )

    def states(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """The regime of each step, a Markov chain from a uniform start."""
        k = len(self.levels)
        moves = np.where(rng.random(n) * n < self.switches, rng.integers(1, k, n), 0)
        moves[:1] = rng.integers(k)
        return np.cumsum(moves) % k

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        state, levels = self.states(n, rng), np.asarray(self.levels)
        log_volatility = rng.normal(0.0, self.vol_scale, n)
        log_volatility[:1] /= np.sqrt(1.0 - self.vol_rho**2)
        volatility = np.exp(recur(self.vol_rho, log_volatility))
        inputs = (1.0 - self.rho) * levels[state]
        inputs += np.asarray(self.scales)[state] * volatility * rng.standard_normal(n)
        inputs[:1] += self.rho * levels[state[:1]]
        return recur(self.rho, inputs)


@dataclass(frozen=True)
class Shocks:
    """Sparse shocks, `count` over the series in expectation and at most one per step: a Laplace
    draw of `scale`, a spike added once, or kept in the level from then on if `persistent`."""

    count: float = 1.0
    scale: float = 1.0
    persistent: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite((self.count, self.scale)).all():
            raise ValueError("count and scale must be finite")
        if self.count < 0 or self.scale < 0:
            raise ValueError("count and scale must be non-negative")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        shocks = np.where(rng.random(n) * n < self.count, rng.laplace(0.0, self.scale, n), 0.0)
        return np.cumsum(shocks) if self.persistent else shocks


@dataclass(frozen=True)
class TimeSeries:
    """Trend, cycle, noise and persistent shocks summed, then with `spread` warped multiplicatively:
    the standardized sum z becomes ``expm1(spread * z) / spread`` with its exponent softly capped at
    `SERIES_WARP_SPAN`, mapped back through the sum's center and scale, so the series swings more
    where its level is high, or less if negative; spikes are added after."""

    trend: Trend = field(default_factory=Trend)
    cycle: Cycle = field(default_factory=Cycle)
    noise: AutoRegressive | Regimes = field(default_factory=AutoRegressive)
    shocks: tuple[Shocks, ...] = ()
    spread: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.spread):
            raise ValueError("spread must be finite")

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n)
        values = self.trend.values(t) + self.cycle.values(t) + self.noise.sample(n, rng)
        spikes = np.zeros(n)
        for shock in self.shocks:
            if shock.persistent:
                values = values + shock.sample(n, rng)
            else:
                spikes = spikes + shock.sample(n, rng)
        deviation = values.std() if n else 0.0
        if self.spread and deviation > 0:
            center = values.mean()
            z = self.spread * (values - center) / deviation
            warped = np.expm1(SERIES_WARP_SPAN * np.tanh(z / SERIES_WARP_SPAN))
            values = center + deviation * warped / self.spread
        return values + spikes


@dataclass(frozen=True)
class Calendar:
    """Epoch seconds over `[start, end]` weighted by weekday, hour and exp of `season`, from a daily
    log rate rising by `growth` and wandering as a stationary `wander`, rounded down to `resolution`
    from `start`."""

    start: pd.Timestamp
    end: pd.Timestamp
    weekday_weights: tuple[float, ...] = (1.0,) * 7
    hour_weights: tuple[float, ...] = BUSINESS_HOURS
    growth: float = 0.0
    wander: AutoRegressive | None = None
    resolution: float | None = None
    season: Seasonal | None = None

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if len(self.weekday_weights) != 7 or len(self.hour_weights) != 24:
            raise ValueError("seven weekday weights and twenty-four hour weights")
        for weights in (self.weekday_weights, self.hour_weights):
            if min(weights) < 0 or max(weights) <= 0:
                raise ValueError("weights must be non-negative with a positive entry")
        if not np.isfinite(self.growth):
            raise ValueError("growth must be finite")
        if self.resolution is not None and not 0.0 < self.resolution < np.inf:
            raise ValueError("resolution must be positive seconds")

    def weights(self, seconds: np.ndarray) -> np.ndarray:
        """The weight of each epoch second: its weekday's times its hour's times exp of its season."""
        whole = np.floor(seconds).astype(np.int64)
        weekday = np.asarray(self.weekday_weights)[(whole // 86400 + 3) % 7]
        weight = weekday * np.asarray(self.hour_weights)[whole % 86400 // 3600]
        return weight if self.season is None else weight * np.exp(self.season.values(seconds))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sorted epoch seconds, uniform within days drawn by their rate and thinned by the
        weights: a draw is kept with probability its weight over the largest weight."""
        if n == 0:
            return np.empty(0)
        start, end = self.start.timestamp(), self.end.timestamp()
        if end - start < 8 * 86400.0:
            cells = np.arange(np.floor(start / 3600.0), np.ceil(end / 3600.0)) * 3600.0
            if not self.weights(np.maximum(cells, start)).any():
                raise ValueError("the calendar puts no weight on its span")
        weekday, hour = np.asarray(self.weekday_weights), np.asarray(self.hour_weights)
        top, typical = weekday.max() * hour.max(), weekday.mean() * hour.mean()
        if self.season is not None:
            top *= np.exp(self.season.peak)
        rate = self.daily(rng)
        lengths = np.minimum(end - start - 86400.0 * np.arange(len(rate)), 86400.0)
        kept, count = [], 0
        while count < n:
            draws = min(int(1.1 * (n - count) * top / typical) + 16, CALENDAR_BATCH)
            if not len(rate):
                seconds = rng.uniform(start, end, draws)
            else:
                days = rng.choice(len(rate), draws, p=rate)
                seconds = start + days * 86400.0 + rng.random(draws) * lengths[days]
            kept.append(seconds[rng.uniform(0.0, top, draws) < self.weights(seconds)])
            count += len(kept[-1])
        seconds = np.sort(np.concatenate(kept)[:n])
        if self.resolution is None:
            return seconds
        return start + np.floor((seconds - start) / self.resolution) * self.resolution

    def daily(self, rng: np.random.Generator) -> np.ndarray:
        """Each day's share of the events, the last day's by its part in range; empty if flat."""
        if self.growth == 0.0 and self.wander is None:
            return np.empty(0)
        span = (self.end - self.start).total_seconds() / 86400.0
        days = int(np.ceil(span))
        log = self.growth * np.linspace(0.0, 1.0, days)
        if self.wander is not None:
            rho, scale = self.wander.rho, self.wander.scale
            settled = rng.normal(0.0, scale / np.sqrt(1.0 - rho**2)) * rho ** np.arange(1, days + 1)
            log = log + settled + self.wander.sample(days, rng)
        rate = np.exp(log - log.max()) * np.minimum(span - np.arange(days), 1.0)
        return rate / rate.sum()


CENTRAL = (0.005, 0.995)  # the quantiles a placed range spans


def record_step(low: float, high: float) -> float:
    """The power of ten a value on `[low, high]` is recorded to: about a 500th of the span."""
    return float(10.0 ** np.floor(np.log10((high - low) / 500.0)))


def placed(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """The values moved so their central 99% spans `[low, high]`, recorded to its step."""
    ends = np.quantile(values, CENTRAL)
    unit = (values - ends[0]) / (ends[1] - ends[0] or 1.0)
    step = record_step(low, high)
    return np.clip(np.round((low + unit * (high - low)) / step) * step, low, high)


@dataclass(frozen=True)
class Bounded:
    """A distribution moved by `loc` and `scale` onto `[low, high]`, recorded to a `step`."""

    base: Distribution
    loc: float
    scale: float
    low: float
    high: float
    step: float

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        moved = self.loc + self.scale * self.base.sample(n, rng)
        return np.clip(np.round(moved / self.step) * self.step, self.low, self.high)


SHAPE_KINDS = ("symmetric", "right", "left", "bimodal", "multimodal", "counts", "zero_inflated")


def _pick(rng: np.random.Generator, *families):
    return families[int(rng.integers(len(families)))]()


def shape(kind: str, rng: np.random.Generator) -> Distribution:
    """One plurel distribution of shape class ``kind``, its family and parameters drawn."""
    u = rng.uniform
    if kind == "symmetric":
        return _pick(
            rng,
            lambda: Normal(0.0, u(0.3, 4.0)),
            lambda: Uniform(-(w := u(0.5, 6.0)), w),
            lambda: Laplace(0.0, u(0.4, 2.5)),
            lambda: StudentT(u(2.2, 15.0), u(0.4, 1.8)),
        )
    if kind in ("right", "left"):
        tail = _pick(
            rng,
            lambda: LogNormal(0.0, u(0.4, 2.5)),
            lambda: Gamma(u(1.1, 5.0), u(0.4, 2.5)),
            lambda: Exponential(u(0.4, 2.5)),
            lambda: Pareto(u(1.2, 6.0)),
            lambda: Gumbel(0.0, u(0.4, 2.0)),
        )
        return Affine(tail, scale=-1.0) if kind == "left" else tail
    if kind in ("bimodal", "multimodal"):
        # unequal component weights and per-component spreads, jittered centers: real mixtures
        # are a dominant mode plus minorities, not evenly spaced equal humps
        modes = 2 if kind == "bimodal" else int(rng.integers(3, 6))
        span = u(2.5, 7.0)
        centers = np.linspace(-span / 2, span / 2, modes) + u(-0.15, 0.15, modes) * span
        weights = np.clip(rng.dirichlet(np.full(modes, u(0.8, 4.0))), 0.05, None)
        spreads = u(0.25, 1.2, modes)
        components = tuple(
            Normal(float(c), float(s)) for c, s in zip(centers, spreads, strict=True)
        )
        return Mixture(components, tuple(float(w) for w in weights / weights.sum()))
    if kind == "counts":
        # integer-valued measured quantities (events, items): right-skewed, tie-bearing,
        # non-negative, the dominant real numeric column shape
        return _pick(
            rng,
            lambda: Poisson(u(0.5, 80.0)),
            lambda: NegativeBinomial(u(0.8, 8.0), u(0.1, 0.8)),
        )
    if kind == "zero_inflated":
        # a point mass at zero plus a right tail (spend, claims, counts of rare events)
        zeros = float(u(0.15, 0.85))
        tail = _pick(
            rng,
            lambda: Exponential(u(0.4, 2.5)),
            lambda: LogNormal(0.0, u(0.4, 1.5)),
            lambda: Gamma(u(1.0, 4.0), u(0.4, 2.0)),
        )
        return Mixture((Normal(0.0, 0.0), tail), (zeros, 1.0 - zeros))
    raise ValueError(f"unknown shape {kind!r}; expected one of {SHAPE_KINDS}")
