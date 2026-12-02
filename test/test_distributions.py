from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from plurel.distributions import (
    DAY,
    WEEK,
    Affine,
    AutoRegressive,
    Ball,
    Beta,
    Calendar,
    Correlated,
    Cycle,
    Distribution,
    Exponential,
    Gamma,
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
from plurel.graph import Node, SeasonEdge

START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2021-01-01")

EXAMPLES = {
    "normal": Normal(),
    "uniform": Uniform(),
    "beta": Beta(2.0, 3.0, low=-1.0, high=4.0),
    "lognormal": LogNormal(),
    "exponential": Exponential(),
    "pareto": Pareto(),
    "poisson": Poisson(3.0),
    "gumbel": Gumbel(),
    "laplace": Laplace(),
    "student_t": StudentT(4.0),
    "gamma": Gamma(2.0, 0.5),
    "negative_binomial": NegativeBinomial(3.0, 0.4),
    "affine": Affine(LogNormal(), 1.0, -2.0),
    "mixture": Mixture((Normal(-3.0, 0.1), Normal(3.0, 0.1)), (0.25, 0.75)),
    "time_series": TimeSeries(noise=AutoRegressive(0.5, 0.1)),
    "regimes": TimeSeries(noise=Regimes((0.0, 3.0), (0.1, 1.0), 0.5, 4.0, 0.9, 0.3)),
    "shocks": Shocks(5.0),
    "calendar": Calendar(START, END),
}


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_sample_shape_dtype_and_determinism(name):
    distribution = EXAMPLES[name]
    assert isinstance(distribution, Distribution)
    first = distribution.sample(50, np.random.default_rng(0))
    second = distribution.sample(50, np.random.default_rng(0))
    assert first.shape == (50,)
    assert first.dtype == np.float64
    np.testing.assert_array_equal(first, second)


def test_heavy_tails_skew_counts_and_mirroring():
    rng = np.random.default_rng(0)
    kurtosis = lambda x: float(((x - x.mean()) ** 4).mean() / x.var() ** 2)  # noqa: E731
    normal, laplace, student = (
        d.sample(200_000, rng) for d in (Normal(), Laplace(), StudentT(4.0))
    )
    assert kurtosis(normal) < 3.2 < kurtosis(laplace) < kurtosis(student)
    gamma = Gamma(2.0, 0.5).sample(100_000, rng)
    assert gamma.min() > 0 and abs(gamma.mean() - 1.0) < 0.02 and np.median(gamma) < gamma.mean()
    counts = NegativeBinomial(3.0, 0.4).sample(100_000, rng)
    assert (counts == np.round(counts)).all() and counts.var() > counts.mean() * 1.5
    mirrored = Affine(LogNormal(), 1.0, -2.0).sample(100_000, rng)
    assert mirrored.max() <= 1.0 and np.median(mirrored) > mirrored.mean()
    with pytest.raises(ValueError):
        Affine(Normal(), scale=0.0)


def test_mixture_follows_its_weights():
    values = EXAMPLES["mixture"].sample(20_000, np.random.default_rng(2))
    assert np.mean(values > 0) == pytest.approx(0.75, abs=0.02)


def test_autoregressive_is_persistent():
    values = AutoRegressive(0.9, 1.0).sample(20_000, np.random.default_rng(4))
    assert np.corrcoef(values[:-1], values[1:])[0, 1] == pytest.approx(0.9, abs=0.02)
    for rho, n in ((0.0, 50), (0.5, 7), (0.999, 3000), (1e-6, 1000), (6.4e-323, 50), (0.9, 20_001)):
        expected = np.random.default_rng(4).normal(0.0, 2.0, n)
        for index in range(1, n):
            expected[index] += rho * expected[index - 1]
        actual = AutoRegressive(rho, 2.0).sample(n, np.random.default_rng(4))
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_time_series_is_the_sum_of_its_parts():
    t = np.linspace(0.0, 1.0, 100)
    series = TimeSeries(Trend(2.0, 3.0), Cycle(2.0, 0.5), AutoRegressive(0.0, 0.0))
    expected = Trend(2.0, 3.0).values(t) + Cycle(2.0, 0.5).values(t)
    np.testing.assert_allclose(series.sample(100, np.random.default_rng(0)), expected)


def test_seasonal_cycles_follow_calendar_time_and_holidays_their_days():
    stamps = pd.date_range("1965-01-01", "2001-01-01", freq="7h")
    seconds = ((stamps - pd.Timestamp(0)) / pd.Timedelta(seconds=1)).to_numpy()
    plain = Seasonal((DAY, WEEK), (1.0, 0.5), (0.0, 1.0))
    np.testing.assert_allclose(plain.values(seconds), plain.values(seconds + WEEK), atol=1e-9)
    season = replace(plain, holidays=(0, 358), holiday_scale=3.0)
    values = season.values(seconds)
    holiday = (stamps.dayofyear == 1) | (stamps.dayofyear == 359)
    np.testing.assert_allclose(values - plain.values(seconds), 3.0 * holiday)
    assert values.max() <= season.peak
    with pytest.raises(ValueError, match="one scale"):
        Seasonal((DAY,), (), ())
    with pytest.raises(ValueError, match="finite"):
        Seasonal((np.nan,), (1.0,), (0.0,))
    for holidays in ((366,), (1.5,), (3, 3)):
        with pytest.raises(ValueError, match="days of the year"):
            Seasonal(holidays=holidays, holiday_scale=1.0)
    with pytest.raises(ValueError, match="nonzero"):
        Seasonal(holidays=(3,))
    with pytest.raises(ValueError, match="nonzero"):
        Seasonal(holiday_scale=1.0)
    edge = SeasonEdge("time", season, (1.0, -2.0))
    np.testing.assert_allclose(edge.apply(seconds[:, None]), values[:, None] * [1.0, -2.0])
    with pytest.raises(ValueError, match="one-wide"):
        edge.apply(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="direction"):
        SeasonEdge("time", season, ())


def _arch(x: np.ndarray) -> float:
    return float(np.corrcoef(x[:-1] ** 2, x[1:] ** 2)[0, 1])


def test_a_series_spread_warps_its_level_with_spikes_added_after():
    trend, cycle, noise = Trend(1.0, 1.5), Cycle(2.0, 0.5), AutoRegressive(0.9, 0.5)
    shocks = (Shocks(2.0, 1.0, persistent=True), Shocks(5.0, 3.0))
    plain = TimeSeries(trend, cycle, noise, shocks[:1]).sample(400, np.random.default_rng(3))
    rng = np.random.default_rng(3)
    noise.sample(400, rng)
    shocks[0].sample(400, rng)
    spikes = shocks[1].sample(400, rng)
    z = 1.5 * (plain - plain.mean()) / plain.std()
    warped = plain.mean() + plain.std() * np.expm1(3.5 * np.tanh(z / 3.5)) / 1.5
    series = TimeSeries(trend, cycle, noise, shocks, spread=1.5)
    assert np.allclose(series.sample(400, np.random.default_rng(3)), warped + spikes)
    rising = []
    for seed in range(20):
        for spread in (1.5, -1.5):
            x = TimeSeries(noise=AutoRegressive(0.99, 1.0), spread=spread).sample(
                2000, np.random.default_rng(seed)
            )
            blocks = x.reshape(40, 50)
            rising.append(np.corrcoef(blocks.mean(1), blocks.std(1))[0, 1] * np.sign(spread))
    assert np.median(rising) > 0.5
    for n in (0, 1):
        assert TimeSeries(spread=2.0).sample(n, np.random.default_rng(0)).shape == (n,)
    assert np.isfinite(TimeSeries(spread=1e300).sample(100, np.random.default_rng(0))).all()
    with pytest.raises(ValueError, match="spread"):
        TimeSeries(spread=np.inf)


def test_regimes_revert_to_their_levels_with_their_volatility():
    rng = np.random.default_rng(6)
    regimes = Regimes((-5.0, 0.0, 5.0), (0.1, 0.1, 1.0), 0.5, 20.0)
    switches = [np.count_nonzero(np.diff(regimes.states(10_000, rng))) for _ in range(100)]
    assert np.mean(switches) == pytest.approx(20.0, rel=0.1)
    states = regimes.states(50_000, np.random.default_rng(6))
    values = regimes.sample(50_000, np.random.default_rng(6))
    calm = np.abs(np.diff(values))[(states[1:] == states[:-1]) & (states[1:] == 1)]
    assert np.median(np.abs(values - 5.0 * (states - 1))) < 0.5 and np.median(calm) < 0.2
    flat = Regimes((0.0, 0.0), (1.0, 1.0), 0.0, 0.0).sample(50_000, rng)
    clustered = Regimes((0.0, 0.0), (1.0, 1.0), 0.0, 0.0, 0.95, 0.3).sample(50_000, rng)
    assert abs(_arch(flat)) < 0.03 < 0.1 < _arch(clustered)
    for bad in (
        {"levels": (0.0,), "scales": (1.0,)},
        {"scales": (1.0,)},
        {"scales": (1.0, -1.0)},
        {"scales": (1.0, np.inf)},
        {"switches": np.nan},
        {"rho": 1.0},
        {"vol_rho": 0.9, "vol_scale": 5.0},
    ):
        with pytest.raises(ValueError):
            Regimes(**bad)


def test_shocks_are_sparse_and_steps_persist():
    rng = np.random.default_rng(7)
    spikes = np.stack([Shocks(10.0, 5.0).sample(1000, rng) for _ in range(200)])
    assert np.count_nonzero(spikes) / 200 == pytest.approx(10.0, rel=0.1)
    steps = np.stack([Shocks(3.0, 1.0, persistent=True).sample(1000, rng) for _ in range(200)])
    changes = np.count_nonzero(np.diff(steps, axis=1), axis=1)
    held = np.count_nonzero(steps, axis=1)
    assert np.mean(changes) == pytest.approx(3.0, rel=0.15) and np.mean(held) > 300
    assert np.count_nonzero(Shocks(5000.0).sample(1000, rng)) > 990
    for bad in (-1.0, np.nan):
        with pytest.raises(ValueError):
            Shocks(bad)


def test_calendar_is_sorted_within_range_and_honors_zero_weights():
    weekday = (1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
    hour = tuple(1.0 if 9 <= h < 17 else 0.0 for h in range(24))
    values = Calendar(START, END, weekday, hour).sample(500, np.random.default_rng(5))
    stamps = pd.to_datetime(values, unit="s")
    assert np.all(np.diff(values) >= 0) and len(np.unique(values)) == 500
    assert stamps.min() >= START and stamps.max() <= END
    assert set(stamps.weekday) <= {0, 1, 2, 3, 4}
    assert set(stamps.hour) <= set(range(9, 17))
    early = Calendar(pd.Timestamp("1965-01-01"), pd.Timestamp("1966-01-01"), weekday, hour)
    stamps = pd.to_datetime(early.sample(300, np.random.default_rng(6)), unit="s")
    assert set(stamps.weekday) <= {0, 1, 2, 3, 4} and set(stamps.hour) <= set(range(9, 17))
    monday = Calendar(pd.Timestamp("2024-06-10"), pd.Timestamp("2024-06-11"), weekday, hour)
    assert len(monday.sample(5, np.random.default_rng(0))) == 5
    weekend = Calendar(pd.Timestamp("2024-06-08"), pd.Timestamp("2024-06-09 12:00"), weekday, hour)
    with pytest.raises(ValueError, match="no weight"):
        weekend.sample(5, np.random.default_rng(0))


def test_calendar_cox_process_grows_wanders_and_rounds_times_down():
    hours = (1.0,) * 24
    middle = START.timestamp() + (END.timestamp() - START.timestamp()) / 2
    rising = Calendar(START, END, hour_weights=hours, growth=np.log(3.0))
    values = rising.sample(20000, np.random.default_rng(0))
    assert abs((values >= middle).mean() - (3.0 - np.sqrt(3.0)) / 2.0) < 0.02
    assert START.timestamp() <= values.min() and values.max() <= END.timestamp()
    flat = Calendar(START, END, hour_weights=hours).sample(20000, np.random.default_rng(0))
    assert abs((flat >= middle).mean() - 0.5) < 0.02
    bursty = Calendar(START, END, hour_weights=hours, wander=AutoRegressive(0.95, 0.3))
    dispersion, lag = [], []
    for seed in range(8):
        seconds = bursty.sample(36600, np.random.default_rng(seed)) - START.timestamp()
        daily = np.bincount((seconds // 86400).astype(int))
        dispersion.append(daily.var() / daily.mean())
        lag.append(np.corrcoef(daily[:-1], daily[1:])[0, 1])
    assert np.median(dispersion) > 5.0 and np.median(lag) > 0.5
    noon = pd.Timestamp("2020-01-01 12:00")
    hours_later = Calendar(noon, noon + pd.Timedelta(hours=30), hour_weights=hours, growth=1.0)
    seconds = hours_later.sample(4000, np.random.default_rng(3)) - noon.timestamp()
    assert (
        seconds.max() <= 30 * 3600
        and abs((seconds >= 86400).mean() - 0.25 / (0.25 + np.exp(-1.0))) < 0.03
    )
    days = Calendar(noon, END, resolution=86400.0, growth=1.0).sample(500, np.random.default_rng(2))
    assert ((days - noon.timestamp()) % 86400 == 0).all() and days.min() >= noon.timestamp()
    with pytest.raises(ValueError, match="growth"):
        Calendar(START, END, growth=np.inf)
    with pytest.raises(ValueError, match="resolution"):
        Calendar(START, END, resolution=0.0)
    spring = Seasonal(holidays=tuple(range(183)), holiday_scale=np.log(3.0))
    seasonal = Calendar(START, END, hour_weights=hours, season=spring)
    first = (
        seasonal.sample(20000, np.random.default_rng(4)) < pd.Timestamp("2020-07-02").timestamp()
    )
    assert abs(first.mean() - 0.75) < 0.02


def test_joint_roots_draw_a_node_at_once():
    rng = np.random.default_rng(0)
    points = Ball().sample_rows(20000, 3, rng)
    assert points.shape == (20000, 3) and (np.linalg.norm(points, axis=1) <= 1.0).all()
    assert abs((np.linalg.norm(points, axis=1) < 0.5).mean() - 0.125) < 0.01
    mixing = np.array([[1.0, 0.0], [2.0, 1.0]])
    draws = Correlated(Normal(), mixing).sample_rows(20000, 2, rng)
    np.testing.assert_allclose(np.cov(draws.T), mixing @ mixing.T, atol=0.1)
    with pytest.raises(ValueError, match="dimensions"):
        Correlated(Normal(), mixing).sample_rows(5, 3, rng)
    node = Node(dim=2, noise=Correlated(Normal(), mixing), gains=(1.0, 0.5), scale=4.0)
    noise = node.sample_noise(1000, np.random.default_rng(1))
    np.testing.assert_allclose(node.evaluate({}, noise), 4.0 * noise * np.array([1.0, 0.5]))
    for bad in (
        lambda: Node(dim=2, gains=(1.0,)),
        lambda: Node(dim=1, scale=0.0),
        lambda: Correlated(Normal(), [[1.0]]),
        lambda: Correlated(Normal(), np.array([[np.nan]])),
    ):
        with pytest.raises(ValueError):
            bad()
