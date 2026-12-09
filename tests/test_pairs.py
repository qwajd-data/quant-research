import numpy as np
import pandas as pd
import pytest

from quantlab import pairs as pr


def test_half_life_of_ar1():
    rng = np.random.default_rng(0)
    phi, n = 0.9, 20000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    assert pr.half_life(pd.Series(x)) == pytest.approx(np.log(2) / -np.log(phi), rel=0.05)


def test_screen_finds_cointegrated_pair():
    rng = np.random.default_rng(1)
    n = 750
    x = np.cumsum(rng.normal(0, 0.01, n)) + 4
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 0.01)
    y = 0.5 + 0.8 * x + noise
    z = np.cumsum(rng.normal(0, 0.01, n)) + 4
    px = pd.DataFrame({"X": np.exp(x), "Y": np.exp(y), "Z": np.exp(z)})
    sc = pr.screen(px)
    top = sc.iloc[0]
    assert {top.y, top.x} == {"X", "Y"} and top.passes
    if top.y == "Y":
        assert top.beta == pytest.approx(0.8, abs=0.05)


def test_zscore_state_machine():
    z = pd.Series([0, 2.5, 1.0, 0.3, -2.5, -1.0, 5.0, 0.0])
    pos = pr.zscore_positions(z, entry=2, exit=0.5, stop=4)
    assert pos.tolist() == [0, -1, -1, 0, 1, 1, 0, 0]


def test_trade_pair_positions_lag_one_day():
    idx = pd.bdate_range("2020-01-01", periods=6)
    px = pd.DataFrame({"Y": [100, 100, 90, 99, 100, 100.0], "X": [100.0] * 6}, index=idx)
    t = pr.trade_pair(px, "Y", "X", beta=1.0, const=0.0, mu=0.0, sd=0.03, cost_bps=0)
    # day 3 close: spread cheap -> long; the day-3 return itself is not captured
    assert t.position.iloc[2] == 1 and t.returns.iloc[2] == 0.0
    assert t.returns.iloc[3] == pytest.approx(0.5 * (99 / 90 - 1))
