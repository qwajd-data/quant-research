import numpy as np
import pandas as pd
import pytest

from quantlab import data, momentum as mom


def _toy_prices(n_months=60, n_assets=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-31", periods=n_months, freq="ME")
    rets = rng.normal(0.005, 0.05, (n_months, n_assets))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=list("ABCDEF")[:n_assets])


def test_signal_is_12_minus_1():
    p = _toy_prices()
    s = mom.momentum_signal(p, 12, 1)
    t = 30
    assert s.iloc[t, 0] == pytest.approx(p.iloc[t - 1, 0] / p.iloc[t - 12, 0] - 1)


def test_no_lookahead_perturbing_future_does_not_change_past():
    p = _toy_prices()
    cut = p.index[40]
    base = mom.backtest(p, 12, 1, 2, cost_bps=10)
    shocked = p.copy()
    shocked.loc[shocked.index > cut] *= np.random.default_rng(1).uniform(0.3, 3.0, shocked.loc[shocked.index > cut].shape)
    alt = mom.backtest(shocked, 12, 1, 2, cost_bps=10)
    pd.testing.assert_frame_equal(base.weights.loc[:cut], alt.weights.loc[:cut])
    pd.testing.assert_series_equal(base.returns.loc[:cut], alt.returns.loc[:cut])


def test_weights_at_t_earn_return_of_t_plus_1():
    p = _toy_prices()
    res = mom.backtest(p, 6, 1, 2, cost_bps=0)
    rets = p.pct_change()
    t = res.weights.index[10]
    nxt = p.index[p.index.get_loc(t) + 1]
    expected = float((res.weights.loc[t] * rets.loc[nxt]).sum())
    assert res.returns.loc[nxt] == pytest.approx(expected)


def test_costs_reduce_returns_by_turnover():
    p = _toy_prices()
    g = mom.backtest(p, 6, 1, 2, cost_bps=0).returns
    n = mom.backtest(p, 6, 1, 2, cost_bps=50)
    diff = (g - n.returns).dropna()
    assert (diff >= -1e-15).all()
    assert diff.sum() == pytest.approx((n.turnover.shift(1).reindex(diff.index) * 50 / 1e4).sum())


def test_walk_forward_only_uses_past(monkeypatch):
    p = data.month_end(data.etf_prices()).loc[:"2016-12-31"]
    rf = data.risk_free_monthly()
    oos1, ch1 = mom.walk_forward(p, rf, first_test_year=2012)
    oos2, ch2 = mom.walk_forward(p.loc[:"2014-12-31"], rf, first_test_year=2012)
    # choices for 2012-2014 cannot depend on data from 2015 onward
    pd.testing.assert_frame_equal(ch1.loc[2012:2014, ["lookback", "skip", "top_n"]],
                                  ch2.loc[2012:2014, ["lookback", "skip", "top_n"]])
    assert oos1.index.min() >= pd.Timestamp("2012-01-01")
