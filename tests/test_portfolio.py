import numpy as np
import pandas as pd
import pytest

from quantlab import portfolio as pf


@pytest.fixture
def rets():
    rng = np.random.default_rng(0)
    cov = np.array([[0.04, 0.01, 0.0, 0.0], [0.01, 0.09, 0.02, 0.0], [0.0, 0.02, 0.01, 0.0], [0, 0, 0, 0.16]]) / 252
    return pd.DataFrame(rng.multivariate_normal(np.full(4, 3e-4), cov, 1500), columns=list("ABCD"))


def test_ledoit_wolf_shrinkage_and_psd(rets):
    cov, delta = pf.ledoit_wolf_cov(rets)
    assert 0 <= delta <= 1
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_min_variance_beats_equal_weight(rets):
    cov = pf.sample_cov(rets)
    w = pf.min_variance(cov)
    assert w.sum() == pytest.approx(1) and (w >= -1e-12).all()
    eq = np.full(4, 0.25)
    assert w @ cov @ w <= eq @ cov @ eq


def test_risk_parity_equalises_contributions(rets):
    cov, _ = pf.ledoit_wolf_cov(rets)
    w = pf.risk_parity(cov)
    rc = pf.risk_contributions(w, cov)
    assert np.allclose(rc, 0.25, atol=1e-4)


def test_frontier_is_monotone(rets):
    cov = pf.sample_cov(rets)
    mu = np.array([0.05, 0.09, 0.04, 0.12])
    fr = pf.efficient_frontier(mu, cov, 15)
    assert fr["ret"].is_monotonic_increasing
    assert (fr["vol"].diff().dropna() > -1e-6).all()
    w = pf.max_sharpe(mu, cov)
    sr = (w @ mu) / np.sqrt(w @ cov @ w)
    assert sr >= (fr["ret"] / fr["vol"]).max() - 1e-3


def test_oos_backtest_is_causal_and_covers_last_month():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2015-01-01", "2019-12-31")
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(3e-4, 0.01, (len(idx), 3)), axis=0), index=idx, columns=list("XYZ"))
    R, W = pf.oos_backtest(px, lookback_days=252, start="2016-01-01")
    assert R.index[-1] == pd.Timestamp("2019-12-31")
    shocked = px.copy()
    shocked.loc["2018-07-01":] *= 1.5 + rng.random(shocked.loc["2018-07-01":].shape)
    R2, _ = pf.oos_backtest(shocked, lookback_days=252, start="2016-01-01")
    pd.testing.assert_frame_equal(R.loc[:"2018-06-30"], R2.loc[:"2018-06-30"])
