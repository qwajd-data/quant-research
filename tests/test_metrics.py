import numpy as np
import pandas as pd
import pytest

from quantlab import metrics as m


def test_cagr_constant_return():
    r = pd.Series([0.01] * 24)
    assert m.cagr(r, 12) == pytest.approx(1.01**12 - 1)


def test_vol_and_sharpe_known_series():
    r = pd.Series([0.02, 0.0] * 30)            # mean 1%, sd = 0.01*sqrt(60/59)
    sd = np.std(r, ddof=1)
    assert m.ann_vol(r, 12) == pytest.approx(sd * np.sqrt(12))
    assert m.sharpe(r, 0.0, 12) == pytest.approx(0.01 / sd * np.sqrt(12))
    assert m.sharpe(r, 0.01, 12) == pytest.approx(0.0, abs=1e-12)


def test_sortino_uses_downside_only():
    r = pd.Series([0.03, -0.01, 0.03, -0.01])
    downside = np.sqrt(np.mean(np.array([0, -0.01, 0, -0.01]) ** 2))
    assert m.sortino(r, 0.0, 12) == pytest.approx(0.01 / downside * np.sqrt(12))


def test_max_drawdown_known_path():
    # wealth: 1.1, 0.55, 0.66 -> trough 0.55 vs peak 1.1 = -50%
    assert m.max_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(-0.5)
    assert m.max_drawdown(pd.Series([0.01, 0.02])) == 0.0
    # first-period loss counts from initial capital 1.0
    assert m.max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)


def test_turnover():
    w = pd.DataFrame({"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 1.0]})
    # one full switch over two periods -> 0.5 per period on average * 12
    assert m.annual_turnover(w, 12) == pytest.approx(6.0)


def test_alpha_beta_recovers_parameters():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.005, 0.04, 600))
    y = 0.002 + 1.5 * x + pd.Series(rng.normal(0, 0.005, 600))
    ab = m.alpha_beta(y, x)
    assert ab.beta == pytest.approx(1.5, abs=0.02)
    assert ab.alpha_ann == pytest.approx(0.024, abs=0.006)
    assert ab.alpha_t > 5 and ab.lags == int(np.floor(4 * (600 / 100) ** (2 / 9)))
