import numpy as np
import pandas as pd
import pytest

from quantlab import volatility as v


def _garch_series(n=1600, seed=0):
    rng = np.random.default_rng(seed)
    w, a, b = 0.05, 0.08, 0.9
    s2, out = w / (1 - a - b), []
    for _ in range(n):
        e = np.sqrt(s2) * rng.standard_normal()
        out.append(e)
        s2 = w + a * e**2 + b * s2
    return pd.Series(out, index=pd.bdate_range("2010-01-01", periods=n))


def test_kupiec_zero_when_rate_matches():
    lr, p = v.kupiec_pof(1000, 10, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-10) and p == pytest.approx(1.0)
    lr2, p2 = v.kupiec_pof(1000, 30, 0.01)
    assert lr2 > 3.84 and p2 < 0.05


def test_garch_recovers_persistence():
    res = v.fit(_garch_series(4000), "GARCH(1,1)", dist="normal")
    assert res.params["alpha[1]"] + res.params["beta[1]"] == pytest.approx(0.98, abs=0.03)


def test_rolling_forecast_is_ex_ante():
    r = _garch_series()
    fc = v.rolling_forecast(r, window=1000, refit_every=200, dist="normal")
    shocked = r.copy()
    cut = fc.index[300]
    shocked[shocked.index >= cut] *= 5
    fc2 = v.rolling_forecast(shocked, window=1000, refit_every=200, dist="normal")
    # forecast for day `cut` uses data up to the previous day only
    assert fc.loc[:cut, "sigma"].equals(fc2.loc[:cut, "sigma"])
    assert not fc.loc[cut:, "sigma"].iloc[1:].equals(fc2.loc[cut:, "sigma"].iloc[1:])


def test_var_es_normal_values():
    fc = pd.DataFrame({"mu": [0.0], "sigma": [1.0], "nu": [np.inf]})
    ve = v.var_es(fc, 0.01)
    assert ve["VaR"].iloc[0] == pytest.approx(2.3263, abs=1e-4)
    assert ve["ES"].iloc[0] == pytest.approx(2.6652, abs=1e-4)
    # Student-t ES exceeds VaR and both are scale-consistent
    t = v.var_es(pd.DataFrame({"mu": [0.0], "sigma": [2.0], "nu": [5.0]}), 0.01)
    assert t["ES"].iloc[0] > t["VaR"].iloc[0] > 0
