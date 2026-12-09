import numpy as np
import pandas as pd
import pytest

from quantlab import data, fx


def test_quotes_are_usd_per_foreign_unit():
    raw = pd.read_parquet(data.DATA_DIR / "fx_spot_raw.parquet")
    spot = data.fx_spot()
    d = raw["DEXJPUS"].dropna().index[100]
    assert spot.loc[d, "JPY"] == pytest.approx(1 / raw.loc[d, "DEXJPUS"], rel=1e-6)
    assert spot.loc[d, "EUR"] == pytest.approx(raw.loc[d, "DEXUSEU"], rel=1e-6)
    # sanity: a yen is worth about a cent, a pound is worth more than a dollar
    assert spot["JPY"].max() < 0.02 and spot["GBP"].min() > 1.0


def test_excess_return_definition():
    p = fx.monthly_panel()
    t, t1 = p["spot"].index[50], p["spot"].index[51]
    exp = p["spot"].loc[t1, "AUD"] / p["spot"].loc[t, "AUD"] - 1 + p["diff"].loc[t, "AUD"] / 1200
    assert p["xr"].loc[t1, "AUD"] == pytest.approx(exp)


def test_carry_weights_long_high_short_low():
    diff = pd.DataFrame([[5.0, 4, 3, 2, 1, 0, -1]], columns=list("ABCDEFG"))
    w = fx.carry_weights(diff, 3).iloc[0]
    assert w.sum() == pytest.approx(0)
    assert (w[["A", "B", "C"]] == 1 / 3).all() and (w[["E", "F", "G"]] == -1 / 3).all() and w["D"] == 0


def test_carry_has_no_lookahead(monkeypatch):
    base, w = fx.carry()
    cut = pd.Timestamp("2015-06-30")
    p = fx.monthly_panel()
    shocked = p["diff"].copy()
    shocked.loc[shocked.index > cut] = np.random.default_rng(0).normal(0, 5, shocked.loc[shocked.index > cut].shape)
    w2 = fx.carry_weights(shocked)
    pd.testing.assert_frame_equal(w.loc[:cut], w2.loc[:cut])


def test_strategies_cover_2008_and_report():
    c, _ = fx.carry()
    t, _ = fx.tsmom()
    assert c.index[0] < pd.Timestamp("2000-01-01") and c.loc["2008"].size == 12
    cs = fx.crash_stats(c)
    assert cs["Crisis MaxDD"] < 0
    rep = fx.split_report(fx.combined(c, t))
    assert set(rep) == {"In-sample", "Out-of-sample", "Full"}
    hl = fx.ppp_half_lives(fx.real_exchange_rate())
    assert (hl["half_life_years"] > 0.5).all()
