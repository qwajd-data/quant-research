"""G10 FX research: carry, time-series momentum, PPP mean reversion.

Conventions
-----------
* Spot ``S`` is **USD per one unit of foreign currency** for all nine
  currencies (EUR, JPY, GBP, CHF, CAD, AUD, NZD, NOK, SEK); see
  :mod:`quantlab.data`. A long position is long the foreign currency vs USD.
* Monthly excess return of a long foreign position from end of month *t* to
  *t+1* (USD investor, funded at the USD rate):

      xr_{t+1} = S_{t+1}/S_t - 1 + (i^f_t - i^{US}_t)/1200

  i.e. spot change plus the interest differential known at *t* (the forward
  discount under covered interest parity). Rates are OECD 3-month interbank
  monthly averages, treated as known at the end of their own month.
* All signals are dated *t* and earn the return of *t+1* (``shift(1)``).
* CPI used for PPP is lagged two months to respect publication delays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, metrics

IS_END = "2012-12-31"   # in-sample 1999-2012, out-of-sample 2013 onward


def monthly_panel() -> dict[str, pd.DataFrame]:
    """Month-end spot, rate differential (% p.a.) and excess returns."""
    spot = data.fx_spot().resample("ME").last()
    rates = data.fx_rates().reindex(spot.index).ffill()
    diff = rates[data.G10].sub(rates["USD"], axis=0)
    spot_ret = spot.pct_change(fill_method=None)
    xr = spot_ret + diff.shift(1) / 1200.0
    return {"spot": spot, "diff": diff, "spot_ret": spot_ret, "xr": xr}


def _apply(weights: pd.DataFrame, xr: pd.DataFrame, cost_bps: float) -> tuple[pd.Series, pd.Series]:
    """Net monthly returns from weights dated t applied to returns of t+1."""
    w = weights.fillna(0.0)
    gross = (w.shift(1) * xr.reindex(w.index)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    net = gross - turnover.shift(1).fillna(0.0) * cost_bps / 1e4
    return net.iloc[1:], turnover


def carry_weights(diff: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Long the ``n`` highest-yielding, short the ``n`` lowest, 1/n each side."""
    ranks = diff.rank(axis=1, ascending=False, method="first")
    count = diff.notna().sum(axis=1)
    long_ = (ranks <= n).astype(float)
    short = ranks.gt(count - n, axis=0) & diff.notna()
    w = (long_ - short.astype(float)) / n
    w[count < 2 * n] = np.nan
    return w.dropna(how="all")


def carry(n: int = 3, cost_bps: float = 3.0) -> tuple[pd.Series, pd.DataFrame]:
    """Dollar-neutral G10 carry trade, rebalanced monthly."""
    p = monthly_panel()
    w = carry_weights(p["diff"], n)
    net, _ = _apply(w, p["xr"], cost_bps)
    return net.rename("Carry"), w


def ex_ante_vol(target_index: pd.DatetimeIndex, com: int = 60) -> pd.DataFrame:
    """Annualised EWMA vol of daily spot log returns, sampled at each month end."""
    lr = np.log(data.fx_spot()).diff()
    vol = np.sqrt((lr**2).ewm(com=com, min_periods=120).mean() * 252)
    return vol.resample("ME").last().reindex(target_index)


def tsmom(lookback: int = 12, target_vol: float = 0.10, max_lev: float = 3.0,
          cost_bps: float = 3.0) -> tuple[pd.Series, pd.DataFrame]:
    """Volatility-scaled time-series momentum (trend) on each currency.

    Signal: sign of the cumulative excess return over the past ``lookback``
    months. Each currency is scaled to ``target_vol`` using ex-ante EWMA vol
    and the portfolio averages the currencies.
    """
    p = monthly_panel()
    xr = p["xr"]
    past = (1 + xr).rolling(lookback).apply(np.prod, raw=True) - 1
    sig = np.sign(past)
    vol = ex_ante_vol(xr.index)
    lev = (target_vol / vol).clip(upper=max_lev)
    n_avail = sig.notna().sum(axis=1).replace(0, np.nan)
    w = (sig * lev).div(n_avail, axis=0).dropna(how="all")
    net, _ = _apply(w, xr, cost_bps)
    return net.rename("FX trend"), w


def real_exchange_rate(cpi_lag: int = 2) -> pd.DataFrame:
    """log real exchange rate q = log(S * P_f / P_US), CPI lagged ``cpi_lag`` months.

    Higher q = foreign currency is expensive in real terms vs its history.
    Only defined while both CPIs are available (JPY CPI ends 2021-06).
    """
    spot = data.fx_spot().resample("ME").last()
    cpi = data.fx_cpi().shift(cpi_lag).reindex(spot.index)
    q = np.log(spot) + np.log(cpi[data.G10]).sub(np.log(cpi["USD"]), axis=0)
    return q


def ppp_half_lives(q: pd.DataFrame) -> pd.DataFrame:
    """AR(1) half-life (years) of each real exchange rate, full available sample."""
    from .pairs import half_life
    rows = []
    for c in q:
        s = q[c].dropna()
        hl = half_life(s) / 12.0
        rows.append({"currency": c, "start": s.index[0].date(), "end": s.index[-1].date(),
                     "half_life_years": hl})
    return pd.DataFrame(rows).set_index("currency")


def ppp_reversion(window: int = 60, cap: float = 2.0, cost_bps: float = 3.0) -> tuple[pd.Series, pd.DataFrame]:
    """Short currencies that are rich vs their trailing-``window`` real-rate mean.

    z_t = (q_t - mean_{t-window+1..t}) / std(...); weight = -clip(z, +/-cap)/cap
    averaged across currencies (all inputs known at t).
    """
    p = monthly_panel()
    q = real_exchange_rate()
    z = (q - q.rolling(window).mean()) / q.rolling(window).std()
    raw = -z.clip(-cap, cap) / cap
    n_avail = raw.notna().sum(axis=1).replace(0, np.nan)
    w = raw.div(n_avail, axis=0).dropna(how="all")
    net, _ = _apply(w, p["xr"], cost_bps)
    return net.rename("PPP reversion"), w


def vol_scale(r: pd.Series, target: float = 0.10, window: int = 36, max_lev: float = 3.0) -> pd.Series:
    """Scale a monthly strategy to ``target`` vol using trailing (causal) realised vol."""
    vol = r.rolling(window, min_periods=24).std().shift(1) * np.sqrt(12)
    return (r * (target / vol).clip(upper=max_lev)).dropna()


def combined(carry_r: pd.Series, trend_r: pd.Series) -> pd.Series:
    """50/50 blend of vol-scaled carry and vol-scaled trend."""
    df = pd.concat([vol_scale(carry_r), vol_scale(trend_r)], axis=1).dropna()
    return df.mean(axis=1).rename("Carry + Trend")


def crash_stats(r: pd.Series, start: str = "2008-01-01", end: str = "2009-06-30") -> dict[str, float]:
    """Peak-to-trough drawdown and worst month inside a crisis window."""
    w = r.loc[start:end]
    return {"Crisis MaxDD": metrics.max_drawdown(w), "Worst month": float(w.min()),
            "Worst month date": str(w.idxmin().date())}


def split_report(r: pd.Series, is_end: str = IS_END) -> dict[str, dict[str, float]]:
    """Summary stats in-sample, out-of-sample and full."""
    cut = pd.Timestamp(is_end)
    return {"In-sample": metrics.summary(r[r.index <= cut]), "Out-of-sample": metrics.summary(r[r.index > cut]),
            "Full": metrics.summary(r)}
