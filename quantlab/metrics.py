"""Performance metrics for periodic (daily or monthly) simple-return series."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _clean(r: pd.Series) -> pd.Series:
    return pd.Series(r, dtype=float).dropna()


def cagr(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Compound annual growth rate of a simple-return series."""
    r = _clean(returns)
    if r.empty:
        return float("nan")
    growth = float((1.0 + r).prod())
    years = len(r) / periods_per_year
    return growth ** (1.0 / years) - 1.0 if growth > 0 else -1.0


def ann_vol(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Annualised standard deviation."""
    return float(_clean(returns).std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, rf: pd.Series | float = 0.0, periods_per_year: int = 12) -> float:
    """Annualised Sharpe ratio of returns in excess of ``rf`` (per-period rate)."""
    ex = _clean(pd.Series(returns) - rf)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else float("nan")


def sortino(returns: pd.Series, rf: pd.Series | float = 0.0, periods_per_year: int = 12) -> float:
    """Annualised Sortino ratio (downside deviation of excess returns, target 0)."""
    ex = _clean(pd.Series(returns) - rf)
    downside = np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2))
    return float(ex.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else float("nan")


def equity_curve(returns: pd.Series, start: float = 1.0) -> pd.Series:
    """Cumulative wealth from simple returns."""
    return start * (1.0 + _clean(returns)).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Drawdown series (<= 0) from the running peak of the equity curve."""
    eq = equity_curve(returns)
    peak = np.maximum(eq.cummax(), 1.0)
    return eq / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Most negative drawdown (e.g. -0.35 for a 35% peak-to-trough loss)."""
    dd = drawdown(returns)
    return float(dd.min()) if not dd.empty else float("nan")


def annual_turnover(weights: pd.DataFrame, periods_per_year: int = 12) -> float:
    """Average one-way turnover per year: 0.5 * sum |w_t - w_{t-1}| * periods."""
    w = weights.fillna(0.0)
    per_period = 0.5 * w.diff().abs().sum(axis=1).iloc[1:]
    return float(per_period.mean() * periods_per_year)


@dataclass
class AlphaBeta:
    """Result of a CAPM-style regression with Newey-West (HAC) errors."""

    alpha_ann: float
    alpha_t: float
    beta: float
    beta_t: float
    r2: float
    n: int
    lags: int


def alpha_beta(strategy_excess: pd.Series, bench_excess: pd.Series,
               periods_per_year: int = 12, lags: int | None = None) -> AlphaBeta:
    """OLS of strategy excess returns on benchmark excess returns, HAC t-stats.

    ``lags`` defaults to the Newey-West (1994) rule floor(4 (n/100)^(2/9)).
    """
    df = pd.concat([strategy_excess, bench_excess], axis=1).dropna()
    y, x = df.iloc[:, 0], sm.add_constant(df.iloc[:, 1])
    n = len(df)
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return AlphaBeta(
        alpha_ann=float(res.params.iloc[0] * periods_per_year), alpha_t=float(res.tvalues.iloc[0]),
        beta=float(res.params.iloc[1]), beta_t=float(res.tvalues.iloc[1]),
        r2=float(res.rsquared), n=n, lags=lags,
    )


def summary(returns: pd.Series, rf: pd.Series | float = 0.0, periods_per_year: int = 12) -> dict[str, float]:
    """Standard stats dictionary used by every module's results table."""
    r = _clean(returns)
    return {
        "CAGR": cagr(r, periods_per_year),
        "Vol": ann_vol(r, periods_per_year),
        "Sharpe": sharpe(r, rf, periods_per_year),
        "Sortino": sortino(r, rf, periods_per_year),
        "MaxDD": max_drawdown(r),
        "Skew": float(r.skew()),
        "Months" if periods_per_year == 12 else "Periods": float(len(r)),
    }


def fmt_table(stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Turn {name: summary-dict} into a DataFrame (rows = strategies)."""
    return pd.DataFrame(stats).T
