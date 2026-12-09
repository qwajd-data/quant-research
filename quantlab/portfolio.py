"""Portfolio construction: Ledoit-Wolf mean-variance, min-variance, risk parity.

All optimisers are long-only and fully invested. The out-of-sample study
re-estimates every input at each month end from a trailing window of daily
returns that ends on that date, then holds the weights for the next month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def sample_cov(returns: pd.DataFrame) -> np.ndarray:
    """Annualised sample covariance."""
    return returns.cov().to_numpy() * TRADING_DAYS


def ledoit_wolf_cov(returns: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Annualised Ledoit-Wolf shrunk covariance and the shrinkage intensity."""
    lw = LedoitWolf().fit(returns.to_numpy())
    return lw.covariance_ * TRADING_DAYS, float(lw.shrinkage_)


def _solve(obj, n: int, bounds: tuple[float, float] = (0.0, 1.0), extra=()) -> np.ndarray:
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra]
    res = minimize(obj, np.full(n, 1.0 / n), method="SLSQP", bounds=[bounds] * n,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def min_variance(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Long-only global minimum-variance weights."""
    return _solve(lambda w: w @ cov @ w, len(cov), (0.0, max_weight))


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0, max_weight: float = 1.0) -> np.ndarray:
    """Long-only tangency (max Sharpe) portfolio."""
    def neg_sr(w: np.ndarray) -> float:
        return -(w @ mu - rf) / np.sqrt(w @ cov @ w + 1e-16)
    return _solve(neg_sr, len(cov), (0.0, max_weight))


def target_return(mu: np.ndarray, cov: np.ndarray, target: float) -> np.ndarray:
    """Minimum variance subject to expected return == target (long-only)."""
    cons = ({"type": "eq", "fun": lambda w: w @ mu - target},)
    return _solve(lambda w: w @ cov @ w, len(cov), extra=cons)


def risk_parity(cov: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Equal-risk-contribution weights (Spinu 2013 convex formulation)."""
    n = len(cov)
    b = np.full(n, 1.0 / n)

    def obj(x: np.ndarray) -> float:
        return 0.5 * x @ cov @ x - b @ np.log(x)

    def grad(x: np.ndarray) -> np.ndarray:
        return cov @ x - b / x

    x0 = 1.0 / np.sqrt(np.diag(cov))
    res = minimize(obj, x0, jac=grad, method="L-BFGS-B", bounds=[(1e-10, None)] * n,
                   options={"gtol": tol, "maxiter": 2000})
    return res.x / res.x.sum()


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Fraction of portfolio variance contributed by each asset (sums to 1)."""
    port_var = w @ cov @ w
    return w * (cov @ w) / port_var


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, points: int = 30) -> pd.DataFrame:
    """Long-only frontier from the min-variance return to the max asset return."""
    w_mv = min_variance(cov)
    lo, hi = float(w_mv @ mu), float(mu.max())
    rows = []
    for t in np.linspace(lo, hi * 0.999, points):
        w = target_return(mu, cov, t)
        rows.append({"ret": float(w @ mu), "vol": float(np.sqrt(w @ cov @ w))})
    return pd.DataFrame(rows)


STRATEGIES = ["Equal weight", "Min-var (sample)", "Min-var (Ledoit-Wolf)", "Max-Sharpe (sample)",
              "Max-Sharpe (Ledoit-Wolf)", "Risk parity (LW)"]


def oos_backtest(daily_prices: pd.DataFrame, lookback_days: int = 756, max_weight: float = 0.35,
                 cost_bps: float = 5.0, start: str = "2008-01-01") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Monthly-rebalanced out-of-sample comparison of the optimisers.

    At each month end *t* the trailing ``lookback_days`` daily returns ending
    at *t* estimate mu and Sigma; weights are held over month *t+1*. Expected
    returns for max-Sharpe use the trailing mean (deliberately naive; this is
    where estimation error hurts). Returns monthly net returns and weights.
    """
    rets = daily_prices.pct_change(fill_method=None).dropna()
    monthly = daily_prices.resample("ME").last().pct_change(fill_method=None)
    ends = rets.resample("ME").last().index
    ends = ends[(ends >= pd.Timestamp(start) - pd.offsets.MonthEnd(1)) & (ends < monthly.index[-1])]
    weights: dict[str, dict[pd.Timestamp, np.ndarray]] = {s: {} for s in STRATEGIES}
    n = rets.shape[1]
    for t in ends:
        win = rets.loc[:t].iloc[-lookback_days:]
        if len(win) < lookback_days:
            continue
        s_cov = sample_cov(win)
        lw_cov, _ = ledoit_wolf_cov(win)
        mu = win.mean().to_numpy() * TRADING_DAYS
        weights["Equal weight"][t] = np.full(n, 1.0 / n)
        weights["Min-var (sample)"][t] = min_variance(s_cov, max_weight)
        weights["Min-var (Ledoit-Wolf)"][t] = min_variance(lw_cov, max_weight)
        weights["Max-Sharpe (sample)"][t] = max_sharpe(mu, s_cov, 0.0, max_weight)
        weights["Max-Sharpe (Ledoit-Wolf)"][t] = max_sharpe(mu, lw_cov, 0.0, max_weight)
        weights["Risk parity (LW)"][t] = risk_parity(lw_cov)
    out, wdfs = {}, {}
    for s, wd in weights.items():
        w = pd.DataFrame(wd, index=daily_prices.columns).T
        held = w.reindex(monthly.index).shift(1).dropna(how="all")  # w_t earns month t+1
        gross = (held * monthly.reindex(held.index)).sum(axis=1)
        turn = (0.5 * w.diff().abs().sum(axis=1)).reindex(monthly.index).shift(1).reindex(held.index).fillna(0.0)
        out[s] = gross - turn * cost_bps / 1e4
        wdfs[s] = w
    return pd.DataFrame(out), wdfs
