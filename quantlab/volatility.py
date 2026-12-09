"""Volatility forecasting with GARCH(1,1) / GJR-GARCH and VaR/ES backtests.

Forecasts are strictly one-step-ahead: parameters are re-estimated every
``refit_every`` days on a trailing window that ends *before* the forecast
dates, and between refits the conditional variance is filtered forward with
fixed parameters. ``arch``'s conditional volatility at day *t* depends only on
returns up to *t-1*, so ``sigma_t`` is a genuine ex-ante forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

MODELS = {"GARCH(1,1)": dict(p=1, o=0, q=1), "GJR-GARCH(1,1)": dict(p=1, o=1, q=1)}


def fit(returns_pct: pd.Series, model: str = "GARCH(1,1)", dist: str = "t"):
    """Fit one model on percentage returns; returns the arch result object."""
    am = arch_model(returns_pct, mean="Constant", vol="GARCH", dist=dist, **MODELS[model])
    return am.fit(disp="off", show_warning=False)


def rolling_forecast(returns_pct: pd.Series, model: str = "GARCH(1,1)", window: int = 1500,
                     refit_every: int = 63, dist: str = "t") -> pd.DataFrame:
    """Ex-ante one-day forecasts: columns mu, sigma, nu (percent units)."""
    r = returns_pct.dropna()
    out = []
    for start in range(window, len(r), refit_every):
        train = r.iloc[start - window:start]
        res = fit(train, model, dist)
        end = min(start + refit_every, len(r))
        seg = r.iloc[start - window:end]
        am = arch_model(seg, mean="Constant", vol="GARCH", dist=dist, **MODELS[model])
        fixed = am.fix(res.params.to_numpy())
        sig = fixed.conditional_volatility.iloc[window:]
        nu = float(res.params.get("nu", np.inf))
        out.append(pd.DataFrame({"mu": float(res.params["mu"]), "sigma": sig, "nu": nu}))
    return pd.concat(out)


def ewma_sigma(returns_pct: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA one-step-ahead volatility (uses returns up to t-1)."""
    r2 = returns_pct.pow(2)
    var = r2.ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    return np.sqrt(var).rename("sigma")


def _std_t_quantile(alpha: float, nu: float) -> float:
    if not np.isfinite(nu):
        return float(stats.norm.ppf(alpha))
    return float(stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu))


def _std_t_es(alpha: float, nu: float) -> float:
    """Expected shortfall (positive number) of a unit-variance distribution."""
    if not np.isfinite(nu):
        return float(stats.norm.pdf(stats.norm.ppf(alpha)) / alpha)
    x = stats.t.ppf(alpha, nu)
    es = stats.t.pdf(x, nu) / alpha * (nu + x**2) / (nu - 1)
    return float(es * np.sqrt((nu - 2) / nu))


def var_es(fc: pd.DataFrame, alpha: float = 0.01) -> pd.DataFrame:
    """Per-day VaR and ES as positive loss numbers (percent)."""
    q = np.array([_std_t_quantile(alpha, n) for n in fc["nu"]])
    e = np.array([_std_t_es(alpha, n) for n in fc["nu"]])
    return pd.DataFrame({"VaR": -(fc["mu"] + fc["sigma"] * q), "ES": -fc["mu"] + fc["sigma"] * e}, index=fc.index)


def kupiec_pof(n_obs: int, n_exc: int, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures LR statistic and chi2(1) p-value."""
    x, n, p = n_exc, n_obs, alpha
    phat = x / n
    def ll(prob: float) -> float:
        if prob in (0.0, 1.0):
            return 0.0 if (x == 0 and prob == 0.0) or (x == n and prob == 1.0) else -np.inf
        return (n - x) * np.log(1 - prob) + x * np.log(prob)
    lr = -2.0 * (ll(p) - ll(phat))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen_ind(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) independence LR test for clustering of exceedances."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    pi0 = n01 / max(n00 + n01, 1); pi1 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / max(len(a), 1)
    def lg(p: float, k: int) -> float:
        return k * np.log(p) if p > 0 and k > 0 else 0.0
    l0 = lg(1 - pi, n00 + n10) + lg(pi, n01 + n11)
    l1 = lg(1 - pi0, n00) + lg(pi0, n01) + lg(1 - pi1, n10) + lg(pi1, n11)
    lr = max(-2 * (l0 - l1), 0.0)
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


@dataclass
class Backtest:
    """VaR/ES backtest summary for one model and confidence level."""

    alpha: float
    n: int
    exceedances: int
    rate: float
    kupiec_lr: float
    kupiec_p: float
    ind_lr: float
    ind_p: float
    es_ratio: float      # mean realised loss / mean predicted ES on exceedance days (~1 is good)
    es_t_p: float        # McNeil-Frey style one-sided t-test p-value (H0: ES adequate)


def backtest_var(returns_pct: pd.Series, fc: pd.DataFrame, alpha: float = 0.01) -> Backtest:
    """Exceedance counts, Kupiec POF, Christoffersen independence and an ES check."""
    ve = var_es(fc, alpha)
    loss = -returns_pct.reindex(ve.index)
    hits = (loss > ve["VaR"]).to_numpy()
    n, x = len(hits), int(hits.sum())
    lr, p = kupiec_pof(n, x, alpha)
    ilr, ip = christoffersen_ind(hits)
    if x > 1:
        resid = ((loss[hits] - ve["ES"][hits]) / fc["sigma"].reindex(ve.index)[hits]).to_numpy()
        tstat = resid.mean() / (resid.std(ddof=1) / np.sqrt(x))
        es_p = float(1 - stats.t.cdf(tstat, x - 1))
        ratio = float(loss[hits].mean() / ve["ES"][hits].mean())
    else:
        es_p, ratio = float("nan"), float("nan")
    return Backtest(alpha, n, x, x / n, lr, p, ilr, ip, ratio, es_p)


def forecast_losses(returns_pct: pd.Series, sigma: pd.Series, horizon: int = 21) -> dict[str, float]:
    """QLIKE (log h + r^2/h, lower is better) and MSE (vs squared return) plus correlation with forward realised vol."""
    df = pd.concat([returns_pct.rename("r"), sigma.rename("s")], axis=1).dropna()
    r2, h = df["r"] ** 2, df["s"] ** 2
    qlike = float((np.log(h) + r2 / h).mean())  # Patton (2011) QLIKE, robust to r=0
    fwd = realized_vol(returns_pct, horizon, forward=True).reindex(df.index)
    ann = df["s"] * np.sqrt(252)
    ok = fwd.notna()
    return {"QLIKE": qlike, "MSE(var)": float(((r2 - h) ** 2).mean()),
            "Corr(fwd 21d RV)": float(np.corrcoef(ann[ok], fwd[ok])[0, 1]),
            "RMSE(fwd 21d RV, ann %)": float(np.sqrt(((ann[ok] - fwd[ok]) ** 2).mean()))}


def realized_vol(returns_pct: pd.Series, window: int = 21, forward: bool = False) -> pd.Series:
    """Annualised realised vol (percent). ``forward=True`` uses days t..t+window-1."""
    rv = returns_pct.pow(2).rolling(window).mean().pow(0.5) * np.sqrt(252)
    return rv.shift(-(window - 1)) if forward else rv
