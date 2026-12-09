"""Pairs trading: Engle-Granger screening and a z-score spread strategy.

Walk-forward design (no look-ahead): for each block, pairs are screened and
hedge ratios, spread mean/std and half-life are estimated on a *formation*
window; the rules are then traded, frozen, on the following *trading* window.
Positions decided on day *t*'s close earn day *t+1*'s return.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def hedge_ratio(log_y: pd.Series, log_x: pd.Series) -> tuple[float, float]:
    """OLS of log_y on log_x: returns (intercept, beta)."""
    res = sm.OLS(log_y.to_numpy(), sm.add_constant(log_x.to_numpy())).fit()
    return float(res.params[0]), float(res.params[1])


def half_life(spread: pd.Series) -> float:
    """OU half-life in periods from the AR(1) regression d s_t = a + b s_{t-1}.

    The OU mean-reversion speed is kappa = -ln(1+b); half-life = ln 2 / kappa.
    Returns inf if the spread is not mean-reverting (b >= 0).
    """
    s = spread.dropna()
    ds, lag = s.diff().iloc[1:], s.shift(1).iloc[1:]
    b = float(sm.OLS(ds.to_numpy(), sm.add_constant(lag.to_numpy())).fit().params[1])
    if b >= 0 or b <= -1:
        return float("inf") if b >= 0 else 0.0
    return float(np.log(2) / -np.log(1 + b))


#: Economically linked candidate pairs (same industry / same driver). Restricting
#: the search to these limits data-mining versus testing all 231 combinations.
CANDIDATE_PAIRS: list[tuple[str, str]] = [
    ("XOM", "CVX"), ("XOM", "COP"), ("CVX", "COP"), ("KO", "PEP"), ("HD", "LOW"), ("V", "MA"),
    ("JPM", "BAC"), ("JPM", "WFC"), ("BAC", "WFC"), ("GS", "MS"), ("UPS", "FDX"), ("GLD", "GDX"),
    ("EWA", "EWC"), ("MCD", "YUM"),
]


def screen(prices: pd.DataFrame, max_p: float = 0.05, max_half_life: float = 60.0,
           min_half_life: float = 1.0, candidates: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Engle-Granger test on every pair of log prices in ``prices``.

    Both orderings' p-values are computed and the smaller kept; pairs with
    p <= ``max_p`` and a half-life inside the bounds are returned, best first.
    """
    lp = np.log(prices.dropna(axis=1))
    rows = []
    combos = candidates if candidates is not None else list(itertools.combinations(lp.columns, 2))
    for a, b in combos:
        if a not in lp or b not in lp:
            continue
        p_ab = coint(lp[a], lp[b], trend="c")[1]
        p_ba = coint(lp[b], lp[a], trend="c")[1]
        y, x, p = (a, b, p_ab) if p_ab <= p_ba else (b, a, p_ba)
        c, beta = hedge_ratio(lp[y], lp[x])
        hl = half_life(lp[y] - beta * lp[x] - c)
        rows.append({"y": y, "x": x, "pvalue": float(p), "beta": beta, "const": c, "half_life": hl})
    df = pd.DataFrame(rows).sort_values("pvalue")
    df["passes"] = (df["pvalue"] <= max_p) & df["half_life"].between(min_half_life, max_half_life) & (df["beta"] > 0)
    return df.reset_index(drop=True)


def zscore_positions(z: pd.Series, entry: float = 2.0, exit: float = 0.5, stop: float = 4.0) -> pd.Series:
    """State machine: +1 long spread when z<-entry, -1 short when z>entry,
    flat when |z|<exit or |z|>stop. Uses only z up to each date."""
    pos = np.zeros(len(z))
    state = 0
    for i, v in enumerate(z.to_numpy()):
        if np.isnan(v):
            state = 0
        elif state == 0:
            if v > entry and v < stop:
                state = -1
            elif v < -entry and v > -stop:
                state = 1
        elif abs(v) < exit or abs(v) > stop or (state == 1 and v > 0) or (state == -1 and v < 0):
            state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index)


@dataclass
class PairTrade:
    """Daily output of trading one pair over one window."""

    returns: pd.Series
    z: pd.Series
    position: pd.Series


def trade_pair(prices: pd.DataFrame, y: str, x: str, beta: float, const: float, mu: float, sd: float,
               entry: float = 2.0, exit: float = 0.5, stop: float = 4.0, cost_bps: float = 5.0) -> PairTrade:
    """Trade a spread with frozen parameters.

    Long spread = long $1/(1+|beta|) of y, short $beta/(1+|beta|) of x (gross 1).
    Cost charged per unit of gross notional traded.
    """
    lp = np.log(prices[[y, x]])
    z = (lp[y] - beta * lp[x] - const - mu) / sd
    pos = zscore_positions(z, entry, exit, stop)
    ry, rx = prices[y].pct_change(fill_method=None), prices[x].pct_change(fill_method=None)
    wy, wx = 1.0 / (1 + abs(beta)), -beta / (1 + abs(beta))
    held = pos.shift(1).fillna(0.0)
    gross = held * (wy * ry + wx * rx)
    traded = pos.diff().abs().fillna(pos.abs()) * (abs(wy) + abs(wx))
    net = (gross - traded.shift(1).fillna(0.0) * cost_bps / 1e4).fillna(0.0)
    return PairTrade(net, z, pos)


def walk_forward(prices: pd.DataFrame, formation: int = 504, trading: int = 126, max_pairs: int = 5,
                 entry: float = 2.0, exit: float = 0.5, stop: float = 4.0, cost_bps: float = 5.0,
                 max_p: float = 0.05, candidates: list[tuple[str, str]] | None = CANDIDATE_PAIRS,
                 ) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Rolling formation/trading blocks.

    Returns (out-of-sample daily returns, in-sample daily returns, and a log
    of chosen pairs). The in-sample series is the same frozen rules applied to
    the last ``trading`` days of each formation window (the data the
    parameters were fitted on), so IS and OOS are both non-overlapping.
    Each block's portfolio equally weights up to ``max_pairs`` pairs (capital
    of unselected slots sits in cash at 0%).
    """
    px = prices.dropna(axis=1, thresh=int(0.98 * len(prices))).ffill()
    oos, ins, log = [], [], []
    for start in range(formation, len(px) - 1, trading):
        form = px.iloc[start - formation:start]
        trade = px.iloc[start - 1:start + trading]  # include the last formation day for returns
        sc = screen(form, max_p=max_p, candidates=candidates)
        chosen = sc[sc["passes"]].head(max_pairs)
        blk_o = pd.Series(0.0, index=trade.index[1:])
        form_tail = form.iloc[-(trading + 1):]
        blk_i = pd.Series(0.0, index=form_tail.index[1:])
        for _, row in chosen.iterrows():
            lpf = np.log(form)
            spread = lpf[row.y] - row.beta * lpf[row.x] - row.const
            mu, sd = float(spread.mean()), float(spread.std())
            t_o = trade_pair(trade, row.y, row.x, row.beta, row.const, mu, sd, entry, exit, stop, cost_bps)
            t_i = trade_pair(form_tail, row.y, row.x, row.beta, row.const, mu, sd, entry, exit, stop, cost_bps)
            blk_o += t_o.returns.iloc[1:] / max_pairs
            blk_i += t_i.returns.iloc[1:] / max_pairs
            log.append({"formation_end": form.index[-1].date(), "pair": f"{row.y}/{row.x}",
                        "pvalue": row.pvalue, "beta": row.beta, "half_life": row.half_life,
                        "oos_return": float((1 + t_o.returns.iloc[1:]).prod() - 1),
                        "is_return": float((1 + t_i.returns.iloc[1:]).prod() - 1)})
        if chosen.empty:
            log.append({"formation_end": form.index[-1].date(), "pair": "(none passed)", "pvalue": np.nan,
                        "beta": np.nan, "half_life": np.nan, "oos_return": 0.0, "is_return": 0.0})
        oos.append(blk_o)
        ins.append(blk_i)
    return pd.concat(oos), pd.concat(ins), pd.DataFrame(log)
