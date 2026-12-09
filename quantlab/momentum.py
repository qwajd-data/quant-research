"""Cross-sectional momentum on an ETF universe, with walk-forward validation.

Timing convention (the look-ahead guard)
----------------------------------------
* ``P_t`` is the adjusted close on the last trading day of month *t*.
* The signal formed at the end of month *t* uses only ``P_{t-skip}`` and
  ``P_{t-lookback}`` (both <= t).
* Weights chosen at the end of month *t* earn the return of month *t+1*:
  ``r^p_{t+1} = sum_i w_{i,t} * R_{i,t+1}``; this is implemented as
  ``weights.shift(1) * returns``. Nothing dated after *t* enters ``w_t``.
* Walk-forward parameter choice at the start of each test year uses only
  strategy returns realised before that year.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics


@dataclass
class BacktestResult:
    """Monthly output of a momentum backtest."""

    returns: pd.Series      # net of costs, dated at the month the return is earned
    gross: pd.Series
    weights: pd.DataFrame   # dated at the decision month-end
    turnover: pd.Series     # one-way turnover traded at each decision date
    costs: pd.Series


def momentum_signal(monthly_prices: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    """Total return from ``t-lookback`` to ``t-skip`` (the classic 12-1 when 12, 1)."""
    if skip >= lookback:
        raise ValueError("skip must be smaller than lookback")
    return monthly_prices.shift(skip) / monthly_prices.shift(lookback) - 1.0


def top_n_weights(signal: pd.DataFrame, top_n: int = 5, abs_filter: pd.Series | None = None) -> pd.DataFrame:
    """Equal-weight the ``top_n`` highest-signal assets each month (long only).

    If ``abs_filter`` (per-period hurdle, e.g. cumulative T-bill return over the
    lookback) is given, a selected asset whose signal is below the hurdle is
    replaced by cash (weight left unallocated), i.e. dual momentum.
    """
    ranks = signal.rank(axis=1, ascending=False, method="first")
    chosen = (ranks <= top_n) & signal.notna()
    if abs_filter is not None:
        chosen &= signal.gt(abs_filter.reindex(signal.index), axis=0)
    w = chosen.astype(float) / float(top_n)
    w[signal.notna().sum(axis=1) < top_n] = np.nan  # not enough history yet
    return w


def backtest(monthly_prices: pd.DataFrame, lookback: int = 12, skip: int = 1, top_n: int = 5,
             cost_bps: float = 10.0, rf: pd.Series | None = None, abs_momentum: bool = False) -> BacktestResult:
    """Run the long-only top-N momentum strategy.

    ``cost_bps`` is charged per unit of one-way turnover (10 bps = 0.10%).
    Cash (unallocated weight) earns ``rf`` when supplied.
    """
    rets = monthly_prices.pct_change(fill_method=None)
    sig = momentum_signal(monthly_prices, lookback, skip)
    hurdle = None
    if abs_momentum and rf is not None:
        rf_al = rf.reindex(monthly_prices.index).fillna(0.0)
        hurdle = (1 + rf_al).rolling(lookback - skip).apply(np.prod, raw=True).shift(skip) - 1
    w = top_n_weights(sig, top_n, hurdle).dropna(how="all")
    held = w.shift(1)                                   # decided at t-1, earned during t
    gross = (held * rets.reindex(held.index)).sum(axis=1, min_count=1)
    if rf is not None:
        cash = 1.0 - held.sum(axis=1)
        gross = gross + cash * rf.reindex(held.index).fillna(0.0)
    turnover = 0.5 * w.fillna(0.0).diff().abs().sum(axis=1)
    turnover.iloc[0] = 0.5 * w.iloc[0].fillna(0.0).abs().sum()   # initial build
    costs = (turnover * cost_bps / 1e4).shift(1)        # paid when the trade is made
    net = (gross - costs.fillna(0.0)).iloc[1:]
    return BacktestResult(net.rename("net"), gross.iloc[1:].rename("gross"), w, turnover, costs.iloc[1:])


PARAM_GRID: dict[str, list[int]] = {"lookback": [3, 6, 9, 12], "skip": [0, 1], "top_n": [3, 5, 7]}


def walk_forward(monthly_prices: pd.DataFrame, rf: pd.Series, first_test_year: int = 2011,
                 cost_bps: float = 10.0, grid: dict[str, list[int]] | None = None,
                 min_train_months: int = 36) -> tuple[pd.Series, pd.DataFrame]:
    """Expanding-window walk-forward selection of (lookback, skip, top_n).

    Every grid strategy is backtested once (each is itself causal). At the
    start of each test year the combo with the best Sharpe on returns
    *strictly before* that year is selected and traded for the year.
    Returns the stitched out-of-sample returns and a table of choices.
    """
    grid = grid or PARAM_GRID
    combos = list(itertools.product(grid["lookback"], grid["skip"], grid["top_n"]))
    all_rets = {}
    for lb, sk, tn in combos:
        if sk >= lb:
            continue
        all_rets[(lb, sk, tn)] = backtest(monthly_prices, lb, sk, tn, cost_bps, rf).returns
    panel = pd.DataFrame(all_rets)
    rf_al = rf.reindex(panel.index).fillna(0.0)
    oos, choices = [], []
    for year in range(first_test_year, panel.index[-1].year + 1):
        train = panel[panel.index < f"{year}-01-01"].dropna()
        if len(train) < min_train_months:
            continue
        ex = train.sub(rf_al.reindex(train.index), axis=0)
        sh = ex.mean() / ex.std() * np.sqrt(12)
        best = sh.idxmax()
        test = panel.loc[str(year), best]
        oos.append(test)
        choices.append({"year": year, "lookback": best[0], "skip": best[1], "top_n": best[2],
                        "train_sharpe": float(sh.max()), "test_return": float((1 + test).prod() - 1)})
    return pd.concat(oos).rename("walk_forward"), pd.DataFrame(choices).set_index("year")


def report(net: pd.Series, bench: pd.Series, rf: pd.Series, weights: pd.DataFrame | None = None,
           regress: bool = True) -> dict[str, float]:
    """Summary stats plus Newey-West alpha/beta vs benchmark for one window.

    Set ``regress=False`` for the benchmark itself (alpha/beta are trivial).
    """
    idx = net.dropna().index
    rf_w = rf.reindex(idx).fillna(0.0)
    out = metrics.summary(net.loc[idx], rf_w)
    if not regress:
        return out
    ab = metrics.alpha_beta(net.loc[idx] - rf_w, bench.reindex(idx) - rf_w)
    out.update({"Alpha(ann)": ab.alpha_ann, "Alpha t(NW)": ab.alpha_t, "Beta": ab.beta, "Beta t(NW)": ab.beta_t})
    if weights is not None:
        w = weights.loc[(weights.index >= idx[0] - pd.offsets.MonthEnd(1)) & (weights.index < idx[-1])]
        out["Turnover/yr"] = metrics.annual_turnover(w)
    return out
