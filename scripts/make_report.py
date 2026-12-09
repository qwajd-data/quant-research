"""Regenerate the README results (docs/results.json, docs/results.md) and PNG charts in docs/img/.

Usage: python scripts/make_report.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab import data, fx, metrics, momentum as mom, options as op, pairs as pr, portfolio as pf  # noqa: E402
from quantlab import volatility as vol  # noqa: E402

IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
results: dict = {}


def pct(x: float) -> str:
    return f"{x:.1%}"


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(IMG / name, dpi=110)
    plt.close(fig)


def eq_dd(series: dict[str, pd.Series], title: str, name: str, split: str | None = None, log: bool = True) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, r in series.items():
        a1.plot(metrics.equity_curve(r), label=k, lw=1.4)
        a2.plot(metrics.drawdown(r), lw=1)
    if log:
        a1.set_yscale("log")
    if split:
        for a in (a1, a2):
            a.axvline(pd.Timestamp(split), color="gray", ls="--", lw=1)
        a1.text(pd.Timestamp(split), a1.get_ylim()[1], " out-of-sample →", va="top", color="gray")
    a1.set_title(title)
    a1.set_ylabel("growth of $1")
    a2.set_ylabel("drawdown")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.legend(loc="upper left", frameon=False)
    save(fig, name)


# 1. Momentum --------------------------------------------------------------------------
P = data.month_end(data.etf_prices())
rf = data.risk_free_monthly()
spy = P["SPY"].pct_change()
bt = mom.backtest(P, 12, 1, 5, 10.0, rf)
cut = pd.Timestamp("2015-12-31")
m_rows = {}
for lab, mask in [("In-sample 2006-2015", bt.returns.index <= cut), ("Out-of-sample 2016-2026", bt.returns.index > cut)]:
    m_rows[f"12-1 momentum, top 5 · {lab}"] = mom.report(bt.returns[mask], spy, rf, bt.weights)
    m_rows[f"SPY · {lab}"] = mom.report(spy.reindex(bt.returns.index)[mask], spy, rf, regress=False)
wf, choices = mom.walk_forward(P, rf, 2011, 10.0)
m_rows["Walk-forward (grid re-chosen yearly) · OOS 2011-2026"] = mom.report(wf, spy, rf)
m_rows["SPY · 2011-2026"] = mom.report(spy.reindex(wf.index), spy, rf, regress=False)
results["momentum"] = {"table": m_rows, "walk_forward_choices": choices.reset_index().to_dict(orient="records"),
                       "period": [str(bt.returns.index[0].date()), str(bt.returns.index[-1].date())]}
eq_dd({"12-1 momentum top-5 (net 10 bps)": bt.returns, "SPY": spy.reindex(bt.returns.index)},
      "ETF momentum vs SPY", "momentum_equity.png", split="2016-01-01")

# 2. Portfolio --------------------------------------------------------------------------
R, W = pf.oos_backtest(data.etf_prices())
rfR = rf.reindex(R.index).fillna(0)
p_rows = {}
for c in R:
    s = metrics.summary(R[c], rfR)
    s["Turnover/yr"] = metrics.annual_turnover(W[c])
    p_rows[c] = s
results["portfolio"] = {"table": p_rows, "period": [str(R.index[0].date()), str(R.index[-1].date())]}
eq_dd({c: R[c] for c in ["Equal weight", "Min-var (Ledoit-Wolf)", "Max-Sharpe (Ledoit-Wolf)", "Risk parity (LW)"]},
      "Out-of-sample allocation, monthly rebalance (3y trailing estimates)", "portfolio_oos.png")
win = data.etf_prices().pct_change().dropna().iloc[-756:]
lw_cov, delta = pf.ledoit_wolf_cov(win)
s_cov = pf.sample_cov(win)
mu = win.mean().to_numpy() * 252
fig, ax = plt.subplots(figsize=(9, 5.5))
for cov, lab in [(s_cov, "sample Σ"), (lw_cov, f"Ledoit-Wolf Σ (δ={delta:.2f})")]:
    fr = pf.efficient_frontier(mu, cov, 25)
    ax.plot(fr.vol, fr.ret, label=f"frontier, {lab}")
ax.scatter(np.sqrt(np.diag(lw_cov)), mu, s=12, color="gray")
for i, t in enumerate(win.columns):
    ax.annotate(t, (np.sqrt(lw_cov[i, i]), mu[i]), fontsize=7)
for wt, lab, mk in [(pf.min_variance(lw_cov), "min-variance", "*"), (pf.max_sharpe(mu, lw_cov), "max-Sharpe", "P"),
                    (pf.risk_parity(lw_cov), "risk parity", "D")]:
    ax.scatter(np.sqrt(wt @ lw_cov @ wt), wt @ mu, marker=mk, s=120, label=lab, zorder=5)
ax.set_xlabel("annualised vol")
ax.set_ylabel("annualised mean return (in-sample)")
ax.set_title(f"Efficient frontier, {win.index[0]:%Y-%m} to {win.index[-1]:%Y-%m}")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, fontsize=8)
save(fig, "efficient_frontier.png")

# 3. Options -----------------------------------------------------------------------------
conv = pd.DataFrame(op.mc_convergence(100, 100, 1.0, 0.05, 0.2))
bs = op.bs_price(100, 100, 1.0, 0.05, 0.2)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for mth in ("plain", "antithetic"):
    d = conv[conv.method == mth]
    a1.errorbar(d.paths, d.price, yerr=1.96 * d.stderr, label=mth, capsize=3, marker="o", ms=3)
    a2.loglog(d.paths, d.stderr, marker="o", label=mth)
a2.loglog(conv.paths.unique(), 0.15 * 10 * conv.paths.unique() ** -0.5 * 10, "k:", lw=1, label="∝ 1/√N")
a1.axhline(bs, color="k", ls="--", label=f"Black-Scholes {bs:.4f}")
a1.set_xscale("log"); a1.set_title("MC price ±95% CI (ATM call, σ=20%, T=1)"); a1.set_xlabel("paths"); a1.legend()
a2.set_title("Standard error"); a2.set_xlabel("paths"); a2.legend()
save(fig, "options_mc_convergence.png")
piv = conv.pivot(index="paths", columns="method", values="stderr")
results["options"] = {
    "bs_call": bs, "bs_put": op.bs_price(100, 100, 1.0, 0.05, 0.2, "put"),
    "mc_200k_antithetic": conv[(conv.paths == 200_000) & (conv.method == "antithetic")].iloc[0][["price", "stderr"]].to_dict(),
    "variance_reduction_200k": float((piv.loc[200_000, "plain"] / piv.loc[200_000, "antithetic"]) ** 2),
    "american_put_crr_1000": op.binomial_price(100, 100, 1.0, 0.05, 0.2, "put", steps=1000),
    "european_put_crr_1000": op.binomial_price(100, 100, 1.0, 0.05, 0.2, "put", steps=1000, american=False),
}

# 4. Volatility ----------------------------------------------------------------------------
r = 100 * np.log(data.etf_prices()["SPY"]).diff().dropna()
fcs = {m: vol.rolling_forecast(r, m, 1500, 63) for m in vol.MODELS}
idx = fcs["GARCH(1,1)"].index
fcs["EWMA λ=0.94 (normal)"] = pd.DataFrame({"mu": 0.0, "sigma": vol.ewma_sigma(r).reindex(idx), "nu": np.inf})
v_rows = {}
for mname, fc in fcs.items():
    row = vol.forecast_losses(r, fc["sigma"])
    for a in (0.01, 0.05):
        b = vol.backtest_var(r, fc, a)
        row[f"VaR{int((1 - a) * 100)} exceed %"] = b.rate
        row[f"VaR{int((1 - a) * 100)} Kupiec p"] = b.kupiec_p
        row[f"VaR{int((1 - a) * 100)} Christoffersen p"] = b.ind_p
        row[f"ES{int((1 - a) * 100)} ratio"] = b.es_ratio
    v_rows[mname] = row
results["volatility"] = {"table": v_rows, "period": [str(idx[0].date()), str(idx[-1].date())], "n_days": len(idx),
                         "gjr_full_params": vol.fit(r, "GJR-GARCH(1,1)").params.to_dict()}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
a1.plot(vol.realized_vol(r, 21, forward=True).loc[idx[0]:], color="lightgray", label="realised vol, next 21d")
for mname in ("GARCH(1,1)", "GJR-GARCH(1,1)"):
    a1.plot(fcs[mname]["sigma"] * np.sqrt(252), lw=1, label=mname + " forecast")
a1.set_ylabel("annualised vol, %"); a1.legend(frameon=False); a1.set_title("SPY: ex-ante GARCH forecasts vs realised")
ve = vol.var_es(fcs["GJR-GARCH(1,1)"], 0.01)
loss = -r.reindex(ve.index)
hit = loss > ve["VaR"]
a2.plot(-loss, color="lightgray", lw=0.6, label="daily return %")
a2.plot(-ve["VaR"], color="crimson", lw=0.9, label="−VaR 99% (GJR-t)")
a2.scatter(loss.index[hit], -loss[hit], color="red", s=8, label=f"exceedances ({int(hit.sum())})", zorder=5)
a2.legend(frameon=False, fontsize=8, loc="lower left")
save(fig, "volatility_var.png")

# 5. Pairs --------------------------------------------------------------------------------
PP = data.pair_prices()
oos, ins, plog = pr.walk_forward(PP)
oos0, ins0, _ = pr.walk_forward(PP, cost_bps=0.0)
results["pairs"] = {"table": {"In-sample (formation data, 5 bps)": metrics.summary(ins, 0, 252),
                              "Out-of-sample (5 bps)": metrics.summary(oos, 0, 252),
                              "Out-of-sample (0 bps)": metrics.summary(oos0, 0, 252)},
                    "period": [str(oos.index[0].date()), str(oos.index[-1].date())],
                    "pair_counts": plog.pair.value_counts().head(10).to_dict(),
                    "mean_half_life_days": float(plog.half_life.mean())}
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(metrics.equity_curve(ins), label="in-sample (formation windows)")
ax.plot(metrics.equity_curve(oos), label="out-of-sample (next 6 months)")
ax.set_title("Pairs book: rolling Engle-Granger selection, z-score rules (entry 2, exit 0.5, stop 4)")
ax.legend(frameon=False)
save(fig, "pairs_walkforward.png")

# 6. FX -------------------------------------------------------------------------------------
c, cw = fx.carry()
t, tw = fx.tsmom()
pp, _ = fx.ppp_reversion()
cb = fx.combined(c, t)
fx_rows = {}
for s in (c, t, pp, cb):
    for k, v in fx.split_report(s).items():
        fx_rows[f"{s.name} · {k}"] = v
crash = {s.name: fx.crash_stats(s) for s in (c, t, cb)}
hl = fx.ppp_half_lives(fx.real_exchange_rate())
spy_m = data.etf_prices()["SPY"].resample("ME").last().pct_change()
corr = pd.concat({"Carry": c, "Trend": t, "PPP": pp, "Carry+Trend": cb, "SPY": spy_m}, axis=1).dropna().corr()
results["fx"] = {"table": fx_rows, "crash_2008": crash, "ppp_half_life_years": hl["half_life_years"].to_dict(),
                 "strategy_corr": corr.round(3).to_dict(),
                 "periods": {s.name: [str(s.index[0].date()), str(s.index[-1].date())] for s in (c, t, pp, cb)}}
eq_dd({"Carry (top-3/bottom-3)": c, "FX trend (vol-scaled)": t, "Carry + Trend": cb, "PPP reversion": pp},
      "G10 FX strategies (excess returns, 3 bps costs)", "fx_strategies.png", split="2013-01-01", log=False)
xr = fx.monthly_panel()["xr"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
for ax, mat, ttl in [(a1, xr.corr(), "Currency excess returns vs USD"), (a2, corr, "Strategies and SPY")]:
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(mat))); ax.set_xticklabels(mat.columns, rotation=45)
    ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index); ax.grid(False)
    for i in range(len(mat)):
        for j in range(len(mat)):
            ax.text(j, i, f"{mat.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(mat.iloc[i, j]) > 0.6 else "black")
    ax.set_title(ttl)
fig.colorbar(im, ax=[a1, a2], shrink=0.7)
fig.savefig(IMG / "fx_correlations.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# write --------------------------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o if isinstance(o, (int, str, type(None))) else str(o)


(ROOT / "docs" / "results.json").write_text(json.dumps(clean(results), indent=2))


def md_table(rows: dict[str, dict[str, float]], cols: list[str], pcts: set[str]) -> str:
    out = ["| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in rows.items():
        cells = []
        for col in cols:
            v = row.get(col, float("nan"))
            cells.append("" if v is None or (isinstance(v, float) and np.isnan(v)) else
                         (pct(v) if col in pcts else (f"{v:.0f}" if col in {"Months", "Periods"} else f"{v:.2f}")))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


P_SET = {"CAGR", "Vol", "MaxDD", "Alpha(ann)", "VaR99 exceed %", "VaR95 exceed %"}
md = ["### Momentum", md_table(m_rows, ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Alpha(ann)", "Alpha t(NW)",
                                        "Beta", "Turnover/yr"], P_SET),
      "### Portfolio optimization (OOS)", md_table(p_rows, ["CAGR", "Vol", "Sharpe", "MaxDD", "Turnover/yr"], P_SET),
      "### Volatility", md_table(v_rows, ["QLIKE", "Corr(fwd 21d RV)", "VaR99 exceed %", "VaR99 Kupiec p",
                                          "VaR99 Christoffersen p", "ES99 ratio", "VaR95 exceed %",
                                          "VaR95 Kupiec p"], P_SET),
      "### Pairs", md_table(results["pairs"]["table"], ["CAGR", "Vol", "Sharpe", "MaxDD", "Skew"], P_SET),
      "### FX", md_table(fx_rows, ["CAGR", "Vol", "Sharpe", "MaxDD", "Skew", "Months"], P_SET),
      "### FX crash 2008", "\n".join([f"- {k}: crisis max DD {pct(v['Crisis MaxDD'])}, worst month "
                                       f"{pct(v['Worst month'])} ({v['Worst month date']})" for k, v in crash.items()]),
      "### PPP half-lives (years)", ", ".join(f"{k} {v:.1f}" for k, v in hl["half_life_years"].items()),
      "### Options", json.dumps(clean(results["options"]), indent=1)]
(ROOT / "docs" / "results.md").write_text("\n\n".join(md) + "\n")
print("\n\n".join(md))
