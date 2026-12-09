import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.common import drawdown_fig, equity_fig, footer, stats_table
from quantlab import data, metrics, portfolio as pf

st.title("⚖️ Portfolio optimization")
st.caption("Long-only, fully invested. Ledoit-Wolf shrinkage vs sample covariance, on the 19-ETF universe.")

P = data.etf_prices()
rf = data.risk_free_monthly()

with st.sidebar:
    st.header("Estimation")
    end = st.select_slider("Estimation window ends", [str(y) for y in range(2008, 2027)], value="2026")
    years = st.slider("Window length (years)", 2, 10, 3)
    assets = st.multiselect("Assets", list(P.columns), default=list(P.columns))

win = P.loc[:f"{end}-11-30"].pct_change().dropna().iloc[-252 * years:][assets]
s_cov = pf.sample_cov(win)
lw_cov, delta = pf.ledoit_wolf_cov(win)
mu = win.mean().to_numpy() * 252
st.subheader(f"Snapshot: {win.index[0]:%Y-%m-%d} to {win.index[-1]:%Y-%m-%d}")
st.write(f"Ledoit-Wolf shrinkage intensity δ = **{delta:.3f}** (weight on the scaled-identity target). "
         f"Condition number: sample {np.linalg.cond(s_cov):,.0f} vs shrunk {np.linalg.cond(lw_cov):,.0f}.")

fr_s = pf.efficient_frontier(mu, s_cov, 25)
fr_l = pf.efficient_frontier(mu, lw_cov, 25)
w = {"Min-variance (LW)": pf.min_variance(lw_cov), "Max-Sharpe (LW)": pf.max_sharpe(mu, lw_cov),
     "Risk parity (LW)": pf.risk_parity(lw_cov), "Equal weight": np.full(len(assets), 1 / len(assets))}
fig = go.Figure()
fig.add_trace(go.Scatter(x=fr_s.vol, y=fr_s.ret, name="Frontier (sample Σ)", mode="lines"))
fig.add_trace(go.Scatter(x=fr_l.vol, y=fr_l.ret, name="Frontier (Ledoit-Wolf Σ)", mode="lines"))
fig.add_trace(go.Scatter(x=np.sqrt(np.diag(lw_cov)), y=mu, text=assets, mode="markers+text", name="Assets",
                         textposition="top center"))
for k, wt in w.items():
    fig.add_trace(go.Scatter(x=[np.sqrt(wt @ lw_cov @ wt)], y=[wt @ mu], mode="markers", name=k,
                             marker=dict(size=14, symbol="star")))
fig.update_layout(height=480, xaxis_title="Annualised volatility", yaxis_title="Annualised mean return (in-sample)",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, width="stretch")

wdf = pd.DataFrame(w, index=assets)
rc = pd.DataFrame({k: pf.risk_contributions(v, lw_cov) for k, v in w.items()}, index=assets)
c1, c2 = st.columns(2)
c1.plotly_chart(px.bar(wdf, barmode="group", title="Weights", labels={"value": "weight", "index": ""}),
                width="stretch")
c2.plotly_chart(px.bar(rc, barmode="group", title="Risk contributions (share of variance)",
                       labels={"value": "share", "index": ""}), width="stretch")


@st.cache_data(show_spinner="Re-estimating every month since 2008 (about 10-20 s the first time)…")
def oos():
    return pf.oos_backtest(data.etf_prices())


st.subheader("Out-of-sample horse race, monthly rebalance 2008 onward")
st.write("At each month-end, inputs are estimated from the trailing 3 years of daily returns ending that day; weights "
         "(max 35% per asset; risk parity uncapped) are held for the next month; 5 bps per unit turnover.")
R, W = oos()
rfR = rf.reindex(R.index).fillna(0)
stats = {}
for c in R:
    s = metrics.summary(R[c], rfR)
    s["Turnover/yr"] = metrics.annual_turnover(W[c])
    stats[c] = s
st.dataframe(stats_table(stats), width="stretch")
st.plotly_chart(equity_fig({c: R[c] for c in R}, "Out-of-sample growth of $1"), width="stretch")
st.plotly_chart(drawdown_fig({c: R[c] for c in ["Equal weight", "Min-var (Ledoit-Wolf)", "Risk parity (LW)"]}),
                width="stretch")
st.info("Takeaway: plugging trailing means into max-Sharpe adds turnover without improving Sharpe. Risk-based "
        "portfolios (min-variance, risk parity), which need only Σ, cut volatility and drawdowns roughly in half. "
        "Shrinkage matters most when the window is short relative to the number of assets.")
footer()
