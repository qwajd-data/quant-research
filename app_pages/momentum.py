import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.common import drawdown_fig, equity_fig, footer, stats_table
from quantlab import data, momentum as mom

st.title("🚀 Cross-sectional momentum backtest")
st.caption("19 liquid ETFs (US size/style, international, bonds, gold, REITs, 9 SPDR sectors), monthly rebalance.")


@st.cache_data(show_spinner=False)
def load():
    P = data.month_end(data.etf_prices())
    return P, data.risk_free_monthly()


@st.cache_data(show_spinner="Running walk-forward selection over 24 parameter sets…")
def run_wf(cost_bps: float):
    P, rf = load()
    return mom.walk_forward(P, rf, first_test_year=2011, cost_bps=cost_bps)


P, rf = load()
with st.sidebar:
    st.header("Strategy")
    lookback = st.select_slider("Lookback (months)", [3, 6, 9, 12], value=12)
    skip = st.select_slider("Skip most recent (months)", [0, 1], value=1)
    top_n = st.slider("Hold top N", 2, 10, 5)
    cost = st.slider("Cost per unit turnover (bps)", 0, 50, 10)
    absm = st.checkbox("Dual momentum (cash if below T-bills)", value=False)
    split = st.select_slider("Out-of-sample starts", [str(y) for y in range(2012, 2021)], value="2016")

res = mom.backtest(P, lookback, skip, top_n, cost, rf, abs_momentum=absm)
spy = P["SPY"].pct_change().reindex(res.returns.index)
ew = P.pct_change().mean(axis=1).reindex(res.returns.index)
is_end = f"{int(split) - 1}-12-31"
cut = pd.Timestamp(is_end)

rows = {}
for label, sl in [("In-sample", res.returns.index <= cut), ("Out-of-sample", res.returns.index > cut)]:
    rows[f"Momentum {lookback}-{skip}, top {top_n} · {label}"] = mom.report(res.returns[sl], spy, rf, res.weights)
    rows[f"SPY · {label}"] = mom.report(spy[sl], spy, rf, regress=False)
    rows[f"Equal-weight universe · {label}"] = mom.report(ew[sl], spy, rf)
st.subheader(f"In-sample {res.returns.index[0]:%Y-%m} to {is_end[:7]} vs out-of-sample {split}-01 to "
             f"{res.returns.index[-1]:%Y-%m}")
st.dataframe(stats_table(rows), width="stretch")
st.caption("Sharpe and Sortino are on returns in excess of 3-month T-bills. Alpha/beta: OLS of strategy excess "
           "returns on SPY excess returns with Newey-West HAC t-statistics. Turnover is one-way per year.")

series = {"Momentum (net)": res.returns, "SPY": spy, "Equal weight": ew}
st.plotly_chart(equity_fig(series, "Growth of $1 (log scale)", split=f"{split}-01-01"), width="stretch")
st.plotly_chart(drawdown_fig({"Momentum (net)": res.returns, "SPY": spy}), width="stretch")

st.subheader("Walk-forward validation (parameters chosen only from the past)")
st.write("Each January from 2011 the (lookback, skip, top N) combination with the best Sharpe on all data *before* "
         "that year is selected from a 24-cell grid and traded for the next 12 months. The stitched returns are a "
         "genuine out-of-sample record of the whole research process, including parameter search.")
wf, choices = run_wf(float(cost))
wf_rows = {"Walk-forward momentum 2011+": mom.report(wf, P["SPY"].pct_change(), rf),
           "SPY 2011+": mom.report(P["SPY"].pct_change().reindex(wf.index), P["SPY"].pct_change(), rf,
                                    regress=False)}
c1, c2 = st.columns([3, 2])
c1.dataframe(stats_table(wf_rows), width="stretch")
c2.dataframe(choices.style.format({"train_sharpe": "{:.2f}", "test_return": "{:.1%}"}), width="stretch", height=300)
st.plotly_chart(equity_fig({"Walk-forward": wf, "SPY": P["SPY"].pct_change().reindex(wf.index)},
                           "Walk-forward equity curve"), width="stretch")

st.subheader("Latest holdings")
last = res.weights.iloc[-1]
st.write(f"Decided at the close of {res.weights.index[-1]:%Y-%m-%d}, held during the following month:")
st.plotly_chart(px.bar(last[last > 0].sort_values(), orientation="h", labels={"value": "weight", "index": ""}),
                width="stretch")

with st.expander("How look-ahead bias is avoided", expanded=False):
    st.markdown("""
- Prices are month-end adjusted closes. The signal at month-end *t* is `P[t-skip] / P[t-lookback] - 1`: only data up to *t*.
- Weights decided at *t* are applied to the return of month *t+1* (`weights.shift(1) * returns`).
- Costs are charged on turnover at the decision date.
- Walk-forward selection only sees strategy returns realised before each test year.
- Unit tests perturb all prices after a cutoff and assert that every weight and return up to the cutoff is unchanged.
- Remaining biases: the ETF list was chosen in 2026 (survivorship / selection), and costs are a flat bps assumption.
""")
footer()
