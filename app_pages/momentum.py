import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.common import drawdown_fig, equity_fig, footer, setup_page, show_frame, show_stats, style_fig
from quantlab import data, momentum as mom

setup_page()
st.title("Cross-sectional momentum backtest")
st.caption("19 liquid ETFs, monthly rebalance. Costs charged on one-way turnover.")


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
    st.header("Parameters")
    lookback = st.select_slider("Lookback (months)", [3, 6, 9, 12], value=12)
    skip = st.select_slider("Skip most recent (months)", [0, 1], value=1)
    top_n = st.slider("Hold top N", 2, 10, 5)
    cost = st.slider("Cost per unit turnover (bps)", 0, 50, 10)
    absm = st.checkbox("Cash if below T-bills", value=False)
    split = st.select_slider("Out-of-sample start year", [str(y) for y in range(2012, 2021)], value="2016")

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
show_stats(rows, split_wide=True)
st.caption("Sharpe and Sortino use excess returns over 3-month T-bills. Alpha and beta are OLS of strategy excess "
           "returns on SPY excess returns, with Newey-West HAC t-statistics. Turnover is one-way per year.")

series = {"Momentum (net)": res.returns, "SPY": spy, "Equal weight": ew}
st.plotly_chart(equity_fig(series, "Growth of $1 (log scale)", split=f"{split}-01-01"), width="stretch")
st.plotly_chart(drawdown_fig({"Momentum (net)": res.returns, "SPY": spy}), width="stretch")

st.subheader("Walk-forward validation")
st.write("Each January from 2011, the (lookback, skip, top N) cell with the best Sharpe on prior data is selected "
         "from a 24-cell grid and traded for 12 months. The stitched series is out-of-sample for the full research process.")
wf, choices = run_wf(float(cost))
wf_rows = {"Walk-forward momentum 2011+": mom.report(wf, P["SPY"].pct_change(), rf),
           "SPY 2011+": mom.report(P["SPY"].pct_change().reindex(wf.index), P["SPY"].pct_change(), rf,
                                    regress=False)}
show_stats(wf_rows, split_wide=True)
choice_view = choices.reset_index().rename(columns={"year": "Year", "lookback": "Lookback", "skip": "Skip",
                                                   "top_n": "Top N", "train_sharpe": "Train Sharpe",
                                                   "test_return": "Test return"})
show_frame(choice_view.style.format({"Train Sharpe": "{:.2f}", "Test return": "{:.1%}"}),
           hide_index=True, height=280)
st.plotly_chart(equity_fig({"Walk-forward": wf, "SPY": P["SPY"].pct_change().reindex(wf.index)},
                           "Walk-forward equity curve"), width="stretch")

st.subheader("Latest holdings")
last = res.weights.iloc[-1]
st.caption(f"Decided at the close of {res.weights.index[-1]:%Y-%m-%d}; held the following month.")
hold = last[last > 0].sort_values()
fig = px.bar(hold, orientation="h", labels={"value": "Weight", "index": "ETF"})
fig.update_layout(showlegend=False, yaxis_title=None, xaxis_tickformat=".0%")
st.plotly_chart(style_fig(fig, height=280), width="stretch")

with st.expander("Look-ahead controls"):
    st.markdown("""
- Prices are month-end adjusted closes. The signal at month-end *t* is `P[t-skip] / P[t-lookback] - 1`.
- Weights decided at *t* apply to the return of month *t+1* (`weights.shift(1) * returns`).
- Costs are charged on turnover at the decision date.
- Walk-forward selection only sees strategy returns realised before each test year.
- Unit tests perturb all prices after a cutoff and assert that every weight and return up to the cutoff is unchanged.
- Remaining biases: the ETF list was chosen in 2026 (survivorship / selection), and costs are a flat bps assumption.
""")
footer()
