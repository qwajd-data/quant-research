import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.common import (drawdown_fig, equity_fig, footer, setup_page, show_frame, show_stats,
                             style_fig, style_heatmap)
from quantlab import data, fx, metrics

setup_page()
st.title("FX: G10 carry, trend, and PPP")
st.caption("Spot, 3-month rates, and CPI for EUR, JPY, GBP, CHF, CAD, AUD, NZD, NOK, SEK vs USD. "
           "Quotes are USD per 1 unit of foreign currency.")

with st.sidebar:
    st.header("Parameters")
    n = st.slider("Carry: long/short N currencies", 1, 4, 3)
    lb = st.select_slider("Trend lookback (months)", [1, 3, 6, 12], value=12)
    tv = st.slider("Trend target vol per currency", 0.05, 0.20, 0.10, 0.01)
    cost = st.slider("Cost (bps per unit turnover)", 0, 20, 3)


@st.cache_data(show_spinner=False)
def run(n, lb, tv, cost):
    c, cw = fx.carry(n, cost)
    t, tw = fx.tsmom(lb, tv, cost_bps=cost)
    pp, pw = fx.ppp_reversion(cost_bps=cost)
    cb = fx.combined(c, t)
    return c, cw, t, tw, pp, cb


c, cw, t, tw, pp, cb = run(n, lb, tv, cost)
p = fx.monthly_panel()

st.subheader("In-sample 1999-2012 vs out-of-sample 2013-2026")
rows = {}
for s in (c, t, pp, cb):
    for k, v in fx.split_report(s).items():
        if k != "Full":
            rows[f"{s.name} · {k}"] = v
show_stats(rows)
st.caption("Returns are excess returns (spot change + interest differential, funded in USD). Sharpe uses 0 as the "
           "hurdle. Carry + Trend blends both after scaling each to 10% vol with trailing 36-month vol.")

series = {"Carry": c, "FX trend": t, "Carry + Trend": cb, "PPP reversion": pp}
st.plotly_chart(equity_fig(series, "Growth of $1 (excess return)", split="2013-01-01"), width="stretch")
st.plotly_chart(drawdown_fig({"Carry": c, "Carry + Trend": cb}), width="stretch")

st.subheader("Crash risk: carry in 2008")
crash = pd.DataFrame({s.name: fx.crash_stats(s) for s in (c, t, cb)}).T
crash["Skew (full)"] = [metrics.summary(s)["Skew"] for s in (c, t, cb)]
show_frame(crash.style.format({"Crisis MaxDD": "{:.1%}", "Worst month": "{:.1%}", "Skew (full)": "{:.2f}"}),
           hide_index=False)
st.caption("Carry earns a premium and then gives back years of gains when funding currencies (JPY, CHF) spike. "
           "Trend is close to uncorrelated and was flat to positive in 2008, which is why the blend helps.")

st.subheader("Current carry ranking")
diff = p["diff"].iloc[-1].sort_values(ascending=False)
bfig = px.bar(diff, labels={"value": "Rate differential vs USD (% p.a.)", "index": ""},
              color=cw.iloc[-1].reindex(diff.index).map(lambda w: "long" if w > 0 else
                                                               ("short" if w < 0 else "flat")),
              color_discrete_map={"long": "#1f4e79", "short": "#9b2c2c", "flat": "#8a93a0"})
st.plotly_chart(style_fig(bfig, height=380, title=f"Interest-rate differentials at {p['diff'].index[-1]:%Y-%m}"),
                width="stretch")

st.subheader("Correlations")
h1 = px.imshow(p["xr"].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
h2 = px.imshow(pd.concat({"Carry": c, "Trend": t, "PPP": pp, "Carry+Trend": cb,
                          "SPY": data.etf_prices()["SPY"].resample("ME").last().pct_change()},
                         axis=1).dropna().corr(),
               text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
st.plotly_chart(style_heatmap(h1, height=520, title="Currency excess returns vs USD"), width="stretch")
st.plotly_chart(style_heatmap(h2, height=380, title="Strategy returns and SPY"), width="stretch")

st.subheader("PPP: real exchange rates")
q = fx.real_exchange_rate()
hl = fx.ppp_half_lives(q)
qfig = px.line(q - q.mean(), labels={"value": "Log deviation", "index": "Date"})
st.plotly_chart(style_fig(qfig, height=400, title="Log real exchange rate, demeaned (CPI lagged 2 months)"),
                width="stretch")
hl_view = hl.reset_index().rename(columns={"currency": "Currency", "start": "Start", "end": "End",
                                           "half_life_years": "Half-life (years)"})
show_frame(hl_view.style.format({"Half-life (years)": "{:.1f}"}), hide_index=True)
st.caption("Half-lives of 2 to 5 years match the PPP puzzle (Rogoff 1996). The 60-month z-score strategy is close "
           "to zero Sharpe: deviations are real but too slow to trade monthly.")
with st.expander("Quote orientation and data notes"):
    st.markdown("""
- FRED quotes EUR, GBP, AUD, NZD as USD per unit. JPY, CHF, CAD, NOK and SEK come as units per USD and are inverted
  so that every series is USD per 1 foreign unit. A rise means the foreign currency appreciated.
- Excess return of a long foreign position over month t+1: `S[t+1]/S[t] − 1 + (i_f[t] − i_US[t])/1200`.
- OECD EUR and GBP 3-month rates end 2026-01 and are carried forward; JPY rates start 2002-04 (JPY is excluded from
  carry ranking before then). Japanese CPI ends 2021-06, so PPP for JPY stops there.
- Costs: flat bps per unit of turnover. No bid-ask on the carry leg, no forward points, no margin.
""")
footer()
