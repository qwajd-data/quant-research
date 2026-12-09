import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.common import drawdown_fig, equity_fig, footer, stats_table
from quantlab import data, fx, metrics

st.title("💱 FX: G10 carry, trend and PPP mean reversion")
st.caption("FRED H.10 daily spot (1999 onward) for EUR, JPY, GBP, CHF, CAD, AUD, NZD, NOK, SEK vs USD; OECD 3-month "
           "interbank rates; OECD/Eurostat CPI. Every quote is oriented as **USD per 1 unit of foreign currency**.")

with st.sidebar:
    st.header("Settings")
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
st.dataframe(stats_table(rows), width="stretch")
st.caption("Returns are excess returns (spot change + interest differential, funded in USD); Sharpe uses 0 as the "
           "hurdle. 'Carry + Trend' blends both after scaling each to 10% vol with trailing 36-month vol.")

series = {"Carry": c, "FX trend": t, "Carry + Trend": cb, "PPP reversion": pp}
st.plotly_chart(equity_fig(series, "Growth of $1 (excess return)", split="2013-01-01"), width="stretch")
st.plotly_chart(drawdown_fig({"Carry": c, "Carry + Trend": cb}), width="stretch")

st.subheader("Crash risk: carry in the 2008 crisis")
crash = pd.DataFrame({s.name: fx.crash_stats(s) for s in (c, t, cb)}).T
crash["Skew (full)"] = [metrics.summary(s)["Skew"] for s in (c, t, cb)]
st.dataframe(crash.style.format({"Crisis MaxDD": "{:.1%}", "Worst month": "{:.1%}", "Skew (full)": "{:.2f}"}),
             width="stretch")
st.write("Carry earns a steady premium and then gives back years of gains when funding currencies (JPY, CHF) spike "
         "in a flight to safety. That's the negative skew in the table. Trend is close to uncorrelated and was flat "
         "to positive in 2008, which is why the blend helps.")

st.subheader("What carry holds now")
diff = p["diff"].iloc[-1].sort_values(ascending=False)
st.plotly_chart(px.bar(diff, labels={"value": "rate differential vs USD (% p.a.)", "index": ""},
                       color=cw.iloc[-1].reindex(diff.index).map(lambda w: "long" if w > 0 else
                                                                 ("short" if w < 0 else "flat")),
                       title=f"Interest-rate differentials at {p['diff'].index[-1]:%Y-%m}"), width="stretch")

st.subheader("Correlations")
c1, c2 = st.columns(2)
c1.plotly_chart(px.imshow(p["xr"].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                          title="Currency excess returns vs USD"), width="stretch")
spy = data.etf_prices()["SPY"].resample("ME").last().pct_change()
strat = pd.concat({"Carry": c, "Trend": t, "PPP": pp, "Carry+Trend": cb, "SPY": spy}, axis=1).dropna()
c2.plotly_chart(px.imshow(strat.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                          title="Strategy returns (and SPY)"), width="stretch")

st.subheader("PPP: real exchange rates mean-revert, slowly")
q = fx.real_exchange_rate()
hl = fx.ppp_half_lives(q)
cc1, cc2 = st.columns([2, 1])
cc1.plotly_chart(px.line(q - q.mean(), title="log real exchange rate, demeaned (CPI lagged 2 months)",
                         labels={"value": "log deviation"}), width="stretch")
cc2.dataframe(hl.style.format({"half_life_years": "{:.1f}"}), width="stretch")
st.caption("Half-lives of 2 to 5 years match the 'PPP puzzle' (Rogoff 1996). The 60-month z-score reversion strategy built on "
           "this signal is close to zero Sharpe: deviations are real but too slow to trade at monthly frequency.")
with st.expander("Quote orientation and data notes"):
    st.markdown("""
- FRED quotes EUR, GBP, AUD, NZD as USD per unit. JPY, CHF, CAD, NOK and SEK come as units per USD and are **inverted**
  so that every series is USD per 1 foreign unit. A rise means the foreign currency appreciated.
- Excess return of a long foreign position over month t+1: `S[t+1]/S[t] − 1 + (i_f[t] − i_US[t])/1200`.
- OECD EUR and GBP 3-month rates end 2026-01 and are carried forward; JPY rates start 2002-04 (JPY is excluded from
  carry ranking before then). Japanese CPI ends 2021-06, so PPP for JPY stops there.
- Costs: flat bps per unit of turnover. No bid-ask on the carry leg, no forward points, no margin.
""")
footer()
