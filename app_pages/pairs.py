import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app_pages.common import equity_fig, footer, setup_page, show_frame, show_stats, style_fig
from quantlab import data, metrics, pairs as pr

setup_page()
st.title("Pairs trading")
st.caption("US large caps and ETFs, daily adjusted closes from 2012. Engle-Granger test on log prices.")

P = data.pair_prices()
with st.sidebar:
    st.header("Rules")
    entry = st.slider("Entry |z|", 1.0, 3.0, 2.0, 0.25)
    exit_ = st.slider("Exit |z|", 0.0, 1.0, 0.5, 0.25)
    stop = st.slider("Stop-loss |z|", 3.0, 6.0, 4.0, 0.5)
    cost = st.slider("Cost (bps per unit traded)", 0, 20, 5)
    formation = st.select_slider("Formation window (days)", [252, 504, 756], value=504)

st.subheader("Screen: latest formation window")
universe = st.radio("Candidates", ["Economically linked pairs (14)", "All 231 combinations"], horizontal=True)
cands = pr.CANDIDATE_PAIRS if universe.startswith("Econ") else None


@st.cache_data(show_spinner="Running Engle-Granger tests…")
def latest_screen(formation: int, all_pairs: bool):
    return pr.screen(P.iloc[-formation:], candidates=None if all_pairs else pr.CANDIDATE_PAIRS)


sc = latest_screen(formation, cands is None)
screen_view = sc.head(15).rename(columns={"y": "Y", "x": "X", "pvalue": "p-value", "beta": "Beta",
                                        "const": "Const", "half_life": "Half-life", "passes": "Passes"})
show_frame(screen_view.style.format({"p-value": "{:.4f}", "Beta": "{:.3f}", "Const": "{:.3f}",
                                     "Half-life": "{:.1f}"}), hide_index=True)
if cands is None:
    st.warning(f"Testing 231 pairs at 5% should produce about 12 false positives by chance; "
               f"{int((sc.pvalue < 0.05).sum())} pass. The backtest uses the pre-specified list.")

st.subheader("Inspect a pair")
labels = [f"{a}/{b}" for a, b in pr.CANDIDATE_PAIRS]
pick = st.selectbox("Pair", labels, index=labels.index("EWA/EWC"))
a, b = pick.split("/")
form, trade = P.iloc[-formation - 252:-252], P.iloc[-253:]
row = pr.screen(form[[a, b]]).iloc[0]
lpf = np.log(form)
spread = lpf[row.y] - row.beta * lpf[row.x] - row.const
t = pr.trade_pair(pd.concat([form, trade.iloc[1:]]), row.y, row.x, row.beta, row.const, float(spread.mean()),
                  float(spread.std()), entry, exit_, stop, cost)
st.caption(f"Formation {form.index[0]:%Y-%m-%d} to {form.index[-1]:%Y-%m-%d}: log {row.y} = {row.const:.3f} + "
           f"{row.beta:.3f} · log {row.x}. EG p-value {row.pvalue:.4f}, OU half-life {row.half_life:.1f} days. "
           "The trading year after the dashed line uses frozen parameters.")
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08)
fig.add_trace(go.Scatter(x=t.z.index, y=t.z, name="z-score"), 1, 1)
for lvl in (entry, -entry):
    fig.add_hline(y=lvl, line_dash="dot", line_color="#9b2c2c", row=1, col=1)
fig.add_trace(go.Scatter(x=t.position.index, y=t.position, name="Position", line_shape="hv"), 2, 1)
fig.add_vline(x=form.index[-1], line_dash="dash", line_color="#8a93a0")
fig.update_yaxes(title_text="z-score", row=1, col=1)
fig.update_yaxes(title_text="Position", row=2, col=1)
st.plotly_chart(style_fig(fig, height=420, title=f"{pick} spread"), width="stretch")


@st.cache_data(show_spinner="Rolling formation and trading backtest…")
def wf(entry, exit_, stop, cost, formation):
    return pr.walk_forward(P, formation=formation, trading=126, entry=entry, exit=exit_, stop=stop, cost_bps=cost)


st.subheader("Walk-forward: re-screen every 6 months, trade the next 6 months")
oos, ins, log = wf(entry, exit_, stop, cost, formation)
show_stats({"In-sample (formation data)": metrics.summary(ins, 0, 252),
            "Out-of-sample (next 6 months)": metrics.summary(oos, 0, 252)})
st.plotly_chart(equity_fig({"Out-of-sample": oos, "In-sample": ins}, "Pairs book, up to 5 pairs equally weighted",
                           log=False), width="stretch")
log_view = log.rename(columns={"formation_end": "Formation end", "pair": "Pair", "pvalue": "p-value",
                              "beta": "Beta", "half_life": "Half-life", "oos_return": "OOS return",
                              "is_return": "IS return"})
show_frame(log_view.style.format({"p-value": "{:.4f}", "Beta": "{:.2f}", "Half-life": "{:.1f}",
                                  "OOS return": "{:.2%}", "IS return": "{:.2%}"}, na_rep="–"),
           hide_index=True, height=300)
st.caption("In-sample Sharpe is mostly selection: pairs are chosen because the spread mean-reverted in that window. "
           "Out of sample the edge mostly disappears, a common result for large-cap pairs since the 2000s.")
footer()
