import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.common import footer, setup_page, show_frame, style_fig
from quantlab import data, volatility as vol

setup_page()
st.title("Volatility forecasting and VaR")
st.caption("Daily log returns. Student-t GARCH(1,1) and GJR-GARCH(1,1), refit on a rolling window.")

with st.sidebar:
    st.header("Setup")
    ticker = st.selectbox("Asset", ["SPY", "QQQ", "EFA", "TLT", "GLD"], index=0)
    window = st.select_slider("Estimation window (days)", [1000, 1250, 1500, 2000], value=1500)
    refit = st.select_slider("Refit every (days)", [21, 63, 126], value=63)
    alpha = st.radio("VaR level", [0.01, 0.05], format_func=lambda a: f"{1 - a:.0%}", horizontal=True)


@st.cache_data(show_spinner="Rolling GARCH estimation…")
def run(ticker: str, window: int, refit: int):
    r = 100 * np.log(data.etf_prices()[ticker]).diff().dropna()
    fcs = {m: vol.rolling_forecast(r, m, window, refit) for m in vol.MODELS}
    full = vol.fit(r, "GJR-GARCH(1,1)").params
    return r, fcs, full


r, fcs, full = run(ticker, window, refit)
idx = fcs["GARCH(1,1)"].index
ewma = pd.DataFrame({"mu": 0.0, "sigma": vol.ewma_sigma(r).reindex(idx), "nu": np.inf})

rv = vol.realized_vol(r, 21, forward=True).loc[idx[0]:]
fig = go.Figure()
fig.add_trace(go.Scatter(x=rv.index, y=rv.values, name="Realised vol, next 21d", line=dict(color="#8a93a0")))
for m, fc in {**fcs, "EWMA λ=0.94": ewma}.items():
    fig.add_trace(go.Scatter(x=fc.index, y=fc["sigma"] * np.sqrt(252), name=m, mode="lines"))
fig.update_layout(yaxis_title="Annualised vol (%)")
st.plotly_chart(style_fig(fig, height=440, title=f"{ticker}: forecast vs next-21-day realised volatility"),
                width="stretch")

st.subheader("Forecast accuracy (one-day-ahead, out-of-sample)")
acc = {m: vol.forecast_losses(r, fc["sigma"]) for m, fc in {**fcs, "EWMA λ=0.94": ewma}.items()}
show_frame(pd.DataFrame(acc).T.style.format("{:.3f}"), hide_index=False)
st.caption("QLIKE = mean(log σ² + r²/σ²); lower is better (Patton 2011).")

st.subheader(f"{1 - alpha:.0%} one-day VaR / ES backtest")
bt = {m: vars(vol.backtest_var(r, fc, alpha)) for m, fc in {**fcs, "EWMA (normal)": ewma}.items()}
bdf = pd.DataFrame(bt).T[["n", "exceedances", "rate", "kupiec_lr", "kupiec_p", "ind_lr", "ind_p", "es_ratio", "es_t_p"]]
show_frame(bdf.style.format({"n": "{:.0f}", "exceedances": "{:.0f}", "rate": "{:.2%}", "kupiec_lr": "{:.2f}",
                             "kupiec_p": "{:.4f}", "ind_lr": "{:.2f}", "ind_p": "{:.3f}", "es_ratio": "{:.3f}",
                             "es_t_p": "{:.3f}"}), hide_index=False)
st.caption("Kupiec POF tests whether the exceedance rate equals α. Christoffersen tests whether exceedances are "
           "independent. ES ratio is realised / predicted loss on exceedance days (1 = calibrated).")

m = st.selectbox("Model", list(fcs))
ve = vol.var_es(fcs[m], alpha)
loss = -r.reindex(ve.index)
hit = loss > ve["VaR"]
f2 = go.Figure()
f2.add_trace(go.Scatter(x=loss.index, y=-loss, name="Daily return %", mode="lines", line=dict(color="#8a93a0")))
f2.add_trace(go.Scatter(x=ve.index, y=-ve["VaR"], name="−VaR", line=dict(color="#9b2c2c")))
f2.add_trace(go.Scatter(x=ve.index, y=-ve["ES"], name="−ES", line=dict(color="#1c2430", dash="dot")))
f2.add_trace(go.Scatter(x=loss.index[hit], y=-loss[hit], mode="markers", name="Exceedance",
                        marker=dict(color="#9b2c2c", size=6)))
st.plotly_chart(style_fig(f2, height=360, title=f"{m}: returns, VaR, and ES"), width="stretch")

st.subheader("Full-sample GJR-GARCH(1,1)-t parameters")
show_frame(full.to_frame("estimate").T.style.format("{:.4f}"), hide_index=False)
st.caption("γ > 0 is the leverage effect: negative shocks raise next-day variance more than positive ones.")
footer()
