import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.common import footer
from quantlab import data, volatility as vol

st.title("🌪️ Volatility forecasting & VaR backtest")
st.caption("SPY daily log returns. Student-t GARCH(1,1) and GJR-GARCH(1,1) via `arch`, refit on a rolling window.")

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
fig.add_trace(go.Scatter(x=rv.index, y=rv.values, name="Realised vol, next 21d", line=dict(color="lightgray")))
for m, fc in {**fcs, "EWMA λ=0.94": ewma}.items():
    fig.add_trace(go.Scatter(x=fc.index, y=fc["sigma"] * np.sqrt(252), name=m, mode="lines"))
fig.update_layout(height=420, yaxis_title="annualised vol (%)", margin=dict(l=10, r=10, t=30, b=10),
                  legend=dict(orientation="h"))
st.plotly_chart(fig, width="stretch")

st.subheader("Forecast accuracy (one-day-ahead, out-of-sample)")
acc = {m: vol.forecast_losses(r, fc["sigma"]) for m, fc in {**fcs, "EWMA λ=0.94": ewma}.items()}
st.dataframe(pd.DataFrame(acc).T.style.format("{:.3f}"), width="stretch")
st.caption("QLIKE = mean(log σ² + r²/σ²), lower is better (Patton 2011, robust to noisy proxies).")

st.subheader(f"{1 - alpha:.0%} one-day VaR / ES backtest")
bt = {m: vars(vol.backtest_var(r, fc, alpha)) for m, fc in {**fcs, "EWMA (normal)": ewma}.items()}
bdf = pd.DataFrame(bt).T[["n", "exceedances", "rate", "kupiec_lr", "kupiec_p", "ind_lr", "ind_p", "es_ratio", "es_t_p"]]
st.dataframe(bdf.style.format({"n": "{:.0f}", "exceedances": "{:.0f}", "rate": "{:.2%}", "kupiec_lr": "{:.2f}",
                               "kupiec_p": "{:.4f}", "ind_lr": "{:.2f}", "ind_p": "{:.3f}", "es_ratio": "{:.3f}",
                               "es_t_p": "{:.3f}"}), width="stretch")
st.caption("Kupiec POF: H0 exceedance rate = α. Christoffersen: H0 exceedances are independent. ES ratio = realised / "
           "predicted loss on exceedance days (1 = calibrated); es_t_p is a one-sided McNeil-Frey style t-test.")

m = st.selectbox("Model to plot", list(fcs))
ve = vol.var_es(fcs[m], alpha)
loss = -r.reindex(ve.index)
hit = loss > ve["VaR"]
f2 = go.Figure()
f2.add_trace(go.Scatter(x=loss.index, y=-loss, name="daily return %", mode="lines", line=dict(color="lightgray")))
f2.add_trace(go.Scatter(x=ve.index, y=-ve["VaR"], name="−VaR", line=dict(color="crimson")))
f2.add_trace(go.Scatter(x=ve.index, y=-ve["ES"], name="−ES", line=dict(color="black", dash="dot")))
f2.add_trace(go.Scatter(x=loss.index[hit], y=-loss[hit], mode="markers", name="exceedance", marker=dict(color="red")))
f2.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
st.plotly_chart(f2, width="stretch")

st.subheader("Full-sample GJR-GARCH(1,1)-t parameters")
st.dataframe(full.to_frame("estimate").T.style.format("{:.4f}"), width="stretch")
st.caption("γ > 0 is the leverage effect: negative shocks raise next-day variance more than positive ones.")
footer()
