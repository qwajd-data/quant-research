import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app_pages.common import COLORWAY, footer, setup_page, show_frame, style_fig
from quantlab import options as op

setup_page()
st.title("Options pricing")
st.caption("Synthetic inputs. Black-Scholes-Merton with dividend yield q.")

with st.sidebar:
    st.header("Contract")
    S = st.number_input("Spot S", 1.0, 10_000.0, 100.0)
    K = st.number_input("Strike K", 1.0, 10_000.0, 100.0)
    T = st.slider("Maturity T (years)", 0.05, 3.0, 1.0, 0.05)
    r = st.slider("Risk-free r", 0.0, 0.10, 0.05, 0.005)
    q = st.slider("Dividend yield q", 0.0, 0.08, 0.0, 0.005)
    sig = st.slider("Volatility σ", 0.05, 1.0, 0.20, 0.01)
    kind = st.radio("Type", ["call", "put"], horizontal=True)

price = op.bs_price(S, K, T, r, sig, kind, q)
g = op.bs_greeks(S, K, T, r, sig, kind, q)
other = op.bs_price(S, K, T, r, sig, "put" if kind == "call" else "call", q)
m1, m2, m3 = st.columns(3)
m1.metric(f"BS {kind}", f"{price:.4f}")
m2.metric("Delta", f"{g.delta:.4f}")
m3.metric("Gamma", f"{g.gamma:.5f}")
m4, m5, m6 = st.columns(3)
m4.metric("Vega (per 1 vol pt)", f"{g.vega / 100:.4f}")
m5.metric("Theta (per day)", f"{g.theta / 365:.4f}")
m6.metric("Rho (per 1%)", f"{g.rho / 100:.4f}")
c, p = (price, other) if kind == "call" else (other, price)
st.caption(f"Put-call parity: C − P = {c - p:.6f}; S·e^(−qT) − K·e^(−rT) = "
           f"{S * np.exp(-q * T) - K * np.exp(-r * T):.6f}")

st.subheader("Greeks across spot")
grid = np.linspace(0.5 * K, 1.5 * K, 121)
gd = pd.DataFrame([{**vars(op.bs_greeks(s, K, T, r, sig, kind, q)), "price": op.bs_price(s, K, T, r, sig, kind, q),
                    "S": s} for s in grid]).set_index("S")
sel = st.multiselect("Series", list(gd.columns), default=["price", "delta", "gamma"])
if sel:
    gfig = make_subplots(rows=len(sel), cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for i, col in enumerate(sel, start=1):
        gfig.add_trace(go.Scatter(x=gd.index, y=gd[col], name=col, mode="lines",
                                  line=dict(color=COLORWAY[(i - 1) % len(COLORWAY)])), i, 1)
        gfig.update_yaxes(title_text=col, row=i, col=1)
    gfig.update_xaxes(title_text="Spot", row=len(sel), col=1)
    gfig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(gfig, height=140 * max(len(sel), 1) + 40), width="stretch")
else:
    st.caption("Select at least one series.")

st.subheader("Implied volatility")
c1, c2 = st.columns(2)
mkt = c1.number_input("Observed option price", 0.0001, 10_000.0, round(price * 1.05, 4))
iv = op.implied_vol(mkt, S, K, T, r, kind, q)
c2.metric("Implied σ", "outside no-arbitrage bounds" if np.isnan(iv) else f"{iv:.4%}")

st.subheader("Monte Carlo vs closed form")
conv = pd.DataFrame(op.mc_convergence(S, K, T, r, sig, kind, q))
fig = go.Figure()
for m, colr in [("plain", "#c45c26"), ("antithetic", "#1f4e79")]:
    d = conv[conv.method == m]
    fig.add_trace(go.Scatter(x=d.paths, y=d.price, name=m, mode="lines+markers", line=dict(color=colr),
                             error_y=dict(type="data", array=1.96 * d.stderr, visible=True)))
fig.add_hline(y=price, line_dash="dash", annotation_text="Black-Scholes")
fig.update_layout(xaxis_type="log", xaxis_title="Paths", yaxis_title="Price ± 95% CI")
st.plotly_chart(style_fig(fig, height=360, title="Monte Carlo convergence"), width="stretch")
piv = conv.pivot(index="paths", columns="method", values="stderr")
piv["variance reduction ×"] = (piv["plain"] / piv["antithetic"]) ** 2
show_frame(piv.style.format("{:.4f}"), hide_index=False)

st.subheader("American options: CRR binomial tree")
steps = st.slider("Tree steps", 50, 2000, 500, 50)
am = op.binomial_price(S, K, T, r, sig, kind, q, steps, american=True)
eu = op.binomial_price(S, K, T, r, sig, kind, q, steps, american=False)
c1, c2, c3 = st.columns(3)
c1.metric("American (tree)", f"{am:.4f}")
c2.metric("European (tree)", f"{eu:.4f}", f"{eu - price:+.4f} vs BS")
c3.metric("Early-exercise premium", f"{am - eu:.4f}")
cv = pd.DataFrame({"steps": range(10, 401, 10)})
cv["European tree"] = [op.binomial_price(S, K, T, r, sig, kind, q, n, american=False) for n in cv.steps]
cv["American tree"] = [op.binomial_price(S, K, T, r, sig, kind, q, n, american=True) for n in cv.steps]
fig2 = px.line(cv, x="steps", y=["European tree", "American tree"])
fig2.add_hline(y=price, line_dash="dash", annotation_text="BS European")
fig2.update_layout(xaxis_title="Steps", yaxis_title="Price")
st.plotly_chart(style_fig(fig2, height=300, title="Binomial price vs tree steps"), width="stretch")
if kind == "put":
    b = pd.DataFrame(op.early_exercise_boundary(K, T, r, sig, q, 300), columns=["t", "S*"])
    if not b.empty:
        bfig = px.line(b, x="t", y="S*")
        bfig.update_layout(xaxis_title="Time", yaxis_title="S*", showlegend=False)
        st.plotly_chart(style_fig(bfig, height=280, title="American put early-exercise boundary (exercise if S < S*)"),
                        width="stretch")
footer()
