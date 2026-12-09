import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.common import footer
from quantlab import options as op

st.title("🧮 Options pricing")
st.caption("Synthetic inputs (no market option data). Black-Scholes-Merton with dividend yield q.")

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
cols = st.columns(6)
cols[0].metric(f"BS {kind}", f"{price:.4f}")
cols[1].metric("Delta", f"{g.delta:.4f}")
cols[2].metric("Gamma", f"{g.gamma:.5f}")
cols[3].metric("Vega (per 1 vol pt)", f"{g.vega / 100:.4f}")
cols[4].metric("Theta (per day)", f"{g.theta / 365:.4f}")
cols[5].metric("Rho (per 1%)", f"{g.rho / 100:.4f}")
c, p = (price, other) if kind == "call" else (other, price)
st.write(f"Put-call parity check: C − P = {c - p:.6f} vs S·e^(−qT) − K·e^(−rT) = "
         f"{S * np.exp(-q * T) - K * np.exp(-r * T):.6f}")

st.subheader("Greeks across spot")
grid = np.linspace(0.5 * K, 1.5 * K, 121)
gd = pd.DataFrame([{**vars(op.bs_greeks(s, K, T, r, sig, kind, q)), "price": op.bs_price(s, K, T, r, sig, kind, q),
                    "S": s} for s in grid]).set_index("S")
sel = st.multiselect("Show", list(gd.columns), default=["price", "delta", "gamma"])
st.plotly_chart(px.line(gd[sel], facet_row="variable", height=150 * max(len(sel), 1)).update_yaxes(matches=None)
                .for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1])), width="stretch")

st.subheader("Implied volatility solver")
c1, c2 = st.columns(2)
mkt = c1.number_input("Observed option price", 0.0001, 10_000.0, round(price * 1.05, 4))
iv = op.implied_vol(mkt, S, K, T, r, kind, q)
c2.metric("Implied σ (Brent)", "outside no-arbitrage bounds" if np.isnan(iv) else f"{iv:.4%}")

st.subheader("Monte Carlo vs closed form")
conv = pd.DataFrame(op.mc_convergence(S, K, T, r, sig, kind, q))
fig = go.Figure()
for m, colr in [("plain", "#EF553B"), ("antithetic", "#00CC96")]:
    d = conv[conv.method == m]
    fig.add_trace(go.Scatter(x=d.paths, y=d.price, name=m, mode="lines+markers", line=dict(color=colr),
                             error_y=dict(type="data", array=1.96 * d.stderr, visible=True)))
fig.add_hline(y=price, line_dash="dash", annotation_text="Black-Scholes")
fig.update_layout(xaxis_type="log", height=380, xaxis_title="paths", yaxis_title="price ±95% CI",
                  margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, width="stretch")
piv = conv.pivot(index="paths", columns="method", values="stderr")
piv["variance reduction ×"] = (piv["plain"] / piv["antithetic"]) ** 2
st.dataframe(piv.style.format("{:.4f}"), width="stretch")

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
fig2 = px.line(cv, x="steps", y=["European tree", "American tree"], height=320)
fig2.add_hline(y=price, line_dash="dash", annotation_text="BS European")
st.plotly_chart(fig2, width="stretch")
if kind == "put":
    b = pd.DataFrame(op.early_exercise_boundary(K, T, r, sig, q, 300), columns=["t", "S*"])
    if not b.empty:
        st.plotly_chart(px.line(b, x="t", y="S*", title="Early-exercise boundary of the American put "
                                "(exercise when S falls below S*)", height=300), width="stretch")
footer()
