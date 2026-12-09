import streamlit as st

from app_pages.common import LINKEDIN_URL, REPO_URL, SITE_URL, footer
from quantlab import data

st.title("📈 Quant Research Lab")
st.markdown(
    "**Qaseem Wajd**, data scientist (Houston) · B.A. Finance, Morehouse College · M.A. Applied Economics, "
    "Howard University · Federal Reserve · Booz Allen Hamilton · Context Labs  \n"
    f"[GitHub repo]({REPO_URL}) · [Personal site]({SITE_URL}) · [LinkedIn]({LINKEDIN_URL})"
)
st.write(
    "Six self-contained quantitative-research studies on **real market data**, each built to show the "
    "methodology: no look-ahead, transaction costs, walk-forward or out-of-sample validation, and honest results, "
    "including the cases where an edge does not survive out of sample."
)

cols = st.columns(3)
cards = [
    ("🚀 Momentum backtest", "momentum", "12-1 cross-sectional momentum on 19 ETFs, costs, walk-forward "
     "parameter selection, Newey-West alpha/beta vs SPY."),
    ("⚖️ Portfolio optimization", "portfolio", "Ledoit-Wolf shrinkage, efficient frontier, min-variance, "
     "risk parity, monthly out-of-sample horse race."),
    ("🧮 Options pricing", "options", "Black-Scholes and Greeks, implied vol, antithetic Monte Carlo "
     "convergence, CRR binomial tree for American options."),
    ("🌪️ Volatility & VaR", "volatility", "GARCH(1,1) and GJR-GARCH rolling forecasts on SPY, "
     "VaR/ES backtests with Kupiec and Christoffersen tests."),
    ("🔗 Pairs trading", "pairs", "Engle-Granger cointegration screening, OU half-life, z-score rules, "
     "rolling formation/trading windows."),
    ("💱 FX: carry & trend", "fx", "G10 carry (long top-3 / short bottom-3), vol-scaled FX trend, PPP "
     "mean reversion, correlations, combined portfolio."),
]
for i, (title, path, blurb) in enumerate(cards):
    with cols[i % 3]:
        with st.container(border=True):
            st.page_link(f"app_pages/{path}.py", label=title)
            st.caption(blurb)

st.subheader("Data")
src = data.sources()
st.markdown(
    f"- **ETF and stock prices:** {src['etf_prices']['source']}, daily, {src['etf_prices']['start']} to "
    f"{src['etf_prices']['end']} (pairs universe from {src['pair_prices']['start']}).\n"
    f"- **Risk-free rate:** {src['rf_tb3ms']['source']}.\n"
    f"- **FX spot:** {src['fx_spot_raw']['source']}, {src['fx_spot_raw']['start']} to {src['fx_spot_raw']['end']}; "
    "all quotes oriented as **USD per unit of foreign currency**.\n"
    f"- **Interest rates:** {src['fx_rates_3m']['source']}. **CPI:** {src['fx_cpi']['source']}.\n"
    f"- Snapshots downloaded {src['downloaded']} and committed under `data/`, so this app makes no network calls. "
    "Option-pricing inputs are synthetic by design."
)
footer()
