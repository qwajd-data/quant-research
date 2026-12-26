import streamlit as st

from app_pages.common import LINKEDIN_URL, REPO_URL, SITE_URL, footer, setup_page
from quantlab import data

setup_page()
st.title("Quant Research Lab")
st.markdown(
    "**Qaseem Wajd**, data scientist, Houston  \n"
    "B.A. Finance, Morehouse College · M.A. Applied Economics, Howard University · "
    "Federal Reserve · Booz Allen Hamilton · Context Labs"
)
st.markdown(f"[GitHub repo]({REPO_URL}) · [Personal site]({SITE_URL}) · [LinkedIn]({LINKEDIN_URL})")
st.write(
    "Six studies on real market data. Each reports in-sample and out-of-sample results, "
    "including cases where the edge does not survive."
)

studies = [
    ("Momentum backtest", "momentum",
     "12-1 cross-sectional momentum on 19 ETFs, costs, walk-forward selection, Newey-West alpha vs SPY."),
    ("Portfolio optimization", "portfolio",
     "Ledoit-Wolf shrinkage, efficient frontier, min-variance, risk parity, monthly out-of-sample comparison."),
    ("Options pricing", "options",
     "Black-Scholes and Greeks, implied vol, antithetic Monte Carlo, CRR binomial American options."),
    ("Volatility & VaR", "volatility",
     "GARCH and GJR-GARCH rolling forecasts on SPY, VaR/ES backtests with Kupiec and Christoffersen tests."),
    ("Pairs trading", "pairs",
     "Engle-Granger screening, OU half-life, z-score rules, rolling formation and trading windows."),
    ("FX: carry & trend", "fx",
     "G10 carry, vol-scaled FX trend, PPP mean reversion, correlations, combined portfolio."),
]
left, right = st.columns(2)
for i, (title, path, blurb) in enumerate(studies):
    with (left if i < 3 else right):
        st.page_link(f"app_pages/{path}.py", label=title)
        st.caption(blurb)

st.subheader("Data")
src = data.sources()
st.markdown(
    f"- **ETF and stock prices:** {src['etf_prices']['source']}, daily, {src['etf_prices']['start']} to "
    f"{src['etf_prices']['end']} (pairs universe from {src['pair_prices']['start']}).\n"
    f"- **Risk-free rate:** {src['rf_tb3ms']['source']}.\n"
    f"- **FX spot:** {src['fx_spot_raw']['source']}, {src['fx_spot_raw']['start']} to {src['fx_spot_raw']['end']}; "
    "quotes are USD per unit of foreign currency.\n"
    f"- **Interest rates:** {src['fx_rates_3m']['source']}. **CPI:** {src['fx_cpi']['source']}.\n"
    f"- Snapshots downloaded {src['downloaded']} and committed under `data/`. "
    "The app makes no network calls. Option-pricing inputs are synthetic."
)
footer()
