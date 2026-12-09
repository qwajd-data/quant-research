"""Quant Research Lab: multipage Streamlit entry point (st.navigation)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Quant Research Lab | Qaseem Wajd", page_icon="📈", layout="wide")

pages = [
    st.Page("app_pages/home.py", title="Overview", icon="🏠", default=True),
    st.Page("app_pages/momentum.py", title="Momentum backtest", icon="🚀", url_path="momentum"),
    st.Page("app_pages/portfolio.py", title="Portfolio optimization", icon="⚖️", url_path="portfolio"),
    st.Page("app_pages/options.py", title="Options pricing", icon="🧮", url_path="options"),
    st.Page("app_pages/volatility.py", title="Volatility & VaR", icon="🌪️", url_path="volatility"),
    st.Page("app_pages/pairs.py", title="Pairs trading", icon="🔗", url_path="pairs"),
    st.Page("app_pages/fx.py", title="FX: carry & trend", icon="💱", url_path="fx"),
]
st.navigation(pages).run()
