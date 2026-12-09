"""Shared helpers for the Streamlit pages."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlab import metrics

REPO_URL = "https://github.com/qwajd-data/quant-research"
SITE_URL = "https://qwajd-data.github.io/"
LINKEDIN_URL = "https://www.linkedin.com/in/qaseem-wajd-2083a9164"
DISCLAIMER = ("Research and education only. Not investment advice. Backtests are hypothetical, "
              "use historical data and simplified costs, and do not predict future results.")

PCT_COLS = {"CAGR", "Vol", "MaxDD", "Alpha(ann)", "Crisis MaxDD", "Worst month"}


def footer() -> None:
    st.divider()
    st.caption(f"⚠️ {DISCLAIMER}  \n[Code on GitHub]({REPO_URL}) · [Qaseem Wajd]({SITE_URL}) · "
               f"[LinkedIn]({LINKEDIN_URL})")


def stats_table(stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Format a {name: summary} dict for display."""
    df = pd.DataFrame(stats).T.apply(pd.to_numeric, errors="coerce")
    out = df.copy().astype(object)
    for c in df.columns:
        if c in PCT_COLS:
            out[c] = df[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
        elif c in {"Months", "Periods"}:
            out[c] = df[c].map(lambda v: f"{v:.0f}" if pd.notna(v) else "")
        else:
            out[c] = df[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
    return out


def equity_fig(series: dict[str, pd.Series], title: str, log: bool = True, split: str | None = None) -> go.Figure:
    fig = go.Figure()
    for name, r in series.items():
        eq = metrics.equity_curve(r)
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name, mode="lines"))
    if split:
        fig.add_vline(x=pd.Timestamp(split), line_dash="dash", line_color="gray")
        fig.add_annotation(x=pd.Timestamp(split), y=1, yref="paper", text="out-of-sample →", showarrow=False,
                           xanchor="left", font=dict(color="gray"))
    fig.update_layout(title=title, height=420, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h"),
                      yaxis_type="log" if log else "linear", yaxis_title="Growth of $1")
    return fig


def drawdown_fig(series: dict[str, pd.Series], title: str = "Drawdown") -> go.Figure:
    fig = go.Figure()
    for name, r in series.items():
        dd = metrics.drawdown(r)
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=name, mode="lines", fill="tozeroy"))
    fig.update_layout(title=title, height=280, margin=dict(l=10, r=10, t=50, b=10), yaxis_tickformat=".0%",
                      legend=dict(orientation="h"))
    return fig
