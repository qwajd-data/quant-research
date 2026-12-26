"""Shared helpers for the Streamlit pages."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

from quantlab import metrics

REPO_URL = "https://github.com/qwajd-data/quant-research"
SITE_URL = "https://qwajd-data.github.io/"
LINKEDIN_URL = "https://www.linkedin.com/in/qaseem-wajd-2083a9164"
DISCLAIMER = ("Research and education only. Not investment advice. Backtests are hypothetical, "
              "use historical data and simplified costs, and do not predict future results.")

PCT_COLS = {"CAGR", "Vol", "MaxDD", "Alpha(ann)", "Crisis MaxDD", "Worst month"}
PERF_COLS = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Turnover/yr"]
COLORWAY = ["#1f4e79", "#c45c26", "#3d6b58", "#6b5b8c", "#4a5562", "#2a7f9e"]
CSS_PATH = Path(__file__).resolve().parents[1] / ".streamlit" / "app.css"


def setup_page() -> None:
    """Inject shared layout CSS. Call once at the top of every page."""
    st.html(f"<style>{CSS_PATH.read_text()}</style>")


def footer() -> None:
    st.divider()
    st.caption(f"{DISCLAIMER}  \n[Code on GitHub]({REPO_URL}) · [Qaseem Wajd]({SITE_URL}) · "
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


def _show_stats_frame(df: pd.DataFrame) -> None:
    config = {c: st.column_config.TextColumn(alignment="right") for c in df.columns}
    st.dataframe(df, width="stretch", column_config=config, hide_index=False)


def show_frame(data, *, hide_index: bool = True, height: int | None = None) -> None:
    """Render a dataframe with right-aligned numeric columns."""
    df = data.data if hasattr(data, "data") else data
    config = {}
    for c in df.columns:
        series = df[c]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            config[str(c)] = st.column_config.NumberColumn(alignment="right")
    kwargs: dict = {"width": "stretch", "hide_index": hide_index}
    if config:
        kwargs["column_config"] = config
    if height is not None:
        kwargs["height"] = height
    st.dataframe(data, **kwargs)


def show_stats(stats: dict[str, dict[str, float]], *, split_wide: bool = False) -> None:
    """Render a results table. Wide momentum tables split so laptop widths stay readable."""
    df = stats_table(stats)
    if split_wide and len(df.columns) > 7:
        perf = [c for c in PERF_COLS if c in df.columns]
        rest = [c for c in df.columns if c not in perf]
        _show_stats_frame(df[perf])
        if rest:
            st.caption("Factor exposure and sample length")
            _show_stats_frame(df[rest])
        return
    _show_stats_frame(df)


def _plain_title(text: str | None) -> str | None:
    if not text:
        return None
    return str(text).replace("<b>", "").replace("</b>", "").strip() or None


def _legend_needed(fig: go.Figure) -> bool:
    if fig.layout.showlegend is False:
        return False
    named = 0
    for trace in fig.data:
        if getattr(trace, "showlegend", True) is False:
            continue
        if getattr(trace, "name", None):
            named += 1
    return named >= 2


def style_fig(fig: go.Figure, *, height: int | None = None, title: str | None = None) -> go.Figure:
    existing = fig.layout.title.text if fig.layout.title and fig.layout.title.text else None
    final_title = _plain_title(title if title is not None else existing)
    show_legend = _legend_needed(fig)
    n_named = sum(1 for t in fig.data if getattr(t, "showlegend", True) is not False and getattr(t, "name", None))
    bottom = 48 if not show_legend else (96 if n_named > 4 else 72)
    layout = dict(
        template="plotly_white",
        colorway=COLORWAY,
        font=dict(family="Source Sans Pro, sans-serif", size=13, color="#1c2430"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=52, r=56, t=40 if final_title else 16, b=bottom),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, xanchor="left",
                    bgcolor="rgba(0,0,0,0)", title_text=""),
        hovermode="closest",
        showlegend=show_legend,
    )
    if height is not None:
        layout["height"] = height
    if final_title:
        layout["title"] = dict(text=final_title, x=0, xanchor="left",
                               font=dict(size=15, color="#1c2430", family="Source Sans Pro, sans-serif"))
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=True, gridcolor="#e6eaef", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e6eaef", zeroline=False)
    return fig


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def channel(c: float) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(x) for x in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(l1: float, l2: float) -> float:
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _heatmap_label_color(value: float) -> str:
    """Pick ink, black, or white so correlation labels meet WCAG AA on RdBu_r cells."""
    rgb_str = pc.sample_colorscale("RdBu_r", [(value + 1) / 2])[0]
    nums = tuple(float(x) for x in rgb_str[rgb_str.find("(") + 1:rgb_str.find(")")].split(",")[:3])
    cell_l = _relative_luminance(nums)
    candidates = (
        ("#1c2430", _relative_luminance((28, 36, 48))),
        ("#000000", _relative_luminance((0, 0, 0))),
        ("#ffffff", _relative_luminance((255, 255, 255))),
    )
    passing = [(hex_color, _contrast_ratio(cell_l, lum)) for hex_color, lum in candidates
               if _contrast_ratio(cell_l, lum) >= 4.5]
    if passing:
        # Prefer the house ink when it already meets AA; otherwise the higher-contrast fallback.
        ink = next((item for item in passing if item[0] == "#1c2430"), None)
        return ink[0] if ink else max(passing, key=lambda item: item[1])[0]
    return max(candidates, key=lambda item: _contrast_ratio(cell_l, item[1]))[0]


def style_heatmap(fig: go.Figure, *, height: int, title: str) -> go.Figure:
    """Correlation heatmap with cell labels that keep WCAG contrast on the diverging scale."""
    fig = style_fig(fig, height=height, title=title)
    fig.update_layout(showlegend=False, margin=dict(l=52, r=72, t=40, b=48),
                      coloraxis_colorbar=dict(thickness=12, len=0.78, outlinewidth=0))
    heat = fig.data[0]
    z, xs, ys = heat.z, list(heat.x), list(heat.y)
    fig.update_traces(text=None, selector=dict(type="heatmap"))
    for i, row in enumerate(z):
        for j, value in enumerate(row):
            v = float(value)
            fig.add_annotation(
                x=xs[j], y=ys[i], text=f"{v:.2f}", showarrow=False,
                font=dict(size=11, color=_heatmap_label_color(v)),
            )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def equity_fig(series: dict[str, pd.Series], title: str, log: bool = True, split: str | None = None) -> go.Figure:
    fig = go.Figure()
    for name, r in series.items():
        eq = metrics.equity_curve(r)
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name, mode="lines"))
    if split:
        fig.add_vline(x=pd.Timestamp(split), line_dash="dash", line_color="#8a93a0")
        fig.add_annotation(x=pd.Timestamp(split), y=1, yref="paper", text="Out-of-sample", showarrow=False,
                           xanchor="left", font=dict(color="#5b6570", size=12))
    fig.update_layout(yaxis_type="log" if log else "linear", yaxis_title="Growth of $1")
    return style_fig(fig, height=420, title=title)


def drawdown_fig(series: dict[str, pd.Series], title: str = "Drawdown") -> go.Figure:
    fig = go.Figure()
    for name, r in series.items():
        dd = metrics.drawdown(r)
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=name, mode="lines", fill="tozeroy"))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Drawdown")
    return style_fig(fig, height=280, title=title)
