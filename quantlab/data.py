"""Loaders for the committed real-data snapshots (no network at runtime).

FX orientation: every FX spot series returned by :func:`fx_spot` is quoted as
**USD per one unit of foreign currency**, so a rising value means the foreign
currency appreciated against the dollar and a long position profits.
FRED series quoted as foreign-per-USD (JPY, CHF, CAD, NOK, SEK) are inverted.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

#: FRED series id -> (currency code, True if FRED quotes it foreign-per-USD)
FX_FRED = {
    "DEXUSEU": ("EUR", False), "DEXJPUS": ("JPY", True), "DEXUSUK": ("GBP", False),
    "DEXSZUS": ("CHF", True), "DEXCAUS": ("CAD", True), "DEXUSAL": ("AUD", False),
    "DEXUSNZ": ("NZD", False), "DEXNOUS": ("NOK", True), "DEXSDUS": ("SEK", True),
}
G10 = [c for c, _ in FX_FRED.values()]


@lru_cache(maxsize=None)
def etf_prices() -> pd.DataFrame:
    """Daily adjusted closes for the 19-ETF momentum / allocation universe."""
    return pd.read_parquet(DATA_DIR / "etf_prices.parquet").astype(float)


@lru_cache(maxsize=None)
def pair_prices() -> pd.DataFrame:
    """Daily adjusted closes for the pairs-trading candidate universe."""
    return pd.read_parquet(DATA_DIR / "pair_prices.parquet").astype(float)


@lru_cache(maxsize=None)
def risk_free_monthly() -> pd.Series:
    """Monthly risk-free return (3m T-bill / 12), indexed at month end.

    FRED TB3MS is a monthly average stamped on the 1st; it is moved to the
    end of the same month and used as that month's riskless return.
    """
    s = pd.read_csv(DATA_DIR / "rf_tb3ms.csv", index_col=0, parse_dates=True).iloc[:, 0]
    s.index = s.index + pd.offsets.MonthEnd(0)
    return (s / 100.0 / 12.0).rename("rf")


def risk_free_daily(index: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return aligned to ``index`` (monthly rate / 21)."""
    m = risk_free_monthly()
    per = index.to_period("M")
    mp = m.copy()
    mp.index = mp.index.to_period("M")
    return pd.Series(mp.reindex(per).ffill().to_numpy() / 21.0, index=index, name="rf")


@lru_cache(maxsize=None)
def fx_spot() -> pd.DataFrame:
    """Daily G10 spot rates, USD per foreign unit (see module docstring)."""
    raw = pd.read_parquet(DATA_DIR / "fx_spot_raw.parquet").astype(float)
    out = {}
    for sid, (ccy, invert) in FX_FRED.items():
        s = raw[sid]
        out[ccy] = 1.0 / s if invert else s
    df = pd.DataFrame(out)[G10].dropna(how="all").ffill()
    df.index.name = "date"
    return df


@lru_cache(maxsize=None)
def fx_rates() -> pd.DataFrame:
    """Monthly 3-month interbank rates (% p.a.) at month end, forward-filled.

    OECD stamps a month's average on the 1st; we move it to that month's end
    (the information is known by then). Series that stop early (EUR, GBP end
    2026-01) are carried forward at their last value.
    """
    df = pd.read_csv(DATA_DIR / "fx_rates_3m.csv", index_col=0, parse_dates=True)
    df.index = df.index + pd.offsets.MonthEnd(0)
    return df.ffill()


@lru_cache(maxsize=None)
def fx_cpi() -> pd.DataFrame:
    """Monthly CPI levels at month end (quarterly AUD/NZD forward-filled).

    Not forward-filled past each series' final observation.
    """
    df = pd.read_csv(DATA_DIR / "fx_cpi.csv", index_col=0, parse_dates=True)
    df.index = df.index + pd.offsets.MonthEnd(0)
    df = df.resample("ME").last()
    for c in df:
        last = df[c].last_valid_index()
        df.loc[:last, c] = df.loc[:last, c].ffill()
    return df


def sources() -> dict:
    """Provenance metadata written by ``scripts/fetch_data.py``."""
    return json.loads((DATA_DIR / "SOURCES.json").read_text())


def month_end(prices: pd.DataFrame) -> pd.DataFrame:
    """Last available observation of each calendar month."""
    return prices.resample("ME").last()
