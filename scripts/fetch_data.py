"""Download the real-market-data snapshots committed under ``data/``.

Run once (needs network): ``python scripts/fetch_data.py``. The deployed app
only reads the cached files, so it never touches the network.

Sources
-------
* Yahoo Finance via ``yfinance`` (split/dividend-adjusted daily closes).
* FRED (St. Louis Fed) CSV endpoint for T-bill yields, G10 spot FX,
  OECD 3-month interbank rates and OECD/Eurostat CPI indices.
"""
from __future__ import annotations

import io
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

DATA = Path(__file__).resolve().parents[1] / "data"
END = "2026-12-01"  # exclusive -> last bar 2026-11-30

ETF_UNIVERSE = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
]
PAIR_UNIVERSE = [
    "XOM", "CVX", "COP", "KO", "PEP", "HD", "LOW", "V", "MA", "JPM", "BAC",
    "WFC", "GS", "MS", "UPS", "FDX", "GLD", "GDX", "EWA", "EWC", "MCD", "YUM",
]
FX_SERIES = {  # FRED id -> (currency, quoted as)
    "DEXUSEU": ("EUR", "USD per EUR"), "DEXJPUS": ("JPY", "JPY per USD"),
    "DEXUSUK": ("GBP", "USD per GBP"), "DEXSZUS": ("CHF", "CHF per USD"),
    "DEXCAUS": ("CAD", "CAD per USD"), "DEXUSAL": ("AUD", "USD per AUD"),
    "DEXUSNZ": ("NZD", "USD per NZD"), "DEXNOUS": ("NOK", "NOK per USD"),
    "DEXSDUS": ("SEK", "SEK per USD"),
}
RATE_SERIES = {c: f"IR3TIB01{k}M156N" for c, k in {
    "USD": "US", "EUR": "EZ", "JPY": "JP", "GBP": "GB", "CHF": "CH", "CAD": "CA",
    "AUD": "AU", "NZD": "NZ", "NOK": "NO", "SEK": "SE"}.items()}
CPI_SERIES = {
    "USD": "USACPIALLMINMEI", "EUR": "CP0000EZ19M086NEST", "JPY": "JPNCPIALLMINMEI",
    "GBP": "GBRCPIALLMINMEI", "CHF": "CHECPIALLMINMEI", "CAD": "CANCPIALLMINMEI",
    "AUD": "AUSCPIALLQINMEI", "NZD": "NZLCPIALLQINMEI", "NOK": "NORCPIALLMINMEI",
    "SEK": "SWECPIALLMINMEI",
}


def fred(series_id: str) -> pd.Series:
    """Fetch one FRED series as a float Series indexed by date."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
            s.index = pd.to_datetime(df.iloc[:, 0])
            return s.dropna().rename(series_id)
        except Exception:  # noqa: BLE001 - retry transient network errors
            if attempt == 3:
                raise
            time.sleep(2)
    raise RuntimeError(series_id)


def yahoo(tickers: list[str], start: str) -> pd.DataFrame:
    px = yf.download(tickers, start=start, end=END, auto_adjust=True, progress=False)["Close"]
    px = px[tickers].dropna(how="all").round(4)
    px.index.name = "date"
    return px.astype("float32")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    etf = yahoo(ETF_UNIVERSE, "2004-12-01")
    etf.to_parquet(DATA / "etf_prices.parquet")
    pairs = yahoo(PAIR_UNIVERSE, "2012-01-01")
    pairs.to_parquet(DATA / "pair_prices.parquet")

    rf = fred("TB3MS").loc["2004-01-01":].rename("tb3ms_pct")
    rf.index.name = "date"
    rf.to_csv(DATA / "rf_tb3ms.csv")

    fx = pd.concat([fred(k) for k in FX_SERIES], axis=1).loc["1999-01-01":"2026-11-30"]
    fx.index.name = "date"
    fx.astype("float32").to_parquet(DATA / "fx_spot_raw.parquet")
    rates = pd.concat({c: fred(s) for c, s in RATE_SERIES.items()}, axis=1).loc["1998-01-01":]
    rates.index.name = "date"
    rates.to_csv(DATA / "fx_rates_3m.csv")
    cpi = pd.concat({c: fred(s) for c, s in CPI_SERIES.items()}, axis=1).loc["1997-01-01":]
    cpi.index.name = "date"
    cpi.round(4).to_csv(DATA / "fx_cpi.csv")

    meta = {
        "downloaded": date.today().isoformat(),
        "etf_prices": {"source": "Yahoo Finance (yfinance, auto_adjust=True)",
                       "start": str(etf.index.min().date()), "end": str(etf.index.max().date())},
        "pair_prices": {"source": "Yahoo Finance (yfinance, auto_adjust=True)",
                        "start": str(pairs.index.min().date()), "end": str(pairs.index.max().date())},
        "rf_tb3ms": {"source": "FRED TB3MS (3-month T-bill, secondary market, monthly %)",
                     "end": str(rf.index.max().date())},
        "fx_spot_raw": {"source": "FRED H.10 noon buying rates", "series": FX_SERIES,
                        "start": str(fx.index.min().date()), "end": str(fx.index.max().date())},
        "fx_rates_3m": {"source": "FRED / OECD MEI 3-month interbank rates (% p.a.)",
                        "series": RATE_SERIES,
                        "last_obs": {c: str(rates[c].dropna().index.max().date()) for c in rates}},
        "fx_cpi": {"source": "FRED / OECD MEI CPI (all items) and Eurostat HICP for EUR",
                   "series": CPI_SERIES,
                   "last_obs": {c: str(cpi[c].dropna().index.max().date()) for c in cpi}},
    }
    (DATA / "SOURCES.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
