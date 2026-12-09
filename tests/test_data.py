import pandas as pd

from quantlab import data


def test_snapshots_exist_and_are_small():
    total = sum(f.stat().st_size for f in data.DATA_DIR.iterdir() if f.is_file())
    assert total < 5_000_000


def test_date_ranges_and_no_gaps():
    etf = data.etf_prices()
    assert etf.index.min() <= pd.Timestamp("2004-12-31") and etf.index.max() >= pd.Timestamp("2026-11-27")
    assert etf.notna().all().all()
    assert data.risk_free_monthly().between(-0.001, 0.01).all()
    assert set(data.sources()) >= {"etf_prices", "fx_spot_raw", "fx_rates_3m"}
