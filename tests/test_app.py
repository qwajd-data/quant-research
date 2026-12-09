"""Smoke-test every Streamlit page with AppTest (no browser, no network)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["home", "momentum", "portfolio", "options", "volatility", "pairs", "fx"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exceptions(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    at.switch_page(f"app_pages/{page}.py")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) >= 1
