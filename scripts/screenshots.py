"""Full-page screenshot of every app page (dev only; needs playwright + Chrome).

Usage: python scripts/screenshots.py http://localhost:8501 ../quant-research-screenshots
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../quant-research-screenshots")
OUT.mkdir(parents=True, exist_ok=True)
PAGES = [("01-overview", "", "Quant Research Lab"), ("02-momentum", "momentum", "Walk-forward validation"),
         ("03-portfolio", "portfolio", "Out-of-sample comparison"), ("04-options", "options", "American options"),
         ("05-volatility", "volatility", "Full-sample GJR"), ("06-pairs", "pairs", "Walk-forward: re-screen"),
         ("07-fx", "fx", "PPP: real exchange rates")]

with sync_playwright() as p:
    try:
        b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    except Exception:
        b = p.chromium.launch(args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1440, "height": 1000})
    for name, path, wait_text in PAGES:
        page.goto(f"{URL}/{path}")
        page.wait_for_selector(f"text={wait_text}", timeout=180000)
        page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180000)
        page.wait_for_timeout(4000)
        errs = page.locator("[data-testid='stException']").count()
        page.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
        # tall capture of the main scroll container
        h = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]')?.scrollHeight || 1000")
        page.set_viewport_size({"width": 1440, "height": min(int(h) + 50, 9000)})
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / f"{name}-full.png"), full_page=True)
        page.set_viewport_size({"width": 1440, "height": 1000})
        print("saved", name, "exceptions:", errs)
    b.close()
