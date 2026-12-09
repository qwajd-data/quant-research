import numpy as np
import pytest

from quantlab import options as o

CASES = [(100, 100, 1.0, 0.05, 0.2, 0.0), (90, 110, 0.5, 0.03, 0.35, 0.01), (120, 100, 2.0, 0.01, 0.15, 0.02)]


@pytest.mark.parametrize("S,K,T,r,sig,q", CASES)
def test_put_call_parity(S, K, T, r, sig, q):
    c = o.bs_price(S, K, T, r, sig, "call", q)
    p = o.bs_price(S, K, T, r, sig, "put", q)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


def test_textbook_value():
    assert o.bs_price(100, 100, 1, 0.05, 0.2) == pytest.approx(10.4506, abs=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_mc_within_tolerance_of_bs(kind):
    bs = o.bs_price(100, 105, 1.0, 0.04, 0.25, kind)
    mc = o.mc_price(100, 105, 1.0, 0.04, 0.25, kind, n_paths=200_000, seed=11)
    assert abs(mc.price - bs) < 3.5 * mc.stderr
    assert abs(mc.price - bs) / bs < 0.01


def test_antithetic_reduces_standard_error():
    plain = o.mc_price(100, 100, 1, 0.05, 0.2, n_paths=100_000, antithetic=False, seed=3)
    anti = o.mc_price(100, 100, 1, 0.05, 0.2, n_paths=100_000, antithetic=True, seed=3)
    assert anti.stderr < plain.stderr


def test_implied_vol_round_trip():
    for sig in (0.05, 0.2, 0.8):
        p = o.bs_price(100, 95, 0.75, 0.03, sig, "put")
        assert o.implied_vol(p, 100, 95, 0.75, 0.03, "put") == pytest.approx(sig, abs=1e-7)
    assert np.isnan(o.implied_vol(1000.0, 100, 95, 0.75, 0.03))


def test_greeks_match_finite_differences():
    S, K, T, r, s = 100, 100, 1.0, 0.05, 0.2
    g = o.bs_greeks(S, K, T, r, s, "call")
    h = 1e-3
    f = lambda **kw: o.bs_price(**{**dict(S=S, K=K, T=T, r=r, sigma=s), **kw})
    assert g.delta == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-5)
    assert g.gamma == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, abs=1e-3)
    assert g.vega == pytest.approx((f(sigma=s + h) - f(sigma=s - h)) / (2 * h), abs=1e-3)
    assert g.rho == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), abs=1e-3)
    assert g.theta == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), abs=1e-3)


def test_binomial_converges_to_bs_and_american_premium():
    eu = o.binomial_price(100, 100, 1, 0.05, 0.2, "put", steps=1000, american=False)
    assert eu == pytest.approx(o.bs_price(100, 100, 1, 0.05, 0.2, "put"), abs=5e-3)
    am = o.binomial_price(100, 100, 1, 0.05, 0.2, "put", steps=1000, american=True)
    assert am > eu and am == pytest.approx(6.09, abs=0.01)
    # American call on a non-dividend stock is never exercised early
    assert o.binomial_price(100, 100, 1, 0.05, 0.2, "call", steps=800) == pytest.approx(
        o.bs_price(100, 100, 1, 0.05, 0.2), abs=5e-3)
