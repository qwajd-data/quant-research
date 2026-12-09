"""European and American option pricing.

Black-Scholes-Merton with continuous dividend yield ``q``; Greeks are
per unit of the underlying (vega per 1.00 vol, theta per year, rho per 1.00
rate). Synthetic inputs only; no market option data is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

Kind = Literal["call", "put"]


def _d1d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> tuple[float, float]:
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, kind: Kind = "call", q: float = 0.0) -> float:
    """Black-Scholes-Merton price of a European option."""
    if T <= 0 or sigma <= 0:
        fwd_intrinsic = S * np.exp(-q * max(T, 0)) - K * np.exp(-r * max(T, 0))
        return float(max(fwd_intrinsic, 0.0) if kind == "call" else max(-fwd_intrinsic, 0.0))
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    if kind == "call":
        return float(S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1))


@dataclass
class Greeks:
    """Analytic Black-Scholes sensitivities."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, kind: Kind = "call", q: float = 0.0) -> Greeks:
    """Closed-form Greeks."""
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    pdf = norm.pdf(d1)
    gamma = np.exp(-q * T) * pdf / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * pdf * np.sqrt(T)
    common = -S * np.exp(-q * T) * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        delta = np.exp(-q * T) * norm.cdf(d1)
        theta = common - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
        rho = K * T * np.exp(-r * T) * norm.cdf(d2)
    else:
        delta = -np.exp(-q * T) * norm.cdf(-d1)
        theta = common + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
    return Greeks(float(delta), float(gamma), float(vega), float(theta), float(rho))


def implied_vol(price: float, S: float, K: float, T: float, r: float, kind: Kind = "call",
                q: float = 0.0, lo: float = 1e-6, hi: float = 5.0) -> float:
    """Implied volatility by Brent's method; NaN if the price violates no-arbitrage bounds."""
    f_lo = bs_price(S, K, T, r, lo, kind, q) - price
    f_hi = bs_price(S, K, T, r, hi, kind, q) - price
    if f_lo * f_hi > 0:
        return float("nan")
    return float(brentq(lambda s: bs_price(S, K, T, r, s, kind, q) - price, lo, hi, xtol=1e-10))


@dataclass
class MCResult:
    """Monte Carlo estimate with its standard error."""

    price: float
    stderr: float
    n_paths: int


def mc_price(S: float, K: float, T: float, r: float, sigma: float, kind: Kind = "call", q: float = 0.0,
             n_paths: int = 100_000, antithetic: bool = True, seed: int | None = 0) -> MCResult:
    """Terminal-value Monte Carlo under GBM, optionally with antithetic variates.

    With antithetics, each standard normal draw ``z`` is paired with ``-z``
    and the pair average is one i.i.d. sample, so the standard error is
    computed on ``n_paths/2`` pair means.
    """
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal(half)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)

    def payoff(zz: np.ndarray) -> np.ndarray:
        st = S * np.exp(drift + vol * zz)
        return np.maximum(st - K, 0.0) if kind == "call" else np.maximum(K - st, 0.0)

    samples = 0.5 * (payoff(z) + payoff(-z)) if antithetic else payoff(z)
    disc = np.exp(-r * T)
    return MCResult(float(disc * samples.mean()), float(disc * samples.std(ddof=1) / np.sqrt(len(samples))),
                    int(half * 2 if antithetic else half))


def mc_convergence(S: float, K: float, T: float, r: float, sigma: float, kind: Kind = "call",
                   q: float = 0.0, sizes: tuple[int, ...] = (500, 1000, 2000, 5000, 10_000, 20_000, 50_000,
                                                             100_000, 200_000), seed: int = 7) -> list[dict]:
    """Price and standard error for plain vs antithetic MC across path counts."""
    rows = []
    for n in sizes:
        for anti in (False, True):
            m = mc_price(S, K, T, r, sigma, kind, q, n, anti, seed)
            rows.append({"paths": n, "method": "antithetic" if anti else "plain", "price": m.price, "stderr": m.stderr})
    return rows


def binomial_price(S: float, K: float, T: float, r: float, sigma: float, kind: Kind = "put", q: float = 0.0,
                   steps: int = 500, american: bool = True) -> float:
    """Cox-Ross-Rubinstein binomial tree (vectorised backward induction)."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0,1); use more steps")
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    st = S * u ** (steps - j) * d**j
    v = np.maximum(st - K, 0.0) if kind == "call" else np.maximum(K - st, 0.0)
    for i in range(steps - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            st = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            ex = np.maximum(st - K, 0.0) if kind == "call" else np.maximum(K - st, 0.0)
            v = np.maximum(v, ex)
    return float(v[0])


def early_exercise_boundary(K: float, T: float, r: float, sigma: float, q: float = 0.0,
                            steps: int = 400) -> list[tuple[float, float]]:
    """Critical stock price below which an American put is exercised, by time."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    S = K
    j = np.arange(steps + 1)
    v = np.maximum(K - S * u ** (steps - j) * d**j, 0.0)
    out = []
    for i in range(steps - 1, -1, -1):
        st = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        cont = disc * (p * v[:-1] + (1 - p) * v[1:])
        ex = np.maximum(K - st, 0.0)
        exercise = (ex > cont) & (ex > 0)
        if exercise.any():
            out.append((i * dt, float(st[exercise].max())))
        v = np.maximum(cont, ex)
    return sorted(out)
