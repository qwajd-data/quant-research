### Momentum

| | CAGR | Vol | Sharpe | Sortino | MaxDD | Alpha(ann) | Alpha t(NW) | Beta | Turnover/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12-1 momentum, top 5 · In-sample 2006-2015 | 11.5% | 13.4% | 0.80 | 1.34 | -21.1% | 6.4% | 1.95 | 0.61 | 2.66 |
| SPY · In-sample 2006-2015 | 7.2% | 15.0% | 0.47 | 0.67 | -50.8% |  |  |  |  |
| 12-1 momentum, top 5 · Out-of-sample 2016-2026 | 11.0% | 13.1% | 0.69 | 1.07 | -15.1% | 0.0% | 0.02 | 0.74 | 2.73 |
| SPY · Out-of-sample 2016-2026 | 14.2% | 15.0% | 0.81 | 1.28 | -23.9% |  |  |  |  |
| Walk-forward (grid re-chosen yearly) · OOS 2011-2026 | 10.2% | 11.9% | 0.74 | 1.17 | -18.4% | 1.0% | 0.50 | 0.64 |  |
| SPY · 2011-2026 | 13.7% | 14.0% | 0.87 | 1.41 | -23.9% |  |  |  |  |

### Portfolio optimization (OOS)

| | CAGR | Vol | Sharpe | MaxDD | Turnover/yr |
|---|---:|---:|---:|---:|---:|
| Equal weight | 8.8% | 12.9% | 0.61 | -39.4% | 0.00 |
| Min-var (sample) | 5.6% | 7.1% | 0.60 | -17.8% | 0.21 |
| Min-var (Ledoit-Wolf) | 5.6% | 7.1% | 0.60 | -17.9% | 0.21 |
| Max-Sharpe (sample) | 6.3% | 9.0% | 0.57 | -24.8% | 1.62 |
| Max-Sharpe (Ledoit-Wolf) | 6.4% | 9.1% | 0.57 | -25.0% | 1.58 |
| Risk parity (LW) | 6.9% | 8.5% | 0.66 | -19.8% | 0.09 |

### Volatility

| | QLIKE | Corr(fwd 21d RV) | VaR99 exceed % | VaR99 Kupiec p | VaR99 Christoffersen p | ES99 ratio | VaR95 exceed % | VaR95 Kupiec p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GARCH(1,1) | 0.71 | 0.58 | 1.6% | 0.00 | 0.03 | 1.01 | 6.9% | 0.00 |
| GJR-GARCH(1,1) | 0.69 | 0.59 | 1.4% | 0.02 | 0.81 | 1.06 | 6.5% | 0.00 |
| EWMA λ=0.94 (normal) | 0.79 | 0.52 | 2.4% | 0.00 | 0.03 | 1.23 | 5.9% | 0.01 |

### Pairs

| | CAGR | Vol | Sharpe | MaxDD | Skew |
|---|---:|---:|---:|---:|---:|
| In-sample (formation data, 5 bps) | 1.7% | 0.9% | 1.77 | -0.9% | 3.79 |
| Out-of-sample (5 bps) | -0.1% | 1.6% | -0.06 | -7.7% | -0.42 |
| Out-of-sample (0 bps) | 0.0% | 1.6% | 0.02 | -6.8% | -0.38 |

### FX

| | CAGR | Vol | Sharpe | MaxDD | Skew | Months |
|---|---:|---:|---:|---:|---:|---:|
| Carry · In-sample | 4.6% | 7.6% | 0.63 | -28.1% | -0.88 | 167 |
| Carry · Out-of-sample | 1.4% | 6.0% | 0.26 | -12.7% | -0.39 | 167 |
| Carry · Full | 3.0% | 6.9% | 0.46 | -28.1% | -0.68 | 334 |
| FX trend · In-sample | 3.2% | 6.9% | 0.49 | -15.9% | 0.01 | 155 |
| FX trend · Out-of-sample | -0.4% | 6.6% | -0.03 | -19.9% | 0.19 | 167 |
| FX trend · Full | 1.3% | 6.7% | 0.22 | -23.2% | 0.10 | 322 |
| PPP reversion · In-sample | 0.4% | 4.4% | 0.11 | -12.3% | 0.65 | 108 |
| PPP reversion · Out-of-sample | -0.0% | 4.2% | 0.01 | -13.7% | 0.06 | 150 |
| PPP reversion · Full | 0.1% | 4.3% | 0.05 | -13.7% | 0.33 | 258 |
| Carry + Trend · In-sample | 6.0% | 8.0% | 0.77 | -19.0% | -0.46 | 131 |
| Carry + Trend · Out-of-sample | 1.2% | 6.6% | 0.21 | -14.3% | -0.23 | 167 |
| Carry + Trend · Full | 3.3% | 7.3% | 0.48 | -19.0% | -0.31 | 298 |

### FX crash 2008

- Carry: crisis max DD -26.3%, worst month -10.5% (2008-10-31)
- FX trend: crisis max DD -6.4%, worst month -2.9% (2009-05-31)
- Carry + Trend: crisis max DD -16.7%, worst month -6.9% (2008-09-30)

### PPP half-lives (years)

EUR 3.0, JPY 3.8, GBP 3.1, CHF 1.9, CAD 3.3, AUD 3.5, NZD 2.8, NOK 5.3, SEK 4.0

### Options

{
 "bs_call": 10.450584,
 "bs_put": 5.573526,
 "mc_200k_antithetic": {
  "price": 10.427611,
  "stderr": 0.023236
 },
 "variance_reduction_200k": 2.004533,
 "american_put_crr_1000": 6.089595,
 "european_put_crr_1000": 5.571527
}
