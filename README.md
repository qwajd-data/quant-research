# Quant Research Lab

**Six quantitative-finance research studies on real market data, with a tested Python package and an interactive Streamlit app.**

By **Qaseem Wajd**, data scientist in Houston. B.A. Finance (Morehouse College), M.A. Applied Economics (Howard University); previously at the Federal Reserve and Booz Allen Hamilton, now at Context Labs.
[Personal site](https://qwajd-data.github.io/) · [LinkedIn](https://www.linkedin.com/in/qaseem-wajd-2083a9164) · [Repository](https://github.com/qwajd-data/quant-research)

> ⚠️ **Disclaimer.** This repository is for research and education only. It is **not investment advice** and not an offer to buy or sell any security. All results are hypothetical backtests on historical data with simplified transaction costs, and they do not predict future returns.

| # | Module | What it shows |
|---|---|---|
| 1 | [`momentum`](quantlab/momentum.py) | 12-1 cross-sectional momentum on 19 ETFs, costs, walk-forward parameter selection, Newey-West alpha/beta |
| 2 | [`portfolio`](quantlab/portfolio.py) | Ledoit-Wolf shrinkage, efficient frontier, min-variance, risk parity, monthly out-of-sample horse race |
| 3 | [`options`](quantlab/options.py) | Black-Scholes and Greeks, implied-vol solver, antithetic Monte Carlo vs closed form, CRR binomial American options |
| 4 | [`volatility`](quantlab/volatility.py) | GARCH(1,1) / GJR-GARCH(1,1)-t rolling forecasts, VaR/ES backtests (Kupiec, Christoffersen) |
| 5 | [`pairs`](quantlab/pairs.py) | Engle-Granger cointegration screening, OU half-life, z-score spread rules, rolling out-of-sample |
| 6 | [`fx`](quantlab/fx.py) | G10 carry (top-3/bottom-3), vol-scaled FX trend, PPP mean reversion, correlations, combined carry+trend |

The main takeaway is the validation process, not any single Sharpe ratio. Every strategy is reported **in-sample vs out-of-sample**, and several edges that look good in-sample shrink or disappear out of sample. The README reports those cases as they came out.

---

## Key results

All numbers are produced by `python scripts/make_report.py` from the committed data snapshots (full output in [`docs/results.md`](docs/results.md) and [`docs/results.json`](docs/results.json)). Sharpe/Sortino use excess returns over 3-month T-bills (FX and pairs are already excess returns, so the hurdle is 0).

### 1. ETF momentum (12-1, hold top 5 of 19, monthly, 10 bps per unit turnover)

| Window | CAGR | Vol | Sharpe | Sortino | Max DD | Alpha (ann.) | Alpha t (NW) | Beta | Turnover/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum, in-sample 2006-2015 | 11.5% | 13.4% | 0.80 | 1.34 | -21.1% | 6.4% | 1.95 | 0.61 | 2.66 |
| SPY, 2006-2015 | 7.2% | 15.0% | 0.47 | 0.67 | -50.8% | | | | |
| Momentum, **out-of-sample 2016-2026** | 11.0% | 13.1% | 0.69 | 1.07 | -15.1% | 0.0% | 0.02 | 0.74 | 2.73 |
| SPY, 2016-2026 | 14.2% | 15.0% | 0.81 | 1.28 | -23.9% | | | | |
| Walk-forward (grid re-chosen every January), 2011-2026 | 10.2% | 11.9% | 0.74 | 1.17 | -18.4% | 1.0% | 0.50 | 0.64 | |
| SPY, 2011-2026 | 13.7% | 14.0% | 0.87 | 1.41 | -23.9% | | | | |

In-sample, momentum's main contribution was **crash avoidance** (max drawdown -21% vs -51% for SPY in 2008), and its alpha was borderline (t = 1.95). After 2016 the alpha is zero: the strategy behaves like a lower-beta (0.74) equity portfolio with smaller drawdowns. The walk-forward run, which re-selects (lookback, skip, top N) from a 24-cell grid using only past data, picked 3-month lookback without skip every year and delivered a Sharpe of 0.74 vs SPY's 0.87.

![Momentum equity curve](docs/img/momentum_equity.png)

### 2. Portfolio optimization (out-of-sample, monthly rebalance 2008-01 to 2026-11)
Inputs come from the trailing 3 years of daily returns. The cap is 35% per asset (risk parity is uncapped), and costs are 5 bps.

| Portfolio | CAGR | Vol | Sharpe | Max DD | Turnover/yr |
|---|---:|---:|---:|---:|---:|
| Equal weight | 8.8% | 12.9% | 0.61 | -39.4% | 0.00 |
| Min-variance (sample Σ) | 5.6% | 7.1% | 0.60 | -17.8% | 0.21 |
| Min-variance (Ledoit-Wolf Σ) | 5.6% | 7.1% | 0.60 | -17.9% | 0.21 |
| Max-Sharpe (sample Σ, trailing μ) | 6.3% | 9.0% | 0.57 | -24.8% | 1.62 |
| Max-Sharpe (Ledoit-Wolf Σ, trailing μ) | 6.4% | 9.1% | 0.57 | -25.0% | 1.58 |
| **Risk parity (Ledoit-Wolf Σ)** | 6.9% | 8.5% | **0.66** | -19.8% | 0.09 |

Estimating μ is the weak link: max-Sharpe has 8× the turnover of min-variance and the lowest Sharpe. Risk-based portfolios cut volatility and drawdown roughly in half. With 756 daily observations for 19 assets the Ledoit-Wolf shrinkage intensity is small (δ ≈ 0.03), so shrunk and sample results are nearly identical. The app lets you shorten the window to see when shrinkage starts to matter.

![Efficient frontier](docs/img/efficient_frontier.png)
![Portfolio OOS](docs/img/portfolio_oos.png)

### 3. Options pricing (synthetic inputs: S = K = 100, T = 1, r = 5%, σ = 20%)

| Quantity | Value |
|---|---:|
| Black-Scholes call / put | 10.4506 / 5.5735 |
| Monte Carlo call, 200k antithetic paths | 10.4276 ± 0.0232 (1 s.e.; BS lies within 1 s.e.) |
| Variance reduction from antithetic variates (ATM call) | 2.0× |
| CRR binomial European put, 1,000 steps | 5.5715 |
| CRR binomial **American** put, 1,000 steps | 6.0896 (early-exercise premium 0.52) |

![MC convergence](docs/img/options_mc_convergence.png)

### 4. Volatility forecasting and VaR backtest (SPY, 4,033 out-of-sample days, 2010-11-16 to 2026-11-30)
The models are refit every 63 days on a rolling 1,500-day window with Student-t innovations.

| Model | QLIKE ↓ | Corr. with next-21d realised vol | 99% VaR exceed. | Kupiec p | Christoffersen p | 99% ES ratio | 95% VaR exceed. | Kupiec p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GARCH(1,1)-t | 0.71 | 0.58 | 1.6% | 0.000 | 0.03 | 1.01 | 6.9% | 0.000 |
| **GJR-GARCH(1,1)-t** | **0.69** | **0.59** | 1.4% | 0.02 | 0.81 | 1.06 | 6.5% | 0.000 |
| EWMA λ = 0.94 (normal) | 0.79 | 0.52 | 2.4% | 0.000 | 0.03 | 1.23 | 5.9% | 0.01 |

GJR-GARCH wins on every forecast metric. Its full-sample γ = 0.24 with α ≈ 0 means the variance response comes almost entirely from negative shocks (the leverage effect). GJR-GARCH also removes exceedance clustering (Christoffersen p = 0.81). But **every model fails Kupiec at 95%**, and only GJR passes at 99% at the 1% level, because post-2010 SPY has fatter left tails than a symmetric t predicts. A natural next step is a skewed-t or filtered historical simulation.

![Volatility and VaR](docs/img/volatility_var.png)

### 5. Pairs trading (14 economically linked pairs, re-screened every 6 months on 2 years, traded 6 months, 2014-01 to 2026-11)

| Window | CAGR | Vol | Sharpe | Max DD | Skew |
|---|---:|---:|---:|---:|---:|
| In-sample (rules applied to formation data) | 1.7% | 0.9% | 1.77 | -0.9% | 3.79 |
| **Out-of-sample**, 5 bps | -0.1% | 1.6% | -0.06 | -7.7% | -0.42 |
| Out-of-sample, 0 bps | 0.0% | 1.6% | 0.02 | -6.8% | -0.38 |

Rules: enter at |z| > 2, exit at |z| < 0.5, stop at |z| > 4. The book holds up to 5 pairs equally weighted, and the spread is measured in log prices. Most often selected: V/MA, EWA/EWC, XOM/CVX, KO/PEP, GLD/GDX; average OU half-life ≈ 13 trading days. The in-sample Sharpe of 1.8 comes almost entirely from **selection bias**: pairs are chosen because they mean-reverted in that window. Out of sample there is no edge, even before costs, which matches the literature on decaying large-cap pairs profits. Screening all 231 combinations instead of the 14 pre-specified pairs produces many more false positives, as the app shows.

![Pairs](docs/img/pairs_walkforward.png)

### 6. Forex: G10 carry, trend, PPP (monthly, 3 bps per unit turnover; in-sample 1999-2012, out-of-sample 2013-2026)

| Strategy | Window | CAGR | Vol | Sharpe | Max DD | Skew |
|---|---|---:|---:|---:|---:|---:|
| Carry (long top-3 / short bottom-3 by rate differential) | In-sample | 4.6% | 7.6% | 0.63 | -28.1% | -0.88 |
| | **Out-of-sample** | 1.4% | 6.0% | 0.26 | -12.7% | -0.39 |
| FX trend (12-month TSMOM, 10% vol target per currency) | In-sample | 3.2% | 6.9% | 0.49 | -15.9% | 0.01 |
| | **Out-of-sample** | -0.4% | 6.6% | -0.03 | -19.9% | 0.19 |
| PPP reversion (60-month real-rate z-score) | In-sample (2004-2012) | 0.4% | 4.4% | 0.11 | -12.3% | 0.65 |
| | **Out-of-sample** (to 2025-06) | 0.0% | 4.2% | 0.01 | -13.7% | 0.06 |
| **Carry + Trend** (50/50 after vol-scaling each to 10%) | In-sample (2002-2012) | 6.0% | 8.0% | 0.77 | -19.0% | -0.46 |
| | **Out-of-sample** | 1.2% | 6.6% | 0.21 | -14.3% | -0.23 |

**Crash risk.** In the 2008 window (2008-01 to 2009-06), carry's drawdown was **-26.3%**, with its worst month at -10.5% in October 2008. Trend lost only 6.4% over the same window. Carry and trend are close to uncorrelated (ρ = -0.07), so the blend cut the 2008 drawdown to -16.7% and has the best in-sample Sharpe. Carry has a 0.53 correlation with SPY, which makes it a risk-on trade.
**PPP.** Real exchange rates do mean-revert, but slowly. AR(1) half-lives are EUR 3.0, JPY 3.8, GBP 3.1, CHF 1.9, CAD 3.3, AUD 3.5, NZD 2.8, NOK 5.3, SEK 4.0 years, matching Rogoff's (1996) 3-5 year "PPP puzzle". The signal is too slow to trade monthly.
**Out-of-sample.** All FX premia were much weaker after 2012, a well-documented regime of compressed G10 rate differentials (near-zero policy rates through 2021).

![FX strategies](docs/img/fx_strategies.png)
![FX correlations](docs/img/fx_correlations.png)

---

## Methodology

**Look-ahead bias controls (tested).**
- Every signal is dated at a month-end (or day-end) *t* and uses only data ≤ *t*. Positions earn the return of *t+1* (`weights.shift(1) * returns`).
- Unit tests perturb all prices after a cutoff and assert that every weight and return before the cutoff is unchanged: momentum, portfolio, carry, GARCH forecasts.
- Walk-forward parameter selection uses only strategy returns realised before each test year.
- GARCH parameters are re-estimated on a trailing window. Between refits, the conditional variance is filtered forward with frozen parameters, so σ_t uses returns only up to t-1.
- Pairs hedge ratios, spread mean/std and half-lives are estimated on the formation window and frozen for trading.
- CPI is lagged two months for PPP (publication delay). FRED/OECD monthly rate averages are treated as known at the end of their own month.

**Momentum.**
- Signal: return from *t-12* to *t-1* (skips the last month's short-term reversal).
- Portfolio: equal-weight the top N, with costs charged per unit of one-way turnover.
- Alpha/beta: OLS of strategy excess returns on SPY excess returns, with Newey-West HAC errors and the lag rule ⌊4(n/100)^(2/9)⌋.

**Portfolio.**
- Covariance: Ledoit-Wolf shrinkage toward a scaled identity (scikit-learn).
- Optimizers: long-only SLSQP for min-variance, max-Sharpe and the efficient frontier.
- Risk parity: equal risk contributions via the convex Spinu (2013) formulation, solved with L-BFGS-B.

**Options.**
- Pricing: Black-Scholes-Merton with dividend yield, and analytic Greeks checked against finite differences in tests.
- Implied volatility: Brent's method.
- Monte Carlo: GBM terminal sampling. The antithetic standard error is computed on the pair means.
- Binomial: CRR tree, vectorised backward induction, with an early-exercise check at every node.

**Volatility.**
- Models: `arch` constant-mean GARCH(1,1) and GJR-GARCH(1,1) with Student-t errors.
- VaR/ES: standardized-t quantiles and the closed-form t expected shortfall.
- Backtests: Kupiec POF (unconditional coverage), Christoffersen independence, and a McNeil-Frey style ES residual test.
- Loss function: QLIKE = mean(log σ² + r²/σ²).

**Pairs.**
- Cointegration: Engle-Granger (statsmodels `coint`), testing both orderings and keeping the lower p-value.
- Filters: p ≤ 0.05, positive hedge ratio, half-life between 1 and 60 days.
- Half-life: ln 2 / κ, where κ = -ln(1+b) comes from Δs_t = a + b·s_{t-1}.

**FX.**
- Quotes: every spot rate is **USD per 1 unit of foreign currency**. FRED's JPY, CHF, CAD, NOK and SEK series (quoted per USD) are inverted. A long position is long the foreign currency.
- Excess return: `S[t+1]/S[t] − 1 + (i_f[t] − i_US[t]) / 1200`, i.e. spot change plus carry (the CIP forward discount).
- Carry: dollar-neutral, ±1/3 per leg.
- Trend: sign of 12-month excess return, scaled by ex-ante EWMA vol (60-day centre of mass) to a 10% target, with leverage capped at 3×.
- Combined: 50/50 after scaling each leg by its trailing 36-month vol (causal).

## Data

All data is real and downloaded once by [`scripts/fetch_data.py`](scripts/fetch_data.py) on 2026-12-08. The snapshots are committed under [`data/`](data) (about 1.5 MB), so the app never calls the network. Provenance is in [`data/SOURCES.json`](data/SOURCES.json).

| File | Source | Coverage |
|---|---|---|
| `etf_prices.parquet` | Yahoo Finance via `yfinance` (split/dividend adjusted): SPY QQQ IWM EFA EEM TLT IEF LQD GLD VNQ XLB XLE XLF XLI XLK XLP XLU XLV XLY | daily 2004-12-01 to 2026-11-30 |
| `pair_prices.parquet` | Yahoo Finance: XOM CVX COP KO PEP HD LOW V MA JPM BAC WFC GS MS UPS FDX GLD GDX EWA EWC MCD YUM | daily 2012-01-03 to 2026-11-30 |
| `rf_tb3ms.csv` | FRED `TB3MS` 3-month T-bill | monthly 2004-01 to 2026-11 |
| `fx_spot_raw.parquet` | FRED H.10: `DEXUSEU DEXJPUS DEXUSUK DEXSZUS DEXCAUS DEXUSAL DEXUSNZ DEXNOUS DEXSDUS` | daily 1999-01-04 to 2026-11-30 |
| `fx_rates_3m.csv` | FRED/OECD `IR3TIB01{US,EZ,JP,GB,CH,CA,AU,NZ,NO,SE}M156N` 3-month interbank | monthly; EUR & GBP end 2026-01 (carried forward), JPY starts 2002-04 |
| `fx_cpi.csv` | FRED/OECD `{USA,JPN,GBR,CHE,CAN,NOR,SWE}CPIALLMINMEI`, `{AUS,NZL}CPIALLQINMEI` (quarterly), Eurostat HICP `CP0000EZ19M086NEST` | to 2025-01/06; JPY ends 2021-06 |

Option-pricing inputs are synthetic by design; no option market data is used.

## Limitations

- **Selection and survivorship.** The ETF and stock universes were chosen with 2026 hindsight; delisted or failed names are absent.
- **Costs.** Costs are flat bps per unit turnover, with no market impact, borrow fees for shorts, financing spreads, or bid-ask on FX forwards. FX carry uses interbank rates as a proxy for forward points.
- **Data quirks.** FRED H.10 rates are New York noon fixes, not tradable closes. OECD rate series are monthly averages, and some end early (carried forward).
- **Small samples.** ~11-14 years per split means Sharpe ratio standard errors are about ±0.3. Most in-sample/out-of-sample differences here are not statistically decisive.
- **Simplified models.** Single-regime GARCH, a symmetric t, and no intraday data. Black-Scholes assumes constant volatility.

## Run it

```bash
git clone https://github.com/qwajd-data/quant-research.git && cd quant-research
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # app only
streamlit run streamlit_app.py           # http://localhost:8501

pip install -r requirements-dev.txt      # tests, charts, data refresh
pytest -q                                # 48 tests incl. Streamlit AppTest of every page
python scripts/make_report.py            # regenerates docs/results.* and docs/img/*.png
python scripts/fetch_data.py             # optional: re-download data (needs network)
```

**Deploy (Streamlit Community Cloud):** repo `qwajd-data/quant-research`, branch `main`, main file `streamlit_app.py`, Python 3.12, no secrets needed. The heaviest page (portfolio OOS) takes about 10-20 s on first load and is cached afterwards. Measured peak memory after visiting every page: about 380 MB RSS.

```
quantlab/            library: metrics, data, momentum, portfolio, options, volatility, pairs, fx
app_pages/           one Streamlit page per module (+ shared helpers)
streamlit_app.py     st.navigation entry point
tests/               pytest unit tests + AppTest smoke tests
scripts/             fetch_data.py, make_report.py, screenshots.py
data/                cached real-data snapshots + SOURCES.json
docs/                results.md / results.json and PNG charts
```

## License

[MIT](LICENSE) © 2026 Qaseem Wajd. Research only; not investment advice.
