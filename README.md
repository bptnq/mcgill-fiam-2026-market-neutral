# Market-Neutral US Equity Strategy - McGill-FIAM Asset Management Hackathon 2026 (Finalist)

Python research and backtesting code built by **Team Opsilon** for the final round of the
McGill-FIAM Asset Management Hackathon (Montréal, October 28-29, 2026).

The retained model, **f-271**, is a 271-position long/short book (136 longs, 135 shorts) on US equities,
ranked by machine learning on 147 stock characteristics and built to be beta- and style-neutral.

## Results (out-of-sample test, January 2021 - August 2026, $1bn initial capital, net of costs)

| Metric | f-271 | S&P 500 |
|---|---|---|
| Annual return (net) | 12.12% | 15.5% |
| Volatility | 9.21% | 16.7% |
| Sharpe ratio (net) | **0.96** | 0.73 |
| Max drawdown | **10.9%** | 24.5% |
| Realized beta to S&P 500 | **-0.04** | 1.00 |
| Ending value of $1bn | $1.934bn | $2.209bn |

- Information ratio vs. 3M T-bills + 4%: **0.53** net (0.69 before costs; 0.51 under a conservative flat-borrow schedule).
- Alpha vs. S&P 500: 9.34 pp per year (standard error 4.03).
- Attribution on 14 Arcana factors: 6.3 of the 10.3 annual return points before costs are stock-specific.
- Costs modeled explicitly: spread, commission, market impact and borrow (1.5 annual points in total).

![Cumulative active return](figures/s10_fig1_active_return.png)

## Method

1. **Signal** - three annually re-estimated Ridge regressions (walk-forward: training, then two validation years,
   then one test year) rank stocks on 147 characteristics, each transformed into a cross-sectional rank every month.
   The forecast averages the newest vintage with the two previous frozen estimates.
2. **Portfolio construction** - monthly formation, beta and four style exposures controlled at formation,
   equal risk budgets with a 252-session Ledoit-Wolf covariance, 5% single-name cap, $500m market-cap floor
   on shorts, positions capped at 25% of average daily volume, execution in three tranches.
3. **Backtest** - daily simulation of a compounding $1bn fund with point-in-time data alignment,
   delisting handling and a dated cost and borrow model.
4. **Robustness** - leakage tests on every join, factor attribution, capacity analysis ($1bn to $10bn),
   cost stress tests, deflated Sharpe ratio, and a register of every variant tested
   (alternative data from Carbon Arc, SEC EDGAR filings, 8-K events, residual momentum, ensembles).

| Alpha decay | Walk-forward design | Risk / return |
|---|---|---|
| ![](figures/s03_alpha_decay.png) | ![](figures/s05_walk_forward.png) | ![](figures/s09_risk_return.png) |

| Rolling beta | Cost waterfall | Capacity |
|---|---|---|
| ![](figures/s07_rolling_beta.png) | ![](figures/s12_cost_waterfall.png) | ![](figures/s13_capacity.png) |

## Code map (`src/kit/`)

| Module | Role |
|---|---|
| `pipeline.py` | End-to-end run: data -> model -> validation tuning -> backtests -> report |
| `donnees.py` | Columnar data loading with point-in-time rules |
| `modele.py`, `ridge_moyenne.py`, `modeles_lineaires.py` | Ridge models, rank transforms, vintage averaging |
| `portefeuille.py`, `optimisation*.py`, `beta_vise.py` | Book construction: forecasts -> target weights under constraints |
| `couts.py` | Spread, commission, impact and borrow cost model |
| `backtest.py` | Daily compounding fund simulation |
| `attribution.py`, `neutralite_arcana.py` | Factor and stock-specific return attribution |
| `controles.py`, `verifications.py` | Leakage tests and hard-constraint checks |
| `sharpe_deflate.py` | Deflated Sharpe ratio |
| `carbon_arc*.py`, `edgar.py`, `evenements_8k.py` | Alternative-data and filings signals tested |
| `tests/` | 80+ pytest files |

Comments and identifiers are in French (the team worked in French).

```bash
uv sync
PYTHONPATH=src uv run python -m kit.pipeline --modele f-271
PYTHONPATH=src uv run python -m kit.verifications
```

**Data is not included**: the competition datasets and the Carbon Arc alternative data are licensed
to participants only. The code is shared to show the methodology.

## Caveats

f-271 was retained after its test result had been seen, and its stock-specific return was negative
in 2022 and 2024. These results come from a competition backtest, not live trading.
