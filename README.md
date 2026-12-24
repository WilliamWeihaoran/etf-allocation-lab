# ETF Allocation Lab

Does forecasting risk or ranking ETFs improve a simple portfolio after costs? This Python project compares seven allocation rules using expanding training windows, forward-only predictions and a common execution simulator.

## Run a synthetic example

Python 3.11+ with NumPy and pandas. The demo requires no credentials or market data.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m research.demo
```

## What the historical experiment found

Five ETFs (SPY, QQQ, IWM, XLK, GLD), January 2018 through December 22, 2026. Each model rebalances every fifth session at the open. The table reports medians across five start offsets and the worst closing drawdown. Cash earns zero. Returns include 5 basis points per side.

| Rule | Annual growth | Worst drawdown | Sharpe | Growth at 20 bp |
|---|---:|---:|---:|---:|
| Equal weights, half cash | 7.62% | 14.92% | 0.83 | 7.55% |
| Trailing volatility | 7.13% | 12.11% | 0.87 | 6.84% |
| Ridge volatility | 7.49% | 13.91% | 0.85 | 7.06% |
| Market regime | 6.22% | 11.75% | 0.88 | 5.99% |
| Ridge allocation | 7.02% | 15.64% | 0.75 | 6.13% |
| Gradient boosted stumps | 6.74% | 14.87% | 0.74 | 5.79% |
| Boosting with regime filter | 5.46% | 13.10% | 0.77 | 4.53% |

The regime rule reduced drawdown at the expense of growth. Both learned allocation rules trailed the passive control. These are simulated, repeatedly examined historical results. The synthetic demo tests the mechanics and produces different numbers.

## Research design

- [Volatility](research/run.py) selects a Ridge penalty using the preceding year and excludes incomplete five-session labels before fitting.
- [Allocation](research/allocation.py) forecasts relative open-to-open returns. Ridge and gradient boosting use momentum, volatility and distance from recent highs. The regime rule cuts exposure when volatility is elevated or SPY falls below its moving average.
- [Tests](tests/) perturb future data and check earlier decisions, portfolio constraints, transaction fees and agreement between simulators.

For a historical replay, supply your own adjusted daily bars in `logs/sip_etfs.csv` with columns `symbol,timestamp,open,close`, one row per ETF per trading day from January 2016 through December 22, 2026. Run `python -m research.allocation`. Outputs include local HTML, daily equity, rebalance offsets, paired bootstrap intervals and a run registry. The original study used adjusted Alpaca SIP data. Vendor revisions can affect results.

The study assumes fractional fills at modeled opens and omits taxes and execution delays. Bootstrap intervals do not correct for all prior model searches. The code has no order routing.
