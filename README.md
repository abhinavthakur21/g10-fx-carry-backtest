# Volatility-Filtered G10 FX Carry Strategy

A systematic G10 currency carry backtest comparing unfiltered cross-sectional carry (long top 2 highest-yielding G10 currencies vs. USD, short bottom 2 funding currencies) against a macro volatility regime-filtered variant.

## Methodology

- **Universe & Sample:** `EUR`, `GBP`, `AUD`, `JPY`, `CAD`, and `CHF` vs. `USD` on a common monthly date index from `2000-01-01` to present, aligned via inner intersection after dropping missing observations.
- **Data Sources (FRED CSV):**
  - Spot FX: `EXUSEU`, `EXUSUK`, `EXUSAL` (USD per foreign unit) and inverted `EXJPUS`, `EXCAUS`, `EXSZUS` (`1 / s` so positive return equals foreign currency appreciation against USD), resampled to month-end (`ME`).
  - Short Rates: 3-month interbank rates (`IR3TIB01...M156N`), converted from percent to decimal and divided by `12` for monthly carry.
  - Volatility Regime: `VIXCLS` resampled to month-end.
- **Signal & Portfolio Construction:** Each month ranks currencies by 1-month lagged rate differential vs. USD (`rate_diff.shift(1)`). Goes `50%` long the top 2 yielders and `50%` short the bottom 2 lowest-yielding currencies.
- **Risk Management:** Computes the 12-month rolling z-score of lagged `VIXCLS`. When `vix_z > 1.0`, scales gross exposure down by `50%` (`0.5x` leverage) to curb drawdown risk during liquidity stress.

## Key Assumptions & Limitations

- Uses monthly spot returns plus lagged 3M interbank rate differentials rather than explicit FX forward points or swap-implied funding.
- Does not model transaction costs, bid-ask spreads, slippage, or financing/margin constraints.
- Inner-join alignment across all series trims any dates where any single currency, rate, or VIX observation is unavailable.

## Outputs & Usage

Install dependencies from `requirements.txt` (`numpy`, `pandas`, `matplotlib`) and run `fx_carry_backtest.py`. The script prints a summary table (`Ann. Return`, `Ann. Vol`, `Sharpe`, `Max Drawdown`, `Skewness`) comparing unfiltered vs. volatility-filtered carry and saves `carry_performance.png`.
