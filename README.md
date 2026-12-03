# Volatility gating of G10 FX carry

This repository tests whether scaling down FX carry exposure after VIX spikes improves risk-adjusted returns beyond what a trailing volatility target achieves.

## Method

Universe: EUR, GBP, AUD, NZD, JPY, CAD, CHF, NOK, SEK against USD, monthly, January 2000 onward.

Portfolio: each month, currencies are ranked by the lagged 3-month interbank rate differential to the US. The portfolio is long the top three and short the bottom three, equally weighted, with gross exposure of one. Monthly excess return is the spot return plus the rate differential known at the start of the month.

Gate: gross exposure is multiplied by 0.5 when the 12-month rolling z-score of month-end VIX exceeds 1.0. The gate is lagged one month.

Benchmarks: unfiltered carry, and carry scaled to a 5% annual volatility target using trailing 12-month realised volatility (leverage capped at 2).

Costs: 3 bp per unit of one-way turnover.

## Data

FRED. Daily FX rates are sampled on the last trading day of each month. Monthly FX series are period averages, which overlap the VIX observation used for gating, and are therefore not used. Rates are 3-month interbank series (OECD MEI); VIX is VIXCLS.

## Inference

- Paired stationary bootstrap (mean block length 6 months, 5,000 draws) for the difference in Sharpe ratios.
- Placebo test: the gate series is circularly shifted in time, preserving its frequency and clustering. The observed Sharpe ratio is compared to the resulting distribution. Shifts within 12 months of zero are excluded.
- Sensitivity of the Sharpe difference to the z-score window (6, 12, 24, 36 months) and threshold (0.5 to 2.0).
- Sharpe ratios by five-year sub-period.

## Results

Not yet computed on live data.

## Limitations

1. Carry is measured with interbank rate differentials rather than forward points. Deviations from covered interest parity after 2008 are not captured.
2. The currency set is the current G10, which introduces some look-back selection.
3. Several OECD rate series on FRED are no longer updated. The script reports this and truncates the sample, or drops the affected currencies with `--drop-stale`.
4. Transaction costs are a constant. Margin and funding constraints are not modelled.
5. The sample contains few independent stress episodes, so tests of regime filters have low power.

## Usage

    pip install -r requirements.txt
    python fx_carry_backtest.py

`--demo` runs on synthetic data to verify the code. Its output has no empirical content.
