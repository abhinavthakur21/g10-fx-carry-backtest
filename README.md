# Volatility gating of G10 FX carry

This repository tests whether scaling down FX carry exposure after VIX spikes improves risk-adjusted returns beyond what a trailing volatility target achieves.

Main finding: the gate reduces drawdowns and negative skew, but does not significantly improve the Sharpe ratio.

## Method

Universe: EUR, GBP, AUD, NZD, JPY, CAD, CHF, NOK, SEK against USD, monthly, April 2002 to January 2026 (285 months). The start is set by the Japanese 3-month interbank series, which begins in April 2002. The end is set by the EUR and GBP series, which stop in January 2026.

Portfolio: each month, currencies are ranked by the lagged 3-month interbank rate differential to the US. The portfolio is long the top three and short the bottom three, equally weighted, with gross exposure of one. Monthly excess return is the spot return plus the rate differential known at the start of the month.

Gate: gross exposure is multiplied by 0.5 when the 12-month rolling z-score of month-end VIX exceeds 1.0. The gate is lagged one month.

Benchmarks: unfiltered carry, and carry scaled to a 5% annual volatility target using trailing 12-month realised volatility (leverage capped at 2).

## Data

FRED, downloaded December 2026.

- FX: daily Federal Reserve noon buying rates (H.10), sampled on the last trading day of each month. Monthly FX series are period averages, which overlap the VIX observation used for gating, and are therefore not used.
- Rates: monthly 3-month interbank series (OECD MEI).
- VIX: VIXCLS, month-end.

## Assumptions

- Costs are 3 bp per unit of one-way turnover. This figure is assumed, not estimated. Turnover is 0.6x (carry), 1.5x (gate) and 1.8x (vol target) of gross exposure per year, so costs are under 6 bp a year for every strategy and do not affect the conclusions.
- Monthly rebalancing at month-end quotes, with no slippage, margin or funding costs.
- Equal weights, three currencies per leg.
- Gate parameters (12 months, z > 1.0, scale 0.5) and the vol-target settings (5%, cap 2, 12-month window) were set before the first run and not changed afterwards.
- Carry is proxied by interbank rate differentials, not forward points.
- Excess return is spot return plus the lagged rate differential divided by 12 (a first-order approximation to covered interest parity).

## Inference

- Paired stationary bootstrap (mean block length 6 months, 5,000 draws) for the difference in Sharpe ratios.
- Placebo test: the gate series is circularly shifted in time, preserving its frequency and clustering. The observed Sharpe ratio is compared to the resulting distribution. Shifts within 12 months of zero are excluded.
- Sensitivity of the Sharpe difference to the z-score window (6, 12, 24, 36 months) and threshold (0.5 to 2.0).
- Sharpe ratios by five-year sub-period.

## Results

Net of costs.

| | Carry | Carry + VIX gate | Vol target |
|---|---|---|---|
| Sharpe | 0.37 | 0.40 | 0.30 |
| Annual return (arithmetic) | 1.35% | 1.26% | 1.61% |
| Annual volatility | 3.61% | 3.13% | 5.39% |
| Max drawdown | -14.9% | -11.2% | -17.0% |
| Worst month | -5.3% | -3.3% | -5.5% |
| Skewness | -0.60 | -0.24 | -0.67 |
| Turnover per year | 0.6x | 1.5x | 1.8x |

The gate has the highest Sharpe ratio, but the differences are not statistically distinguishable from zero. Against unfiltered carry the difference is +0.03 (95% CI -0.09 to +0.14, p = 0.73). Against the volatility target it is +0.10 (95% CI -0.03 to +0.25, p = 0.14).

The gate lowers maximum drawdown, worst month and negative skew, at the cost of slightly lower return and roughly 2.5 times the turnover of unfiltered carry. It was on in 15.8% of months across 24 episodes.

Time-shifted placebo gates give a mean Sharpe ratio of 0.37 and a 95th percentile of 0.45, against 0.42 for the actual gate (p = 0.14). This is weak evidence that the timing of the signal matters, and is not significant at conventional levels.

Across the parameter grid the Sharpe difference ranges from -0.02 to +0.07 and is positive in 81% of cells, with a median of +0.05. The gate improved Sharpe in 2005-2009 (0.56 vs 0.35) and 2025 (0.78 vs 0.51), and lowered it in 2015-2019 (-0.03 vs 0.17). The first and last five-year buckets are short (33 and 13 months).

Portfolio weights are close to static. The portfolio is typically long NZD, AUD and NOK and short CHF, JPY, SEK and EUR, so the result largely reflects one persistent trade rather than a changing cross-section.

![Cumulative returns, drawdowns, parameter sensitivity and placebo test](output/carry_research.png)

Top left: cumulative net excess return, with months in which the gate was on shaded. Top right: drawdowns. Bottom left: change in Sharpe ratio relative to unfiltered carry for each gate setting. Bottom right: Sharpe ratios under time-shifted placebo gates, with the actual gate in red. The volatility target runs at higher volatility than the other two, so its terminal value is not comparable; compare Sharpe ratios.

Full tables: `output/results.txt`.

## Limitations

1. Carry is measured with interbank rate differentials rather than forward points. Deviations from covered interest parity after 2008 are not captured.
2. The sample starts in 2002 because of data availability for JPY, so the period around 2000 is excluded. It ends in January 2026 because EUR and GBP series stop there.
3. The sample contains few independent stress episodes, so tests of regime filters have low power.
4. Because the portfolio is mostly a static position, the results say little about carry as a cross-sectional strategy.

## Usage

    pip install -r requirements.txt
    python fx_carry_backtest.py

`--demo` runs on synthetic data to verify the code. Its output has no empirical content.
