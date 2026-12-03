# Volatility-Filtered G10 FX Carry Strategy

A systematic G10 currency carry backtest comparing unfiltered cross-sectional carry (long top-2 highest-yielding G10 currencies, short bottom-2 funding currencies) against a macro volatility regime-filtered variant.

## Methodology
- **Universe:** EUR, GBP, AUD, JPY, CAD, CHF vs. USD (FRED monthly spot & 3M interbank rates, 2000–present).
- **Signal:** 1-month lagged short-term interest rate differential (`IR3TIB01`).
- **Risk Management:** Dynamic gross exposure scaling—reduces position size by 50% when the 12-month VIX z-score exceeds +1.0 to mitigate crash risk during global liquidity squeezes.
  
