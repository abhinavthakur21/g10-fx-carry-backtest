import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Pull free monthly FX spot & 3M interest rate series directly from FRED CSV endpoints
# FX quotes normalized to USD per 1 unit of foreign currency (so +return = foreign currency appreciates)
fx_series = {
    "EUR": ("EXUSEU", False),  # USD per EUR
    "GBP": ("EXUSUK", False),  # USD per GBP
    "AUD": ("EXUSAL", False),  # USD per AUD
    "JPY": ("EXJPUS", True),   # JPY per USD -> invert
    "CAD": ("EXCAUS", True),   # CAD per USD -> invert
    "CHF": ("EXSZUS", True),   # CHF per USD -> invert
}

rate_series = {
    "USD": "IR3TIB01USM156N",
    "EUR": "IR3TIB01EZM156N",
    "GBP": "IR3TIB01GBM156N",
    "AUD": "IR3TIB01AUM156N",
    "JPY": "IR3TIB01JPM156N",
    "CAD": "IR3TIB01CAM156N",
    "CHF": "IR3TIB01CHM156N",
}

def load_fred_csv(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, index_col=0, parse_dates=True)
    s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    return s.resample("ME").last()

spot = pd.DataFrame()
for ccy, (sid, invert) in fx_series.items():
    s = load_fred_csv(sid)
    spot[ccy] = (1.0 / s) if invert else s

rates = pd.DataFrame({ccy: load_fred_csv(sid) for ccy, sid in rate_series.items()}) / 100.0
vix = load_fred_csv("VIXCLS")

# Align common sample (2000 - present)
df_idx = spot.dropna().index.intersection(rates.dropna().index).intersection(vix.dropna().index)
df_idx = df_idx[df_idx >= "2000-01-01"]
spot, rates, vix = spot.loc[df_idx], rates.loc[df_idx], vix.loc[df_idx]

# 2. Compute monthly total excess returns vs USD (spot return + lagged 1M interest rate differential)
fx_ret = spot.pct_change()
rate_diff = rates[list(fx_series.keys())].sub(rates["USD"], axis=0) / 12.0
excess_ret = (fx_ret + rate_diff.shift(1)).dropna()
signal = rate_diff.shift(1).loc[excess_ret.index]

# 3. Cross-sectional carry portfolio: Long top 2 yielders, Short bottom 2 funders
unfiltered_rets = []
for dt in excess_ret.index:
    ranked = signal.loc[dt].sort_values()
    short_ccys = ranked.index[:2]
    long_ccys = ranked.index[-2:]
    port_ret = 0.5 * excess_ret.loc[dt, long_ccys].mean() - 0.5 * excess_ret.loc[dt, short_ccys].mean()
    unfiltered_rets.append(port_ret)

unfiltered = pd.Series(unfiltered_rets, index=excess_ret.index, name="Unfiltered Carry")

# 4. Macro Volatility Regime Filter (12M rolling VIX z-score > 1.0 -> cut gross leverage by 50%)
vix_lag = vix.shift(1).loc[excess_ret.index]
vix_z = (vix_lag - vix_lag.rolling(12).mean()) / vix_lag.rolling(12).std()
leverage = np.where(vix_z > 1.0, 0.5, 1.0)
filtered = pd.Series(unfiltered.values * leverage, index=excess_ret.index, name="Vol-Filtered Carry")

# 5. Summary Performance Metrics
def stats(r: pd.Series) -> dict:
    ann_ret = (1 + r).prod() ** (12 / len(r)) - 1
    ann_vol = r.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol
    cum = (1 + r).cumprod()
    max_dd = (cum / cum.cummax() - 1).min()
    return {
        "Ann. Return": f"{ann_ret:.2%}",
        "Ann. Vol": f"{ann_vol:.2%}",
        "Sharpe": f"{sharpe:.2f}",
        "Max Drawdown": f"{max_dd:.2%}",
        "Skewness": f"{r.skew():.2f}",
    }

summary = pd.DataFrame({"Unfiltered Carry": stats(unfiltered), "Vol-Filtered Carry": stats(filtered)})
print("\n=== G10 FX Carry Backtest Summary ===")
print(summary)

# 6. Save Cumulative Return Tear-Sheet Chart
plt.figure(figsize=(10, 5))
((1 + unfiltered).cumprod()).plot(label="Unfiltered G10 Carry", linewidth=1.8)
((1 + filtered).cumprod()).plot(label="Vol-Filtered G10 Carry (VIX Z-Score Gate)", linewidth=2.2)
plt.title("G10 FX Carry Strategy: Unfiltered vs. Volatility Regime-Filtered")
plt.ylabel("Cumulative Excess Return ($1 Initial)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("carry_performance.png", dpi=200)
print("\nSaved chart to carry_performance.png")