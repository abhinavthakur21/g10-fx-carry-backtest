#!/usr/bin/env python3
"""
G10 FX carry with a VIX regime gate: does the gate actually add information?

What this does differently from a naive backtest
  1. TRUE month-end FX prices from DAILY FRED series (not monthly averages).
  2. 9 currencies vs USD (EUR GBP AUD NZD CAD CHF JPY NOK SEK), top-k / bottom-k carry.
  3. Strict timing: weights and gates at month t use information through month t-1 only.
  4. Transaction costs on turnover (the gate adds turnover, so it must pay for it).
  5. Benchmarks: unfiltered carry AND a naive trailing-vol-target (the real competitor).
  6. Inference: paired stationary block bootstrap on the Sharpe difference.
  7. Placebo: circularly-shifted gates (same frequency and clustering, no information).
  8. Parameter sensitivity grid + sub-period breakdown + gate episode list.

Usage
  python fx_carry_backtest.py                 # live FRED data (cached in ./data)
  python fx_carry_backtest.py --refresh       # re-download
  python fx_carry_backtest.py --drop-stale    # drop currencies whose rate series stopped updating
  python fx_carry_backtest.py --demo          # SYNTHETIC data, pipeline test only (numbers meaningless)
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Config & universe
# --------------------------------------------------------------------------- #
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# ccy: (DAILY FRED series, invert?)  -> after inversion all are USD per 1 foreign unit
FX = {
    "EUR": ("DEXUSEU", False), "GBP": ("DEXUSUK", False),
    "AUD": ("DEXUSAL", False), "NZD": ("DEXUSNZ", False),
    "JPY": ("DEXJPUS", True),  "CAD": ("DEXCAUS", True),
    "CHF": ("DEXSZUS", True),  "NOK": ("DEXNOUS", True),
    "SEK": ("DEXSDUS", True),
}
RATES = {  # 3M interbank, monthly, OECD MEI via FRED
    "USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "GBP": "IR3TIB01GBM156N",
    "AUD": "IR3TIB01AUM156N", "NZD": "IR3TIB01NZM156N", "JPY": "IR3TIB01JPM156N",
    "CAD": "IR3TIB01CAM156N", "CHF": "IR3TIB01CHM156N", "NOK": "IR3TIB01NOM156N",
    "SEK": "IR3TIB01SEM156N",
}
VIX_ID = "VIXCLS"


@dataclass
class Cfg:
    start: str = "2000-01-01"
    k: int = 3                 # long top-k / short bottom-k
    win: int = 12              # VIX z-score window (months)
    thresh: float = 1.0        # gate fires when z > thresh
    scale: float = 0.5         # gross multiplier when gate is on
    tc_bps: float = 3.0        # cost per unit of one-way turnover (bps of notional)
    vt_target: float = 0.05    # annual vol target for the naive benchmark
    boot: int = 5000
    block: float = 6.0         # mean block length (months) for stationary bootstrap
    seed: int = 0
    cache: Path = Path("data")
    out: Path = Path("output")
    refresh: bool = False
    drop_stale: bool = False
    demo: bool = False


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def fetch(sid: str, cfg: Cfg) -> pd.Series:
    f = cfg.cache / f"{sid}.csv"
    if f.exists() and not cfg.refresh:
        df = pd.read_csv(f, index_col=0, parse_dates=True)
    else:
        df = pd.read_csv(FRED.format(sid), index_col=0, parse_dates=True)
        cfg.cache.mkdir(parents=True, exist_ok=True)
        df.to_csv(f)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()


def month_end(s: pd.Series) -> pd.Series:
    """Last valid observation in each month (daily -> true month-end;
    monthly series get re-labelled to month-end)."""
    return s.resample("ME").last()


def load_live(cfg: Cfg):
    spot = pd.DataFrame({
        c: (1.0 / month_end(fetch(sid, cfg)) if inv else month_end(fetch(sid, cfg)))
        for c, (sid, inv) in FX.items()
    })
    rates = pd.DataFrame({c: month_end(fetch(sid, cfg)) for c, sid in RATES.items()}) / 100.0
    vix = month_end(fetch(VIX_ID, cfg))
    return spot, rates, vix


def load_demo(cfg: Cfg):
    """Synthetic data to exercise the pipeline. NOT real, results are meaningless."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("1999-12-31", "2024-12-31", freq="ME")
    n = len(idx)
    base = {"USD": 0.03, "EUR": 0.02, "GBP": 0.04, "AUD": 0.045, "NZD": 0.05,
            "JPY": 0.002, "CAD": 0.03, "CHF": 0.008, "NOK": 0.035, "SEK": 0.02}
    rates = pd.DataFrame({c: b + 0.01 * np.cumsum(rng.normal(0, 0.05, n)) * 0.2 for c, b in base.items()}, index=idx)
    vix_raw = 18 + np.zeros(n)
    for t in range(1, n):
        vix_raw[t] = 18 + 0.8 * (vix_raw[t - 1] - 18) + rng.normal(0, 3)
    vix = pd.Series(np.clip(vix_raw, 9, 80), index=idx)
    shock = (vix - vix.mean()) / vix.std()
    spot = pd.DataFrame(index=idx)
    for c in FX:
        carry_beta = (rates[c] - rates["USD"]) * 12
        r = rng.normal(0, 0.025, n) - 0.01 * shock.diff().fillna(0) * np.sign(carry_beta)
        spot[c] = 1.2 * np.exp(np.cumsum(r))
    return spot, rates, vix


def align(spot, rates, vix, cfg: Cfg):
    lv = {f"fx:{c}": spot[c].last_valid_index() for c in spot}
    lv |= {f"rate:{c}": rates[c].last_valid_index() for c in rates}
    lv["vix"] = vix.last_valid_index()
    first = {f"fx:{c}": spot[c].first_valid_index() for c in spot}
    first |= {f"rate:{c}": rates[c].first_valid_index() for c in rates}
    first["vix"] = vix.first_valid_index()
    print("\nData coverage (first -> last observation):")
    for k in sorted(first, key=lambda x: first[x]):
        print(f"   {k:10s} {first[k]:%Y-%m} -> {lv[k]:%Y-%m}")
    newest = max(lv.values())
    stale = {k: v for k, v in lv.items() if v < newest - pd.DateOffset(months=3)}
    if stale:
        print("\n[WARN] stale series (last obs > 3 months behind newest):")
        for k, v in sorted(stale.items(), key=lambda kv: kv[1]):
            print(f"   {k:10s} ends {v:%Y-%m}")
        if cfg.drop_stale:
            drop = {k.split(":")[1] for k in stale if k.startswith(("fx:", "rate:"))}
            if "USD" in drop or "vix" in stale:
                raise SystemExit("USD rate or VIX is stale; cannot drop. Fix data.")
            print(f"   --drop-stale: dropping {sorted(drop)}")
            spot = spot.drop(columns=list(drop & set(spot.columns)))
        else:
            print("   Sample will be TRUNCATED to the common window. Use --drop-stale to keep the sample longer.")
    ccys = list(spot.columns)
    rates = rates[["USD"] + ccys]
    idx = spot.dropna().index.intersection(rates.dropna().index).intersection(vix.dropna().index)
    idx = idx[idx >= cfg.start]
    print(f"\nUniverse ({len(ccys)}): {ccys}")
    print(f"Sample: {idx[0]:%Y-%m} -> {idx[-1]:%Y-%m}  ({len(idx)} months)")
    return spot.loc[idx], rates.loc[idx], vix.loc[idx], ccys


# --------------------------------------------------------------------------- #
# Strategy
# --------------------------------------------------------------------------- #
def build_returns(spot, rates, ccys):
    """excess[t] = spot return over month t + carry known at end of t-1.
    sig[t]    = carry known at end of t-1  (so weights at row t use only past info)."""
    carry = rates[ccys].sub(rates["USD"], axis=0) / 12.0
    sig = carry.shift(1)
    excess = spot.pct_change() + sig
    ok = excess.dropna().index
    return excess.loc[ok], sig.loc[ok]


def carry_weights(sig: pd.DataFrame, k: int) -> pd.DataFrame:
    rk = sig.rank(axis=1, method="first")
    n = sig.shape[1]
    long = (rk > n - k).astype(float) * (0.5 / k)
    short = (rk <= k).astype(float) * (0.5 / k)
    return long - short  # gross 1.0, net 0 across the foreign-currency cross-section


def vix_gate(vix: pd.Series, win: int, thresh: float, scale: float) -> pd.Series:
    z = (vix - vix.rolling(win).mean()) / vix.rolling(win).std()
    lev = pd.Series(np.where(z > thresh, scale, 1.0), index=vix.index)
    lev[z.isna()] = 1.0
    return lev.shift(1).fillna(1.0)  # gate decided at end of t-1, applied to month t


def run(w: pd.DataFrame, lev: pd.Series, excess: pd.DataFrame, tc_bps: float):
    we = w.mul(lev.reindex(w.index), axis=0)
    gross = (we * excess).sum(axis=1)
    turn = we.diff().abs().sum(axis=1)
    turn.iloc[0] = we.iloc[0].abs().sum()
    net = gross - turn * tc_bps / 1e4
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turn})


# --------------------------------------------------------------------------- #
# Stats & inference
# --------------------------------------------------------------------------- #
def sharpe(r) -> float:
    r = np.asarray(r)
    return r.mean() / r.std(ddof=1) * np.sqrt(12)


def perf(r: pd.Series, turn: pd.Series | None = None) -> dict:
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1)
    mdd = dd.min()
    ann = r.mean() * 12
    d = {
        "Ann.Ret (arith)": f"{ann:6.2%}",
        "CAGR": f"{cum.iloc[-1] ** (12 / len(r)) - 1:6.2%}",
        "Ann.Vol": f"{r.std() * np.sqrt(12):6.2%}",
        "Sharpe": f"{sharpe(r):5.2f}",
        "MaxDD": f"{mdd:7.2%}",
        "Calmar": f"{ann / abs(mdd):5.2f}",
        "Skew": f"{r.skew():5.2f}",
        "Worst mo": f"{r.min():7.2%}",
    }
    if turn is not None:
        d["Turnover/yr"] = f"{turn.mean() * 12:5.1f}x"
    return d


def stationary_idx(n: int, B: int, mean_block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, shape (B, n), vectorised."""
    p = 1.0 / mean_block
    pos = np.arange(n)
    new = rng.random((B, n)) < p
    new[:, 0] = True
    starts = rng.integers(0, n, (B, n))
    last_new = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    base = np.take_along_axis(starts, last_new, axis=1)
    return (base + pos - last_new) % n


def boot_sharpe_diff(a: pd.Series, b: pd.Series, cfg: Cfg, rng):
    """Paired bootstrap of Sharpe(a) - Sharpe(b)."""
    A, Bv = a.values, b.values
    idx = stationary_idx(len(A), cfg.boot, cfg.block, rng)
    sa = A[idx].mean(1) / A[idx].std(1, ddof=1)
    sb = Bv[idx].mean(1) / Bv[idx].std(1, ddof=1)
    d = (sa - sb) * np.sqrt(12)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return sharpe(A) - sharpe(Bv), lo, hi, p


def placebo_shift_test(base_gross: pd.Series, lev: pd.Series, exclude: int = 12):
    """Circularly shift the gate in time: preserves how often and how clustered it is,
    destroys any information about WHEN stress happens. Returns (actual, null array, p)."""
    r, L = base_gross.values, lev.values
    n = len(r)
    actual = sharpe(r * L)
    null = []
    for s in range(n):
        if min(s, n - s) <= exclude:
            continue
        null.append(sharpe(r * np.roll(L, s)))
    null = np.array(null)
    return actual, null, float((null >= actual).mean())


def episodes(lev: pd.Series):
    on = lev < 1
    grp = (on != on.shift()).cumsum()
    return [(g.index[0], g.index[-1]) for _, g in lev[on].groupby(grp[on])]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Cfg):
    cfg.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    report: list[str] = []

    def emit(s: str = ""):
        print(s)
        report.append(s)

    if cfg.demo:
        emit("*** DEMO MODE: SYNTHETIC DATA. Numbers below mean nothing. ***")
        raw = load_demo(cfg)
    else:
        raw = load_live(cfg)
    spot, rates, vix, ccys = align(*raw, cfg)
    excess, sig = build_returns(spot, rates, ccys)
    w = carry_weights(sig, cfg.k)
    vix_a = vix.loc[vix.index.intersection(spot.index)]

    # ---- strategies ------------------------------------------------------- #
    ones = pd.Series(1.0, index=excess.index)
    gate = vix_gate(vix_a, cfg.win, cfg.thresh, cfg.scale).reindex(excess.index).fillna(1.0)
    base = run(w, ones, excess, cfg.tc_bps)
    rv = base["gross"].rolling(12).std().shift(1) * np.sqrt(12)
    vt = (cfg.vt_target / rv).clip(0, 2).fillna(1.0)

    names = {
        "Carry (unfiltered)": ones,
        f"VIX gate (win={cfg.win}, z>{cfg.thresh}, x{cfg.scale})": gate,
        "Naive vol-target (12m realised)": vt,
    }
    res = {n: run(w, lev, excess, cfg.tc_bps) for n, lev in names.items()}
    n0, n1, n2 = list(names)

    emit(f"\n=== Performance, net of {cfg.tc_bps:.0f}bp/turnover, k={cfg.k} ===")
    tbl = pd.DataFrame({n: perf(r["net"], r["turnover"]) for n, r in res.items()})
    emit(tbl.to_string())

    # ---- gate diagnostics -------------------------------------------------- #
    eps = episodes(gate)
    emit(f"\n=== Gate diagnostics ===\nOn in {(gate < 1).mean():.1%} of months, {len(eps)} distinct episodes:")
    for a, b in eps:
        emit(f"   {a:%Y-%m} -> {b:%Y-%m}")
    emit("\nAverage |weight| by currency (is it really cross-sectional, or one static bet?):")
    emit((w.abs().mean() * 100).round(1).sort_values(ascending=False).to_frame("avg |w| %").T.to_string())
    emit("\nNet signed weight (+ = typically long, - = typically short):")
    emit((w.mean() * 100).round(1).sort_values().to_frame("avg w %").T.to_string())

    # ---- inference --------------------------------------------------------- #
    emit("\n=== Paired stationary-bootstrap tests on Sharpe difference (net) ===")
    emit(f"({cfg.boot} draws, mean block {cfg.block:.0f}m; 95% CI; two-sided p)")
    pairs = [(n1, n0), (n2, n0), (n1, n2)]
    for a, b in pairs:
        d, lo, hi, p = boot_sharpe_diff(res[a]["net"], res[b]["net"], cfg, rng)
        emit(f"  {a[:34]:34s} - {b[:30]:30s}: {d:+.2f}  CI[{lo:+.2f}, {hi:+.2f}]  p={p:.2f}")

    # ---- placebo ----------------------------------------------------------- #
    actual, null, p_pl = placebo_shift_test(base["gross"], gate)
    emit("\n=== Placebo: time-shifted gates (same frequency/clustering, zero information) ===")
    emit(f"  actual gated Sharpe (gross) {actual:.2f} | placebo mean {null.mean():.2f}, "
         f"95th pct {np.percentile(null, 95):.2f} | p(placebo >= actual) = {p_pl:.2f}")
    emit("  Interpretation: a low p means WHEN the gate fires matters, not just that you de-lever.")

    # ---- sensitivity grid -------------------------------------------------- #
    wins, ths = [6, 12, 24, 36], [0.5, 1.0, 1.5, 2.0]
    grid = pd.DataFrame(index=wins, columns=ths, dtype=float)
    base_sh = sharpe(res[n0]["net"])
    for wi in wins:
        for th in ths:
            g = vix_gate(vix_a, wi, th, cfg.scale).reindex(excess.index).fillna(1.0)
            grid.loc[wi, th] = sharpe(run(w, g, excess, cfg.tc_bps)["net"]) - base_sh
    emit("\n=== Sensitivity: Sharpe(gated) - Sharpe(unfiltered), net. rows=window (m), cols=z threshold ===")
    emit(grid.round(2).to_string())
    emit(f"  {(grid.values > 0).mean():.0%} of cells beat unfiltered; "
         f"median {np.median(grid.values):+.2f}, range [{grid.values.min():+.2f}, {grid.values.max():+.2f}]")

    # ---- sub-periods -------------------------------------------------------- #
    emit("\n=== Sharpe by 5-year bucket (net) ===")
    bucket = pd.DataFrame({n: r["net"].groupby(r.index.year // 5 * 5).apply(sharpe) for n, r in res.items()})
    bucket.index = [f"{y}-{y + 4}" for y in bucket.index]
    emit(bucket.round(2).to_string())

    (cfg.out / "results.txt").write_text("\n".join(report))

    # ---- figure -------------------------------------------------------------- #
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for n, r in res.items():
        ax[0, 0].plot((1 + r["net"]).cumprod(), label=n, lw=1.6)
    for a, b in eps:
        ax[0, 0].axvspan(a, b, color="grey", alpha=0.18, lw=0)
    ax[0, 0].set(yscale="log", title="Cumulative net excess return (log); grey = gate on")
    ax[0, 0].legend(fontsize=8)
    for n, r in res.items():
        c = (1 + r["net"]).cumprod()
        ax[0, 1].plot(c / c.cummax() - 1, label=n, lw=1.2)
    ax[0, 1].set(title="Drawdowns")
    im = ax[1, 0].imshow(grid.values.astype(float), cmap="RdYlGn", aspect="auto",
                         vmin=-abs(grid.values).max(), vmax=abs(grid.values).max())
    ax[1, 0].set(xticks=range(len(ths)), xticklabels=ths, yticks=range(len(wins)), yticklabels=wins,
                 xlabel="z threshold", ylabel="window (m)", title="Delta Sharpe vs unfiltered (net)")
    for i in range(len(wins)):
        for j in range(len(ths)):
            ax[1, 0].text(j, i, f"{grid.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax[1, 0])
    ax[1, 1].hist(null, bins=30, color="grey", alpha=0.7)
    ax[1, 1].axvline(actual, color="red", lw=2, label=f"actual gate (p={p_pl:.2f})")
    ax[1, 1].set(title="Placebo: Sharpe under time-shifted gates (gross)")
    ax[1, 1].legend()
    plt.tight_layout()
    plt.savefig(cfg.out / "carry_research.png", dpi=170)
    print(f"\nSaved {cfg.out / 'results.txt'} and {cfg.out / 'carry_research.png'}")


def parse() -> Cfg:
    p = argparse.ArgumentParser()
    c = Cfg()
    p.add_argument("--start", default=c.start)
    p.add_argument("-k", type=int, default=c.k)
    p.add_argument("--win", type=int, default=c.win)
    p.add_argument("--thresh", type=float, default=c.thresh)
    p.add_argument("--scale", type=float, default=c.scale)
    p.add_argument("--tc-bps", type=float, default=c.tc_bps)
    p.add_argument("--boot", type=int, default=c.boot)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--drop-stale", action="store_true")
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    return Cfg(start=a.start, k=a.k, win=a.win, thresh=a.thresh, scale=a.scale, tc_bps=a.tc_bps,
               boot=a.boot, refresh=a.refresh, drop_stale=a.drop_stale, demo=a.demo)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main(parse())
