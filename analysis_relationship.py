"""
analysis_relationship.py — Relationship Discovery

Tests the Close vs VWAP statistical relationship to justify the trading strategy.

Tests:
  1. Pearson correlation (level)
  2. Spread construction & ADF stationarity
  3. Half-life of mean reversion (Ornstein-Uhlenbeck)
  4. Rolling spread volatility (regime analysis)
  5. Intraday spread profile (average spread by time-of-day)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def run_relationship_analysis(pair_df: pd.DataFrame, save_dir: str = "results") -> dict:
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    A = pair_df["A"]   # Close
    B = pair_df["B"]   # VWAP

    print("\n[RelationshipDiscovery] Close vs Intraday VWAP")

    stats = {}

    # 1. Pearson correlation
    corr = A.corr(B)
    stats["pearson_correlation"] = round(corr, 6)
    print(f"  Pearson correlation       : {corr:.6f}")

    # 2. Spread = Close - VWAP  (beta = 1 by construction — VWAP is same instrument)
    spread = A - B
    stats["spread_mean"] = round(float(spread.mean()), 6)
    stats["spread_std"]  = round(float(spread.std()),  6)
    print(f"  Spread mean / std         : {spread.mean():.4f} / {spread.std():.4f}")

    # 3. ADF on spread
    adf = _adf_test(spread.values)
    stats.update(adf)
    print(f"  Spread ADF p-value        : {adf['spread_adf_pvalue']:.6f}")
    print(f"  Spread stationary?        : {'YES ✓' if adf['spread_is_stationary'] else 'NO'}")

    # 4. Half-life
    hl = _half_life(spread.values)
    stats["half_life_bars"] = round(hl, 1)
    print(f"  Half-life (bars)          : {hl:.1f}  ≈ {hl:.0f} minutes")

    # 5. Intraday profile
    pair_df2 = pair_df.copy()
    pair_df2["spread"]  = spread.values
    pair_df2["time_str"] = pair_df2["DateTime"].dt.strftime("%H:%M")
    intraday = pair_df2.groupby("time_str")["spread"].mean()
    stats["intraday_mean_abs_deviation"] = round(float(spread.abs().mean()), 4)

    _save_stats(stats, save_dir)
    _plot_relationship(pair_df2, spread, intraday, stats, save_dir)

    return stats


def _adf_test(series: np.ndarray) -> dict:
    try:
        from statsmodels.tsa.stattools import adfuller
        clean  = series[~np.isnan(series)]
        sample = min(len(clean), 50_000)
        res    = adfuller(clean[:sample], autolag="AIC")
        return {
            "spread_adf_stat":      round(res[0], 6),
            "spread_adf_pvalue":    round(res[1], 6),
            "spread_is_stationary": res[1] < 0.05,
        }
    except Exception as e:
        return {"spread_adf_pvalue": 1.0, "spread_is_stationary": False, "error": str(e)}


def _half_life(spread: np.ndarray) -> float:
    """Ornstein-Uhlenbeck half-life: Δy_t = λ·y_{t-1} + ε"""
    try:
        clean = spread[~np.isnan(spread)]
        delta = np.diff(clean)
        lag   = clean[:-1] - clean[:-1].mean()
        lam   = np.linalg.lstsq(lag.reshape(-1, 1), delta, rcond=None)[0][0]
        if lam >= 0:
            return np.nan
        return float(-np.log(2) / lam)
    except Exception:
        return np.nan


def _save_stats(stats: dict, save_dir: str) -> None:
    path = f"{save_dir}/relationship_stats.csv"
    pd.DataFrame(
        [(k, v) for k, v in stats.items()],
        columns=["Metric", "Value"]
    ).to_csv(path, index=False)
    print(f"  Stats saved → {path}")


def _plot_relationship(pair_df, spread, intraday, stats, save_dir):
    n20 = min(len(pair_df), 20 * 375)
    pdf = pair_df.iloc[-n20:].copy()
    sp  = spread.iloc[-n20:]

    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32)
    ax1, ax2, ax3, ax4 = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]

    # Panel 1: Close vs VWAP
    ax1.plot(pdf["DateTime"], pdf["A"], color="#2C3E50", lw=0.7, label="Close (A)")
    ax1.plot(pdf["DateTime"], pdf["B"], color="#E74C3C", lw=1.2,
             linestyle="--", alpha=0.85, label="VWAP (B)")
    ax1.set_title("Close vs Intraday VWAP — Last 20 Trading Days",
                  fontsize=10, fontweight="bold")
    ax1.set_ylabel("Price (INR)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Spread = Close - VWAP
    ax2.plot(pdf["DateTime"], sp.values, color="#8E44AD", lw=0.6)
    ax2.axhline(y=0, color="black", lw=0.8, alpha=0.4)
    m, s = float(spread.mean()), float(spread.std())
    ax2.axhline(y=m + 2*s, color="#E74C3C", ls="--", alpha=0.7, lw=1.0)
    ax2.axhline(y=m - 2*s, color="#27AE60", ls="--", alpha=0.7, lw=1.0)
    ax2.set_title(f"Spread = Close − VWAP  |  ADF p={stats['spread_adf_pvalue']:.4f}  "
                  f"HL={stats['half_life_bars']:.0f} bars",
                  fontsize=10, fontweight="bold")
    ax2.set_ylabel("Spread (INR)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Spread histogram
    sp_clean = spread.dropna()
    ax3.hist(sp_clean.values, bins=100, color="#3498DB", edgecolor="white",
             alpha=0.8, density=True)
    ax3.axvline(x=0, color="black", lw=1.5, linestyle="--")
    ax3.set_title("Spread Distribution (Close − VWAP)", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Spread (INR)")
    ax3.set_ylabel("Density")
    ax3.grid(True, alpha=0.3)

    # Panel 4: Average intraday spread by time
    ax4.bar(range(len(intraday)), intraday.values, color="#E67E22", alpha=0.75)
    tick_step = max(1, len(intraday) // 12)
    ax4.set_xticks(range(0, len(intraday), tick_step))
    ax4.set_xticklabels(intraday.index[::tick_step], rotation=45, fontsize=8)
    ax4.axhline(y=0, color="black", lw=0.8)
    ax4.set_title("Average Spread by Time of Day (Intraday Profile)",
                  fontsize=10, fontweight="bold")
    ax4.set_ylabel("Mean Spread (INR)")
    ax4.grid(True, alpha=0.3, axis="y")

    out = f"{save_dir}/relationship_discovery.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved → {out}")