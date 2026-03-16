"""
analysis.py — Performance metrics and all visualisations.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


MINUTES_PER_DAY       = 375
TRADING_DAYS_PER_YEAR = 252
BARS_PER_YEAR         = TRADING_DAYS_PER_YEAR * MINUTES_PER_DAY


def compute_metrics(result) -> dict:
    equity = result.equity_curve
    init   = equity.iloc[0]
    final  = equity.iloc[-1]
    n_bars = len(equity)
    rets   = equity.pct_change().dropna()
    years  = n_bars / BARS_PER_YEAR

    total_ret = (final / init - 1.0) * 100.0
    ann_ret   = ((final / init) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0
    sharpe    = (rets.mean() / rets.std()) * np.sqrt(BARS_PER_YEAR) if rets.std() > 0 else 0.0
    max_dd    = ((equity - equity.cummax()) / equity.cummax()).min() * 100.0

    trades = result.trades
    nt     = len(trades)
    if nt > 0:
        pnls     = [t.pnl_pct for t in trades]
        win_rate = sum(1 for p in pnls if p > 0) / nt * 100.0
        avg_dur  = float(np.mean([t.duration_bars for t in trades]))
        avg_pnl  = float(np.mean(pnls)) * 100.0
        best_t   = max(pnls) * 100.0
        worst_t  = min(pnls) * 100.0
        reasons  = Counter(t.exit_reason for t in trades)
    else:
        win_rate = avg_dur = avg_pnl = best_t = worst_t = 0.0
        reasons  = {}

    return {
        "Total Return (%)":            round(total_ret, 4),
        "Annualized Return (%)":       round(ann_ret, 4),
        "Sharpe Ratio":                round(sharpe, 4),
        "Max Drawdown (%)":            round(max_dd, 4),
        "Win Rate (%)":                round(win_rate, 2),
        "Avg Trade Duration (bars)":   round(avg_dur, 1),
        "Number of Trades":            nt,
        "Avg Trade PnL (%)":           round(avg_pnl, 4),
        "Best Trade (%)":              round(best_t, 4),
        "Worst Trade (%)":             round(worst_t, 4),
        "Years Backtested":            round(years, 2),
        "── Exit Breakdown ──":        "",
        "  Exit: Z-Score":             reasons.get("zscore", 0),
        "  Exit: Stop Loss":           reasons.get("stop",   0),
        "  Exit: Take Profit":         reasons.get("tp",     0),
        "  Exit: EOD Close":           reasons.get("eod",    0),
        "  Exit: Flip":                reasons.get("flip",   0),
    }


def print_metrics(metrics: dict) -> None:
    print("\n" + "=" * 56)
    print("          STRATEGY PERFORMANCE METRICS")
    print("=" * 56)
    for k, v in metrics.items():
        if v == "":
            print(f"  {k}")
        else:
            print(f"  {k:<36} {str(v):>14}")
    print("=" * 56)


def save_metrics(metrics: dict, save_dir: str = "results") -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = f"{save_dir}/metrics.csv"
    rows = [(k, v) for k, v in metrics.items() if v != ""]
    pd.DataFrame(rows, columns=["Metric", "Value"]).to_csv(path, index=False)
    print(f"[Analysis] Metrics saved → {path}")


def plot_results(result, save_dir: str = "results") -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    _plot_main_dashboard(result, save_dir)
    _plot_trade_analysis(result, save_dir)


def _plot_main_dashboard(result, save_dir):
    df     = result.signals
    equity = result.equity_curve
    n20    = min(len(df), 20 * MINUTES_PER_DAY)
    pdf    = df.iloc[-n20:].copy()

    fig = plt.figure(figsize=(18, 18))
    gs  = gridspec.GridSpec(4, 1, figure=fig, hspace=0.48)
    ax1, ax2, ax3, ax4 = [fig.add_subplot(gs[i]) for i in range(4)]

    # ── Panel 1: Spread + signals ─────────────────────────────────────
    ax1.plot(pdf["DateTime"], pdf["spread"], color="#2C3E50",
             linewidth=0.7, label="Spread (A − β·B)")
    if "spread_mean" in pdf.columns:
        ax1.plot(pdf["DateTime"], pdf["spread_mean"], color="#E67E22",
                 linewidth=1.2, linestyle="--", alpha=0.8, label="Rolling Mean")

    sig  = pdf["signal"].values
    prev = np.concatenate([[0], sig[:-1]])
    lon  = pdf.iloc[np.where((sig == 1)  & (prev != 1))[0]]
    sht  = pdf.iloc[np.where((sig == -1) & (prev != -1))[0]]
    if not lon.empty:
        ax1.scatter(lon["DateTime"], lon["spread"], color="#27AE60",
                    marker="^", s=35, alpha=0.9, label="Long Spread", zorder=5)
    if not sht.empty:
        ax1.scatter(sht["DateTime"], sht["spread"], color="#E74C3C",
                    marker="v", s=35, alpha=0.9, label="Short Spread", zorder=5)
    ax1.set_title("Pairs Spread  (A − β·B)  with Trade Entries — Last 20 Trading Days",
                  fontsize=11, fontweight="bold")
    ax1.set_ylabel("Spread (INR)")
    ax1.legend(loc="upper left", fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Z-score ──────────────────────────────────────────────
    if "zscore" in pdf.columns:
        z = pdf["zscore"]
        ax2.plot(pdf["DateTime"], z, color="#8E44AD", linewidth=0.6)
        for y, c, ls in [(2.0,"#E74C3C","--"),(-2.0,"#27AE60","--"),
                         (0.5,"gray",":"),(-0.5,"gray",":")]:
            ax2.axhline(y=y, color=c, linestyle=ls, alpha=0.75, linewidth=1.0)
        ax2.axhline(y=0, color="black", alpha=0.2, linewidth=0.8)
        ax2.fill_between(pdf["DateTime"], z, 0, where=(z > 0), alpha=0.07, color="#E74C3C")
        ax2.fill_between(pdf["DateTime"], z, 0, where=(z < 0), alpha=0.07, color="#27AE60")
        ax2.set_title("Spread Z-Score  (entry ±2.0 | exit ±0.5)",
                      fontsize=11, fontweight="bold")
        ax2.set_ylabel("Z-Score")
        ax2.grid(True, alpha=0.3)

    # ── Panel 3: Equity ───────────────────────────────────────────────
    ax3.plot(equity.index, equity.values, color="#2980B9", linewidth=1.0, label="Strategy Equity")
    ax3.axhline(y=equity.iloc[0], color="gray", linestyle="--", alpha=0.6, linewidth=0.9)
    ax3.fill_between(equity.index, equity.iloc[0], equity.values,
                     where=(equity.values >= equity.iloc[0]), alpha=0.12, color="#27AE60")
    ax3.fill_between(equity.index, equity.iloc[0], equity.values,
                     where=(equity.values <  equity.iloc[0]), alpha=0.12, color="#E74C3C")
    ax3.set_title("Portfolio Equity Curve — Full History", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Portfolio Value (INR)")
    ax3.legend(loc="upper left", fontsize=9)
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Drawdown ─────────────────────────────────────────────
    dd = (equity - equity.cummax()) / equity.cummax() * 100.0
    ax4.fill_between(dd.index, dd.values, 0, alpha=0.55, color="#E74C3C")
    ax4.plot(dd.index, dd.values, color="#C0392B", linewidth=0.6)
    ax4.set_title("Drawdown Curve (%)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Drawdown (%)")
    ax4.set_xlabel("Date")
    ax4.grid(True, alpha=0.3)

    out = f"{save_dir}/strategy_performance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Analysis] Plot saved → {out}")


def _plot_trade_analysis(result, save_dir):
    if not result.trades:
        return
    trades  = result.trades
    pnls    = [t.pnl_pct * 100.0 for t in trades]
    durs    = [t.duration_bars    for t in trades]
    reasons = Counter(t.exit_reason for t in trades)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    wins  = [p for p in pnls if p > 0]
    loses = [p for p in pnls if p <= 0]
    axes[0].hist(wins,  bins=40, color="#27AE60", edgecolor="white", alpha=0.85, label="Win")
    axes[0].hist(loses, bins=40, color="#E74C3C", edgecolor="white", alpha=0.85, label="Loss")
    axes[0].axvline(x=0, color="black", linestyle="--", linewidth=1.5)
    axes[0].set_title("Trade P&L Distribution (%)", fontweight="bold")
    axes[0].set_xlabel("Net P&L (%)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(durs, bins=50, color="#3498DB", edgecolor="white", alpha=0.85)
    axes[1].set_title("Trade Duration (bars)", fontweight="bold")
    axes[1].set_xlabel("Duration (1-min bars)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    colours = {"zscore":"#3498DB","stop":"#E74C3C","tp":"#27AE60",
               "eod":"#E67E22","flip":"#9B59B6","end":"#95A5A6"}
    lbls    = list(reasons.keys())
    szs     = list(reasons.values())
    clrs    = [colours.get(k, "#BDC3C7") for k in lbls]
    axes[2].pie(szs, labels=lbls, colors=clrs, autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 10})
    axes[2].set_title("Exit Reason Breakdown", fontweight="bold")

    plt.tight_layout()
    out = f"{save_dir}/trade_analysis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Analysis] Plot saved → {out}")