"""
backtester.py — VWAP Mean Reversion Backtest Engine

P&L CALCULATION (corrected)
─────────────────────────────
P&L = change_in_spread / entry_close_price

Why this is correct:
  - The SIGNAL is the spread (Close − VWAP)
  - We want to capture SPREAD MOVEMENT, not raw Close movement
  - But normalising by the spread itself (≈ ±120 INR around 0) causes
    massive leverage when spread is near zero → overflow
  - Normalising by Close price (~28,000 INR) gives a sensible % return
    that reflects the actual economic gain from the spread reverting

Example:
  Entry: Close=28,100, VWAP=28,000  → spread = +100 INR
  Exit:  Close=28,060, VWAP=28,010  → spread = +50 INR
  P&L (short spread) = -(50 - 100) / 28,100 = +0.178%  ✓

This is economically equivalent to: you shorted the mispricing (spread was
too high) and made money as it reverted. The return is scaled to the
instrument price, giving correct portfolio-level compounding.

EXIT CONDITIONS (priority order)
──────────────────────────────────
  1. Stop loss    : spread P&L (normalised) ≤ −stop_pct
  2. Take profit  : spread P&L (normalised) ≥  tp_pct
  3. Z-score exit : |z| < exit_zscore  AND held ≥ min_hold_bars
  4. EOD close    : time ≥ 15:15
  5. Flip signal  : opposite direction  AND held ≥ min_hold_bars

COST MODEL
───────────
  transaction_cost = 0.01% per side
  slippage         = 0.005% per side
  round-trip       = 0.03%
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List


TXN_COST_PCT = 0.0001    # 0.01% per side
SLIPPAGE_PCT = 0.00005   # 0.005% per side
RT_COST      = 2.0 * (TXN_COST_PCT + SLIPPAGE_PCT)   # 0.03% round-trip


@dataclass
class Trade:
    entry_time:    pd.Timestamp
    exit_time:     pd.Timestamp
    direction:     int             # +1 = long spread | -1 = short spread
    entry_price:   float           # Close at entry
    exit_price:    float           # Close at exit
    entry_spread:  float           # Spread at entry
    exit_spread:   float           # Spread at exit
    pnl_pct:       float           # net P&L as fraction (0.003 = 0.3%)
    duration_bars: int
    exit_reason:   str


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    positions:    pd.Series
    trades:       List[Trade]
    signals:      pd.DataFrame
    n_trades:     int = 0


def run_backtest(
    signal_df: pd.DataFrame,
    initial_capital: float = 100_000,
    exit_zscore: float = 1.5,
    stop_loss_pct: float = 0.010,
    take_profit_pct: float = 0.012,
    min_hold_bars: int = 5,
) -> BacktestResult:

    df = signal_df.reset_index(drop=True)

    position_arr, trades = _compute_positions(
        close        = df["A"].values,
        spread       = df["spread"].values,
        zscore       = df["zscore"].values,
        raw_signal   = df["raw_signal"].values,
        is_eod       = df["is_eod"].values,
        times        = df["DateTime"].values,
        exit_zscore  = exit_zscore,
        stop_pct     = stop_loss_pct,
        tp_pct       = take_profit_pct,
        min_hold     = min_hold_bars,
    )

    # 1-bar look-ahead prevention
    shifted    = np.empty_like(position_arr)
    shifted[0] = 0.0
    shifted[1:]= position_arr[:-1]

    # ── P&L: spread change normalised by Close price ──────────────────
    # spread[t] - spread[t-1] = how much the mispricing changed (in INR)
    # Dividing by close[t-1] converts to a fraction of portfolio value
    close   = df["A"].values
    spread  = df["spread"].values

    spread_ret = np.zeros(len(spread))
    spread_ret[1:] = (spread[1:] - spread[:-1]) / close[:-1]

    strat_ret = shifted * spread_ret

    # Transaction costs on position changes
    pos_change = np.abs(np.diff(shifted, prepend=0.0))
    cost       = pos_change * RT_COST

    net_ret    = strat_ret - cost

    # Clip extreme returns to prevent overflow (> ±20% per bar is unrealistic)
    net_ret = np.clip(net_ret, -0.20, 0.20)

    equity_arr = initial_capital * np.cumprod(1.0 + net_ret)
    equity     = pd.Series(equity_arr, index=df["DateTime"])

    df["signal"] = position_arr

    return BacktestResult(
        equity_curve = equity,
        positions    = pd.Series(shifted, index=df["DateTime"]),
        trades       = trades,
        signals      = df,
        n_trades     = len(trades),
    )


def _compute_positions(
    close, spread, zscore, raw_signal, is_eod, times,
    exit_zscore, stop_pct, tp_pct, min_hold,
):
    n        = len(close)
    position = np.zeros(n, dtype=np.float64)
    trades: List[Trade] = []

    pos          = 0.0
    start_idx    = 0
    entry_price  = 0.0
    entry_spread = 0.0
    hold_bars    = 0

    for i in range(n):
        c    = close[i]
        sp   = spread[i]
        z    = zscore[i]
        s    = raw_signal[i]
        eod  = is_eod[i]
        z_ok = (z == z)   # not NaN

        if pos == 0.0:
            if s != 0.0 and z_ok and not eod:
                pos          = s
                start_idx    = i
                entry_price  = c
                entry_spread = sp
                hold_bars    = 0
        else:
            hold_bars += 1
            # P&L = spread movement / entry Close price
            gross_pnl = pos * (sp - entry_spread) / entry_price if entry_price > 0 else 0.0

            if   gross_pnl <= -stop_pct:
                reason = "stop"
            elif gross_pnl >= tp_pct:
                reason = "tp"
            elif z_ok and abs(z) < exit_zscore and hold_bars >= min_hold:
                reason = "zscore"
            elif eod:
                reason = "eod"
            elif z_ok and s != 0.0 and s != pos and hold_bars >= min_hold:
                reason = "flip"
            else:
                reason = None

            if reason is not None:
                position[start_idx:i] = pos
                net = gross_pnl - RT_COST
                trades.append(Trade(
                    entry_time    = pd.Timestamp(times[start_idx]),
                    exit_time     = pd.Timestamp(times[i]),
                    direction     = int(pos),
                    entry_price   = entry_price,
                    exit_price    = c,
                    entry_spread  = entry_spread,
                    exit_spread   = sp,
                    pnl_pct       = net,
                    duration_bars = i - start_idx,
                    exit_reason   = reason,
                ))
                pos = 0.0

                if reason == "flip" and not eod:
                    pos          = s
                    start_idx    = i
                    entry_price  = c
                    entry_spread = sp
                    hold_bars    = 0

    if pos != 0.0:
        position[start_idx:] = pos
        gross = pos * (spread[-1] - entry_spread) / entry_price
        trades.append(Trade(
            entry_time    = pd.Timestamp(times[start_idx]),
            exit_time     = pd.Timestamp(times[-1]),
            direction     = int(pos),
            entry_price   = entry_price,
            exit_price    = close[-1],
            entry_spread  = entry_spread,
            exit_spread   = spread[-1],
            pnl_pct       = gross - RT_COST,
            duration_bars = len(close) - 1 - start_idx,
            exit_reason   = "end",
        ))

    return position, trades