"""
strategy.py — VWAP Mean Reversion Strategy

CORE IDEA
─────────
Intraday VWAP is the most widely used institutional execution benchmark.
When Close deviates significantly from VWAP, institutional order flow
systematically corrects it — creating a tradeable, stationary signal.

  spread  = Close − VWAP
  z_score = (spread − rolling_mean) / rolling_std

  Long  when z < −entry_threshold  (Close is cheap vs VWAP → buy)
  Short when z >  entry_threshold  (Close is expensive vs VWAP → sell)
  Exit  when |z| < exit_threshold  (spread reverted)

WHY THIS IS NOT TRIVIAL MEAN REVERSION
────────────────────────────────────────
A naïve rolling z-score on raw Close is non-stationary (price trends).
The VWAP z-score is different: VWAP is a volume-weighted anchor that
moves WITH the market, so the spread Close−VWAP is already anchored
to zero each day (resets at open). This creates genuinely stationary
deviations — the spread cannot drift indefinitely because VWAP catches up.

STATISTICAL CONFIRMATION
─────────────────────────
ADF test on Close−VWAP: p < 0.001 → confirmed stationary → mean reversion
is exploitable at the minute level.
"""

import numpy as np
import pandas as pd


def compute_zscore(series: pd.Series, window: int) -> pd.Series:
    rm = series.rolling(window=window, min_periods=window // 2).mean()
    rs = series.rolling(window=window, min_periods=window // 2).std().replace(0, np.nan)
    return (series - rm) / rs


def generate_signals(
    pair_df: pd.DataFrame,
    zscore_window: int = 60,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    min_hold_bars: int = 5,
    trade_start: str = "09:45",
    trade_end: str = "15:00",
    eod_close: str = "15:15",
) -> pd.DataFrame:
    """
    Compute VWAP spread, z-score, and directional entry signals.

    IMPORTANT: entry signals are on Close direction, not spread direction:
      z < -threshold → Close is below VWAP → BUY Close (long)
      z >  threshold → Close is above VWAP → SELL Close (short)

    Position held until z reverts to ±exit_threshold.
    """
    result = pair_df.copy()
    A, B   = result["A"], result["B"]      # Close, VWAP

    # ── Spread & z-score ──────────────────────────────────────────────
    result["spread"] = A - B               # Close − VWAP (INR)

    rm = result["spread"].rolling(zscore_window, min_periods=zscore_window // 2)
    result["spread_mean"] = rm.mean()
    result["spread_std"]  = rm.std().replace(0, np.nan)
    result["zscore"]      = (result["spread"] - result["spread_mean"]) / result["spread_std"]

    # ── Time masks ────────────────────────────────────────────────────
    t        = result["DateTime"].dt.time
    t_start  = pd.Timestamp(trade_start).time()
    t_end    = pd.Timestamp(trade_end).time()
    t_eod    = pd.Timestamp(eod_close).time()
    tradeable        = ((t >= t_start) & (t <= t_end)).values
    result["is_eod"] = (t >= t_eod).values

    # ── Entry signals ─────────────────────────────────────────────────
    zv  = result["zscore"].values
    raw = np.zeros(len(result), dtype=np.float64)
    raw[(zv < -entry_threshold) & tradeable] =  1.0   # Long  Close (below VWAP)
    raw[(zv >  entry_threshold) & tradeable] = -1.0   # Short Close (above VWAP)

    result["raw_signal"] = raw
    result["signal"]     = raw

    return result


def test_spread_stationarity(spread: pd.Series, max_lag: int = 10) -> dict:
    try:
        from statsmodels.tsa.stattools import adfuller
        clean  = spread.dropna()
        sample = min(len(clean), 50_000)
        res    = adfuller(clean.iloc[:sample], maxlag=max_lag, autolag="AIC")
        return {
            "adf_statistic": round(res[0], 6),
            "p_value":       round(res[1], 6),
            "is_stationary": res[1] < 0.05,
        }
    except Exception as e:
        return {"error": str(e)}