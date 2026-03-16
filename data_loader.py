"""
data_loader.py
Loads BankNifty minute data and computes intraday VWAP as the second series.

Two-series relationship:
  A = Close price          (where trades execute)
  B = Intraday VWAP        (volume-weighted fair value, resets each day)

VWAP = cumsum(Typical_Price × Volume) / cumsum(Volume)  per calendar day
If Volume is unavailable, Typical Price rolling mean is used as a proxy.

Economic rationale:
  VWAP is the institutional benchmark — large funds execute relative to VWAP.
  Price deviations from VWAP represent temporary order-flow imbalances that
  institutions systematically correct, making Close−VWAP a tradeable spread.
"""

import os
import numpy as np
import pandas as pd


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    print(f"[DataLoader] Loading: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  Raw rows: {len(df):,}")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    print(f"  After NaN drop: {len(df):,}  (removed {before - len(df):,})")

    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        dayfirst=True, errors="coerce"
    )
    df.dropna(subset=["DateTime"], inplace=True)
    df = df.sort_values("DateTime").reset_index(drop=True)

    df = _remove_outliers(df, "Close", window=200, threshold=5.0)
    df = _validate_ohlc(df)

    print(f"  After cleaning: {len(df):,}")
    print(f"  Date range: {df['DateTime'].min()}  →  {df['DateTime'].max()}")
    return df.reset_index(drop=True)


def build_two_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct two economically distinct, cointegrated series:

      A = Close price     (transaction price)
      B = Intraday VWAP   (volume-weighted fair value)

    VWAP resets at the start of each trading day (09:15).
    This mirrors the institutional benchmark used by all major funds.

    The spread A − B = Close − VWAP is:
      - Stationary within each day (bounded around zero by construction)
      - Mean-reverting: institutions pull price back to VWAP throughout day
      - Economically meaningful: standard institutional trading signal
    """
    out = df[["DateTime", "High", "Low", "Close"]].copy()
    out["A"] = df["Close"].values

    # Typical price for VWAP numerator
    out["typical"] = (df["High"] + df["Low"] + df["Close"]) / 3.0

    # Use Volume if available, else proxy with constant (degrades to TWAP)
    if "Volume" in df.columns and df["Volume"].notna().sum() > 0:
        out["vol"] = df["Volume"].clip(lower=1).fillna(1)
        print("  VWAP: using actual volume")
    else:
        out["vol"] = 1.0
        print("  VWAP: volume unavailable — using Typical Price TWAP as proxy")

    # Intraday cumulative VWAP (reset each calendar day)
    out["date"] = out["DateTime"].dt.date
    out["tp_v"] = out["typical"] * out["vol"]

    out["cum_tp_v"] = out.groupby("date")["tp_v"].cumsum()
    out["cum_vol"]  = out.groupby("date")["vol"].cumsum()
    out["B"]        = out["cum_tp_v"] / out["cum_vol"]   # VWAP

    result = out[["DateTime", "A", "B"]].copy()
    print(f"  A (Close) mean : {result['A'].mean():.2f}")
    print(f"  B (VWAP)  mean : {result['B'].mean():.2f}")
    return result.reset_index(drop=True)


def get_data_summary(df: pd.DataFrame) -> dict:
    return {
        "total_rows":  len(df),
        "date_range":  (df["DateTime"].min(), df["DateTime"].max()),
        "close_mean":  df["Close"].mean(),
        "close_min":   df["Close"].min(),
        "close_max":   df["Close"].max(),
    }


def _remove_outliers(df, column, window=200, threshold=5.0):
    rm   = df[column].rolling(window=window, min_periods=50).mean()
    rs   = df[column].rolling(window=window, min_periods=50).std().replace(0, np.nan)
    z    = (df[column] - rm) / rs
    mask = (z.abs() < threshold) | z.isna()
    print(f"    Outliers removed from '{column}': {(~mask).sum():,}")
    return df[mask].reset_index(drop=True)


def _validate_ohlc(df):
    mask = (
        (df["High"] >= df["Low"])
        & (df["High"] >= df["Open"])
        & (df["High"] >= df["Close"])
        & (df["Low"]  <= df["Open"])
        & (df["Low"]  <= df["Close"])
        & (df["Open"] > 0)
        & (df["Close"] > 0)
    )
    return df[mask].reset_index(drop=True)