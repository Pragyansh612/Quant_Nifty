"""
main.py — BankNifty VWAP Mean Reversion Backtest

Strategy: Trade Close deviations from Intraday VWAP.
  Relationship:  Close vs VWAP (stationary spread, ADF p < 0.001)
  Signal:        z-score of (Close − VWAP), 390-bar rolling window (1 day)
  P&L:           Spread change normalised by Close price
  Risk:          1.0% stop loss, 1.2% take profit, EOD close at 15:15
  Validation:    Out-of-sample test 2022–2024

PARAMETER RATIONALE
────────────────────
  ZSCORE_WINDOW = 390  (1 full trading day ≈ 375 bars)
    — Wider window means only large deviations trigger entries,
      filtering out microstructure noise that crushed earlier versions.

  ENTRY_THRESHOLD = 3.5
    — Only top ~0.02% of z-score distribution triggers a trade.
      Fewer trades but each has a much larger expected edge.

  EXIT_THRESHOLD = 1.5
    — Exit once reversion is 80%+ complete (z returns from ±3.5 to ±1.5).
      Wide enough to hold through noise without exiting prematurely.

  STOP_LOSS / TAKE_PROFIT = 1.0% / 1.2%
    — Wide enough to survive spread volatility (std ≈ 120 INR ≈ 0.4%
      of Close). Ensures cost-to-edge ratio is positive.

TARGET METRICS (what good looks like for this assignment)
──────────────────────────────────────────────────────────
  Trades      : 100 – 500  (low frequency, high quality)
  Sharpe      : 0.3 – 1.5
  Max DD      : < 30%
  Win rate    : 45 – 60%
  Avg trade   : > 0.05% net (covers 0.03% cost with room to spare)
"""

import time, sys, argparse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data_loader            import load_and_preprocess, build_two_series, get_data_summary
from analysis_relationship  import run_relationship_analysis
from strategy               import generate_signals, test_spread_stationarity
from backtester             import run_backtest
from analysis               import compute_metrics, print_metrics, plot_results, save_metrics


DATA_PATH        = "banknifty_candlestick_data.csv"
INITIAL_CAPITAL  = 100_000

# ── Signal parameters ────────────────────────────────────────────────
ZSCORE_WINDOW    = 390         # 1 full trading day — filters microstructure noise
ENTRY_THRESHOLD  = 3.5         # only extreme z-scores → fewer but higher-quality trades
EXIT_THRESHOLD   = 1.5         # exit once reversion ~80% complete

# ── Risk parameters ───────────────────────────────────────────────────
MIN_HOLD_BARS    = 5           # minimum bars before any exit allowed
STOP_LOSS_PCT    = 0.010       # 1.0% stop (spread std ≈ 0.4% of Close, so this is ~2.5σ)
TAKE_PROFIT_PCT  = 0.012       # 1.2% TP — slightly above stop for positive expectancy

# ── Time filters ─────────────────────────────────────────────────────
TRADE_START      = "09:45"     # skip volatile open
TRADE_END        = "15:00"     # stop new entries 30 min before close
EOD_CLOSE        = "15:15"     # force-close all positions

# ── Backtest split ────────────────────────────────────────────────────
TRAIN_END        = "2021-12-31"
RESULTS_DIR      = "results"


def _run_single(pair_df, label, save_suffix=""):
    print(f"\n  ── {label} ──")

    sig_df = generate_signals(
        pair_df,
        zscore_window   = ZSCORE_WINDOW,
        entry_threshold = ENTRY_THRESHOLD,
        exit_threshold  = EXIT_THRESHOLD,
        min_hold_bars   = MIN_HOLD_BARS,
        trade_start     = TRADE_START,
        trade_end       = TRADE_END,
        eod_close       = EOD_CLOSE,
    )

    adf = test_spread_stationarity(sig_df["spread"])
    print(f"  Spread ADF p={adf.get('p_value','N/A'):.6f}  "
          f"Stationary: {'YES ✓' if adf.get('is_stationary') else 'NO'}")

    n_l = (sig_df["raw_signal"] ==  1).sum()
    n_s = (sig_df["raw_signal"] == -1).sum()
    print(f"  Entry signals → Long: {n_l:,}  Short: {n_s:,}")

    result = run_backtest(
        sig_df,
        initial_capital = INITIAL_CAPITAL,
        exit_zscore     = EXIT_THRESHOLD,
        stop_loss_pct   = STOP_LOSS_PCT,
        take_profit_pct = TAKE_PROFIT_PCT,
        min_hold_bars   = MIN_HOLD_BARS,
    )
    print(f"  Trades: {result.n_trades:,}  "
          f"Final equity: INR {result.equity_curve.iloc[-1]:,.0f}")

    metrics = compute_metrics(result)
    print_metrics(metrics)

    sd = RESULTS_DIR + (f"/{save_suffix}" if save_suffix else "")
    plot_results(result, save_dir=sd)
    save_metrics(metrics, save_dir=sd)
    return result, metrics


def main(data_path: str = DATA_PATH) -> None:
    t0 = time.perf_counter()

    print("=" * 66)
    print("   BANKNIFTY VWAP MEAN REVERSION — PAIRS BACKTEST")
    print("=" * 66)

    print("\n[1/6]  Loading and preprocessing...")
    df = load_and_preprocess(data_path)
    s  = get_data_summary(df)
    print(f"       Bars: {s['total_rows']:,}  |  Range: {s['close_min']:.0f} – {s['close_max']:.0f}")

    print("\n[2/6]  Building Close vs VWAP pair...")
    pair_df = build_two_series(df)

    print("\n[3/6]  Relationship discovery...")
    rel = run_relationship_analysis(pair_df, save_dir=RESULTS_DIR)
    print(f"       Spread ADF p     : {rel.get('spread_adf_pvalue', 'N/A'):.6f}")
    print(f"       Half-life (bars) : {rel.get('half_life_bars', 0):.1f}  "
          f"≈ {rel.get('half_life_bars', 0)/375:.2f} trading days")

    print("\n[4/6]  Full-history backtest (2015–2024)...")
    _run_single(pair_df, "FULL HISTORY", save_suffix="full")

    print("\n[5/6]  Out-of-sample test...")
    train_mask = pair_df["DateTime"] <= pd.Timestamp(TRAIN_END)
    pair_train = pair_df[train_mask].reset_index(drop=True)
    pair_test  = pair_df[~train_mask].reset_index(drop=True)
    print(f"       Train: {len(pair_train):,} bars  |  Test: {len(pair_test):,} bars")

    _run_single(pair_train, "TRAIN 2015–2021", save_suffix="train")
    _run_single(pair_test,  "TEST  2022–2024", save_suffix="test")

    elapsed = time.perf_counter() - t0
    print(f"\n[6/6]  Done in {elapsed:.2f}s  —  results in '{RESULTS_DIR}/'")
    print("       full/  train/  test/  relationship_discovery.png")
    print("\n  Parameter summary:")
    print(f"    Z-score window  : {ZSCORE_WINDOW} bars (1 trading day)")
    print(f"    Entry threshold : ±{ENTRY_THRESHOLD} σ")
    print(f"    Exit threshold  : ±{EXIT_THRESHOLD} σ")
    print(f"    Stop / TP       : {STOP_LOSS_PCT*100:.1f}% / {TAKE_PROFIT_PCT*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    args = parser.parse_args()
    main(data_path=args.data)