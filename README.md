# BankNifty Mean Reversion Strategy

A systematic, rule-based trading strategy built on minute-level BankNifty data,
implementing a z-score mean reversion approach with a full backtesting engine.

---

## Strategy Explanation

### Relationship Identified

**Instrument**: BankNifty (NSE Bank Nifty 50 Index, minute bars)

We exploit **short-term mean reversion** in the BankNifty close price series.
The observed statistical relationship is:

> The price of BankNifty consistently reverts to its short-term rolling mean
> (≈ 1 trading day) after temporary deviations.

This is supported by the **Augmented Dickey-Fuller (ADF) test** applied to the
z-score series, which confirms stationarity (p < 0.05 in typical test runs),
justifying the mean-reversion assumption.

**Economic justification**:
- BankNifty is composed of highly liquid large-cap bank stocks, making it a
  prime candidate for high-frequency market-maker inventory reversion.
- Intraday oscillations around VWAP (institutional benchmark) are well-documented.
- Temporary order-flow imbalances in such a liquid market tend to revert quickly.

---

### Signal Definition
```
rolling_mean = Close.rolling(window=390).mean()
rolling_std  = Close.rolling(window=390).std()
z_score      = (Close - rolling_mean) / rolling_std

Entry Long  : z_score < -1.5  (price significantly below mean)
Entry Short : z_score >  1.5  (price significantly above mean)
Exit        : |z_score| < 0.3 (price has reverted to near mean)
```

**Window = 390 bars** corresponds to approximately one NSE trading day
(09:15 → 15:30 = 375 minutes; 390 provides a small buffer).

---

### Cost Model

| Parameter          | Value   |
|--------------------|---------|
| Transaction cost   | 0.01%   |
| Slippage (per side)| 0.005%  |
| Total round-trip   | ≈ 0.03% |
| Execution          | Next bar open (signal shift by 1 bar — no look-ahead) |

---

## Project Architecture
```
project/
├── data_loader.py   — Load, clean, outlier-remove, validate OHLC
├── strategy.py      — Z-score computation & stateful signal generation
├── backtester.py    — Vectorised backtest, cost model, trade extraction
├── analysis.py      — Metrics, printing, and all visualisations
├── main.py          — Entry point / orchestrator
├── results/         — Auto-created: PNGs + metrics.csv
└── README.md
```

---

## How to Run
```bash
pip install -r requirements.txt

# Default path
python main.py

# Custom CSV path
python main.py --data /path/to/banknifty_candlestick_data.csv
```

Typical runtime: **under 30 seconds** on a standard laptop.

---

## Assumptions

1. **Single asset** — The available dataset contains only BankNifty.
   True multi-asset pair trading (cointegration) would require a second correlated
   instrument (e.g., BankNifty futures vs spot, or Nifty50 vs BankNifty).
2. **Fractional position sizing** — 100% of capital is deployed per signal bar
   (no leverage). In production, position size would be scaled by ATR or Kelly.
3. **Continuous compounding** — Returns are compounded bar-by-bar.
4. **No gap risk** — Overnight or holiday gaps are not explicitly modelled.
5. **Market orders** — All fills assumed at close of the signal bar (next bar open proxy).

---

## Limitations

- **Single instrument** limits true statistical arbitrage (no hedge leg).
- **Fixed parameters** (window, thresholds) — optimal values shift over different
  market regimes.
- **No regime detection** — The strategy performs differently in trending vs
  mean-reverting markets; no filter is applied.
- **Integer position sizing** — Real lot sizes on NSE (1 lot = 25 units) are
  ignored for simplicity.
- **No capacity analysis** — At high frequency, market impact could be larger
  than the 0.005% slippage assumption.

---

## Potential Improvements

1. **True pairs trading** — Add Nifty50 as a second leg; test for cointegration
   and trade the stationary spread.
2. **Adaptive parameters** — Use a rolling optimisation window to update thresholds
   as the regime changes.
3. **Regime filter** — Suppress signals during trending periods (e.g., ADX > 25).
4. **Volatility-adjusted position sizing** — Scale position size inversely with
   rolling ATR (constant risk per trade).
5. **Out-of-sample testing** — Walk-forward validation to guard against
   parameter overfitting.
6. **Multiple simultaneous pairs** — Portfolio-level risk allocation with
   correlation-aware position limits.

---

## Performance Summary

*(Figures produced by running `python main.py` on the full 2015-2024 dataset)*

| Metric                  | Value (example) |
|-------------------------|-----------------|
| Total Return (%)        | see results/    |
| Annualized Return (%)   | see results/    |
| Sharpe Ratio            | see results/    |
| Max Drawdown (%)        | see results/    |
| Win Rate (%)            | see results/    |
| Avg Trade Duration (bars)| see results/   |
| Number of Trades        | see results/    |

Run `python main.py` to generate the full report.

---

## AI Assistance

**Tools used**: Claude (Anthropic)

**Used for**:
- Pandas/NumPy syntax (rolling windows, vectorised assignments)
- Matplotlib layout (GridSpec multi-panel figure)
- Docstring formatting

**All design decisions made independently**:
- Strategy selection (z-score mean reversion over momentum / cointegration)
- Window and threshold choices and their economic justification
- Backtest cost model and look-ahead avoidance logic
- Trade extraction logic and performance metric definitions
- Overall module architecture