# Multi-Asset Portfolio Analyser

A Python tool that pulls **live market data** from Yahoo Finance and tracks a
mixed portfolio of Malaysian equities, US equities, and crypto. It computes
the full set of risk-adjusted performance metrics a real fund report would
contain — Sharpe, Sortino, Max Drawdown, Beta, Value-at-Risk, return
attribution — and exports both an interactive Plotly dashboard and a
LinkedIn-ready report image.

> Project 3 in my Fintech portfolio series.
> Author: **Jolly Chenn** — [github.com/JollyChenn](https://github.com/JollyChenn)

![Portfolio Review](portfolio_report.png)

---

## What it does

- **Pulls daily closing prices** for every ticker via `yfinance` (no API key).
- **Per-asset metrics**:
  - Total return %
  - Annualised volatility
  - **Sharpe** — return per unit of total risk
  - **Sortino** — return per unit of *downside* risk
  - **Max Drawdown** — worst peak-to-trough loss
  - **Beta** — sensitivity to the S&P 500
  - **VaR 95%** — $ loss on a typical bad day (5th-percentile, historical)
  - **CVaR 95%** — average loss in the worst 5% of days (expected shortfall)
  - **Contribution %** — share of total portfolio P&L driven by this position
- **Portfolio-level metrics**:
  - Total value & total return
  - Value-weighted Sharpe and Sortino
  - Portfolio max drawdown
  - Portfolio 1-day VaR and CVaR (95%)
- **Benchmarks** cumulative return against:
  - S&P 500 (`^GSPC`)
  - KLCI Malaysia (`^KLSE`)
- **Two outputs**:
  - `dashboard.html` — interactive 6-panel Plotly dashboard:
    equity curve, drawdown, rolling 30-day Sharpe, allocation, return-by-
    holding, P&L contribution, risk-return bubble chart, **correlation
    heatmap**.
  - `portfolio_report.png` — editorial-style summary image ready for sharing.

---

## Quick start

```bash
# 1. Create a virtual environment
python -m venv venv

# 2. Activate it
venv\Scripts\activate            # Windows
source venv/bin/activate          # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the analyser
python portfolio_analyser.py
```

This prints the portfolio summary and writes `dashboard.html` + `portfolio_report.png`.

### CLI options

```bash
python portfolio_analyser.py --help
```

| Flag | Default | What it does |
|---|---|---|
| `--portfolio FILE` | (built-in) | Load a custom portfolio from JSON (see `portfolio.example.json`) |
| `--lookback DAYS` | `365` | Days of price history to fetch |
| `--risk-free RATE` | `0.03` | Annual risk-free rate as a decimal |
| `--output-dir DIR` | `.` | Where to write the HTML / PNG |
| `--no-dashboard` | — | Skip the interactive HTML |
| `--no-report` | — | Skip the editorial PNG |

### Use a custom portfolio

```bash
python portfolio_analyser.py --portfolio my_portfolio.json --lookback 730
```

Your JSON file maps each ticker to its `name`, `class`, and `units`:

```json
{
  "AAPL":    {"name": "Apple",   "class": "US Stock", "units": 20},
  "BTC-USD": {"name": "Bitcoin", "class": "Crypto",   "units": 0.15}
}
```

See `portfolio.example.json` for a full example.

---

## Default portfolio

| Ticker     | Name        | Class     | Units |
|------------|-------------|-----------|-------|
| 1155.KL    | Maybank     | MY Stock  | 500   |
| 5347.KL    | Tenaga      | MY Stock  | 300   |
| 1295.KL    | Public Bank | MY Stock  | 800   |
| AAPL       | Apple       | US Stock  | 20    |
| MSFT       | Microsoft   | US Stock  | 15    |
| GOOGL      | Alphabet    | US Stock  | 10    |
| BTC-USD    | Bitcoin     | Crypto    | 0.15  |
| ETH-USD    | Ethereum    | Crypto    | 2.0   |

---

## Sample output

```
--- Portfolio Summary ---
 Ticker        Name    Class  Units    Price    Value  Return %  Volatility %  Sharpe  Sortino  Max DD %   Beta  VaR 95% $  Contribution %
1155.KL     Maybank MY Stock 500.00    11.18 5,590.00     22.76         12.40    0.96     1.11    -13.41   0.07      60.35            7.01
1295.KL Public Bank MY Stock 800.00     4.95 3,960.00     23.56         14.77    0.86     1.21     -8.24  -0.02      63.37            5.11
   AAPL       Apple US Stock  20.00   298.01 5,960.20     48.85         18.78    1.40     1.84    -13.80   0.89     100.10           13.23
   MSFT   Microsoft US Stock  15.00   379.40 5,691.00    -19.89         21.44   -0.75    -0.78    -33.91   0.86     129.87           -9.56
  GOOGL    Alphabet US Stock  10.00   368.03 3,680.30    121.48         24.36    2.26     3.83    -20.37   1.30      79.15           13.66
BTC-USD     Bitcoin   Crypto   0.15 63540.84 9,531.13    -38.49         35.91   -0.84    -1.14    -51.21   1.59     352.15          -40.35

Total value:              $42,184.59
Total return:             -6.14%
Max drawdown:             -27.13%
Weighted Sharpe:          0.31
Weighted Sortino:         0.49
95% VaR (1-day):          $854  (2.02%)
95% CVaR (1-day):         $1,177  (2.79%)
```

*Numbers come from a real run; yours will differ as prices update.*

The headline finding is in the Contribution column — **Bitcoin alone drove
40% of the total portfolio P&L (in absolute terms)**, mostly negative. Pure
diversification by name count hid concentration risk by **P&L exposure**.

---

## Methodology

| Metric | Formula | What it tells you |
|---|---|---|
| **Volatility** | `std(daily_returns) × √252` | Annualised swing size. Lower = steadier. |
| **Sharpe** | `(mean_return − rf) / volatility` | Risk-adjusted return. Penalises *all* volatility. |
| **Sortino** | `(mean_return − rf) / downside_vol` | Like Sharpe, but only counts *losing* days. |
| **Max Drawdown** | `min((price − cummax) / cummax)` | Worst-case loss from a previous high. |
| **Beta vs S&P 500** | `cov(asset, SPX) / var(SPX)` | >1 amplifies market; <1 dampens; ~0 uncorrelated. |
| **VaR 95% (1-day)** | `−quantile(returns, 0.05)` | Loss you'd exceed on the worst 1 day in 20 (historical). |
| **CVaR 95%** | `−mean(returns ≤ VaR cutoff)` | Average loss *on* those worst 1-in-20 days. |
| **Contribution %** | `position_pnl / Σ\|position_pnl\|` | Each position's share of total absolute P&L. |
| **Rolling Sharpe** | 30-day window, annualised | Time-varying risk-adjusted performance. |

- Risk-free rate: **3%** (Malaysia OPR proxy). Override with `--risk-free`.
- Trading days: **252** per year.
- Crypto volatility is annualised over 252 days for cross-asset comparability,
  even though crypto trades 24/7.
- VaR / CVaR are **historical** (empirical percentile, no normality assumption).

---

## Tech stack

- **Python 3.10+** with type hints
- **yfinance** — Yahoo Finance market data
- **pandas / numpy** — return and risk calculations
- **plotly** — interactive HTML dashboard
- **matplotlib** — static editorial report image

---

## Caveats & next steps

- **Lookback is configurable** via `--lookback` but defaults to 365 days.
  Longer windows give more reliable estimates but less recency.
- **Beta is one-factor.** A real CAPM-style regression would also separate
  alpha and idiosyncratic risk; here I report the raw covariance ratio.
- **No transaction costs** are modelled — these are gross returns.
- **VaR is historical**, not parametric or Monte Carlo. Easy to overfit on
  short windows; a stress-test module is on the roadmap.
- **Crypto trades 24/7** but is annualised at 252 days for cross-asset
  comparability. Some practitioners use 365.
- Roadmap: rolling Sharpe vs benchmark, factor decomposition
  (size / value / momentum), CSV portfolio input, scheduled refresh.

---

## Previous projects in this series

- **Project 1** — Credit Risk PD Model: logistic regression, SHAP,
  Basel II, ROC-AUC 0.865.
- **Project 2** — Credit Card Fraud Detection: Random Forest, class
  weighting, ROC-AUC 0.972, recall 88.8%, SHAP, F2-optimised threshold.
