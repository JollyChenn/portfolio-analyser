"""
Multi-Asset Portfolio Analyser
================================
Tracks a mixed portfolio of Malaysian stocks, US stocks, and crypto.
Computes the full set of risk-adjusted performance metrics (Sharpe, Sortino,
Max Drawdown, Beta, Value-at-Risk, return contribution), then exports both
an interactive Plotly dashboard and a LinkedIn-ready editorial report image.

Usage:
    python portfolio_analyser.py
    python portfolio_analyser.py --portfolio my_portfolio.json --lookback 730
    python portfolio_analyser.py --no-report      # dashboard only
    python portfolio_analyser.py --risk-free 0.04 --output-dir out

Author: Jolly Chenn (github.com/JollyChenn)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. DEFAULT PORTFOLIO CONFIGURATION
# ---------------------------------------------------------------------------
# Edit this dictionary to match the assets you actually own, OR provide a
# JSON file via --portfolio my_portfolio.json. See portfolio.example.json
# for the expected format.
#
# Conventions:
#   - Malaysian (Bursa) tickers use the ".KL" suffix on Yahoo Finance
#   - Crypto uses the "-USD" suffix
#   - 'units' = number of shares / coins held

DEFAULT_PORTFOLIO: dict[str, dict[str, Any]] = {
    # --- Malaysian stocks (Bursa Malaysia) ---
    "1155.KL": {"name": "Maybank",      "class": "MY Stock", "units": 500},
    "5347.KL": {"name": "Tenaga",       "class": "MY Stock", "units": 300},
    "1295.KL": {"name": "Public Bank",  "class": "MY Stock", "units": 800},

    # --- US stocks ---
    "AAPL":    {"name": "Apple",        "class": "US Stock", "units": 20},
    "MSFT":    {"name": "Microsoft",    "class": "US Stock", "units": 15},
    "GOOGL":   {"name": "Alphabet",     "class": "US Stock", "units": 10},

    # --- Crypto ---
    "BTC-USD": {"name": "Bitcoin",      "class": "Crypto",   "units": 0.15},
    "ETH-USD": {"name": "Ethereum",     "class": "Crypto",   "units": 2.0},
}

# Benchmarks shown on the equity curve and used for beta calculation.
BENCHMARKS: dict[str, str] = {
    "^GSPC": "S&P 500 (US)",
    "^KLSE": "KLCI (Malaysia)",
}

# Constants — defaults that can be overridden by CLI flags.
DEFAULT_RISK_FREE_RATE: float = 0.03    # 3% Malaysia OPR proxy
DEFAULT_LOOKBACK_DAYS: int = 365
TRADING_DAYS: int = 252
VAR_CONFIDENCE: float = 0.05            # 5% tail => 95% VaR
ROLLING_WINDOW: int = 30                # days for rolling Sharpe


# ---------------------------------------------------------------------------
# 2. CONFIG LOADING
# ---------------------------------------------------------------------------
def load_portfolio(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load a portfolio from JSON, or return the built-in default.

    The JSON file must be an object mapping each TICKER to a dict with
    'name', 'class', and 'units' keys. Validation is strict because a typo
    here would silently corrupt every downstream metric.
    """
    if path is None:
        return DEFAULT_PORTFOLIO

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Portfolio file not found: {p}")

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not data:
        raise ValueError(f"Portfolio file {p} must be a non-empty JSON object.")

    for ticker, info in data.items():
        if not isinstance(info, dict):
            raise ValueError(f"Portfolio entry '{ticker}' must be a JSON object.")
        for required in ("name", "class", "units"):
            if required not in info:
                raise ValueError(
                    f"Portfolio entry '{ticker}' is missing required field "
                    f"'{required}'."
                )

    print(f"Loaded {len(data)} positions from {p}")
    return data


# ---------------------------------------------------------------------------
# 3. DATA FETCHING
# ---------------------------------------------------------------------------
def fetch_prices(tickers: list[str], days: int) -> pd.DataFrame:
    """Download daily closing prices for the given tickers from Yahoo Finance.

    Returns a DataFrame with one column per ticker and one row per date.
    Missing values are forward-filled (e.g. crypto Sundays use Friday's close),
    then any remaining incomplete rows are dropped so every metric is computed
    over a consistent date range.
    """
    import yfinance as yf

    end = dt.date.today()
    start = end - dt.timedelta(days=days)

    print(f"Downloading {days} days of prices for {len(tickers)} tickers...")
    try:
        raw = yf.download(
            tickers,
            start=start.isoformat(),
            end=end.isoformat(),
            progress=False,
            auto_adjust=True,
        )
    except Exception as e:
        raise RuntimeError(
            f"Yahoo Finance download failed: {e}. "
            "Check your internet connection and the ticker symbols."
        ) from e

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    # Surface any tickers that came back empty so the user can spot typos.
    missing = [
        t for t in tickers
        if t not in prices.columns or prices[t].dropna().empty
    ]
    if missing:
        print(f"  ! No data returned for: {', '.join(missing)}")

    prices = prices.dropna(how="all").ffill().dropna()
    if prices.empty:
        raise RuntimeError(
            "No usable price data returned — every row had a missing value. "
            "Check ticker symbols and try again."
        )

    print(f"Got {len(prices)} aligned trading days "
          f"({prices.index[0].date()} -> {prices.index[-1].date()}).")
    return prices


# ---------------------------------------------------------------------------
# 4. METRIC HELPERS
# ---------------------------------------------------------------------------
def compute_var_cvar(
    returns: pd.Series, confidence: float = VAR_CONFIDENCE
) -> tuple[float, float]:
    """1-day historical 95% Value-at-Risk and Conditional VaR.

    Returns both as positive decimals representing loss magnitude
    (e.g. 0.025 = a 2.5% loss). CVaR is the average of losses in the worst
    `confidence` tail — i.e. "if today is a bad day, how bad on average?".
    """
    if len(returns) < 20:
        return 0.0, 0.0
    cutoff = float(np.quantile(returns, confidence))
    var = -cutoff
    tail = returns[returns <= cutoff]
    cvar = -float(tail.mean()) if len(tail) > 0 else var
    return max(var, 0.0), max(cvar, 0.0)


def compute_drawdown(series: pd.Series) -> pd.Series:
    """Running drawdown as a percentage series (always <= 0)."""
    cummax = series.cummax()
    return (series - cummax) / cummax * 100


def compute_portfolio_curve(
    prices: pd.DataFrame,
    portfolio: dict[str, dict[str, Any]],
) -> pd.Series:
    """Daily total portfolio value over time (sum of units * price)."""
    curve = pd.Series(0.0, index=prices.index)
    for ticker, info in portfolio.items():
        if ticker in prices.columns:
            curve = curve.add(prices[ticker] * info["units"], fill_value=0)
    return curve.dropna()


def compute_rolling_sharpe(
    daily_returns: pd.Series,
    window: int = ROLLING_WINDOW,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> pd.Series:
    """Rolling annualised Sharpe ratio over a given lookback window.

    A flat-zero line means risk-adjusted return is currently nil; a line that
    keeps falling means the recent risk per unit of return is rising.
    """
    rf_daily = risk_free / TRADING_DAYS
    excess = daily_returns - rf_daily
    return (
        excess.rolling(window).mean() / excess.rolling(window).std()
        * np.sqrt(TRADING_DAYS)
    )


def compute_correlation_matrix(
    prices: pd.DataFrame,
    portfolio: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Daily-return correlation matrix between portfolio holdings.

    Uses human-readable asset names for labels (easier to read on a heatmap
    than '1155.KL' etc.). Values are in [-1, +1].
    """
    cols = [t for t in portfolio if t in prices.columns]
    returns = prices[cols].pct_change().dropna()
    rename_map = {t: portfolio[t]["name"] for t in cols}
    return returns.rename(columns=rename_map).corr()


def normalise(series: pd.Series) -> pd.Series:
    """Rebase a series to 100 at the start (for fair side-by-side comparison)."""
    return series / series.iloc[0] * 100


def compute_holdings(
    prices: pd.DataFrame,
    portfolio: dict[str, dict[str, Any]],
    benchmark_ticker: str | None = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """Per-asset summary with the full set of risk-adjusted metrics.

    Columns produced:
        Ticker, Name, Class, Units, Price, Value
        Return %        — total return over the lookback window
        Volatility %    — annualised std-dev of daily returns
        Sharpe          — (excess return) / volatility
        Sortino         — (excess return) / downside-only volatility
        Max DD %        — worst peak-to-trough drawdown (negative)
        Beta            — sensitivity to the benchmark (1 = market, 0 = none)
        VaR 95% $       — $ loss on a typical bad day (5th-percentile)
        CVaR 95% %      — average loss in the worst 5% of days
        PnL $           — current value minus cost basis (start price * units)
        Contribution %  — share of total portfolio P&L from this position
    """
    bench_returns: pd.Series | None = None
    if benchmark_ticker is not None and benchmark_ticker in prices.columns:
        bench_returns = prices[benchmark_ticker].pct_change().dropna()

    rows: list[dict[str, Any]] = []
    for ticker, info in portfolio.items():
        if ticker not in prices.columns:
            print(f"  ! Skipping {ticker} (no data)")
            continue

        series = prices[ticker].dropna()
        if len(series) < 2:
            print(f"  ! Skipping {ticker} (insufficient history)")
            continue

        start_price = float(series.iloc[0])
        end_price = float(series.iloc[-1])
        units = float(info["units"])

        total_return = (end_price / start_price) - 1
        daily_returns = series.pct_change().dropna()
        volatility = float(daily_returns.std() * np.sqrt(TRADING_DAYS))
        mean_annual_return = float(daily_returns.mean() * TRADING_DAYS)

        # Sharpe: classic risk-adjusted return
        sharpe = (
            (mean_annual_return - risk_free) / volatility
            if volatility > 0 else 0.0
        )

        # Sortino: like Sharpe but only counts *losing* days as risk.
        # A high-Sortino asset trends up smoothly rather than zig-zagging.
        downside = daily_returns[daily_returns < 0]
        downside_vol = (
            float(downside.std() * np.sqrt(TRADING_DAYS))
            if len(downside) > 1 else 0.0
        )
        sortino = (
            (mean_annual_return - risk_free) / downside_vol
            if downside_vol > 0 else 0.0
        )

        # Max Drawdown: worst peak-to-trough loss over the period
        cummax = series.cummax()
        drawdown = (series - cummax) / cummax
        max_dd = float(drawdown.min())

        # Beta vs benchmark (>1 amplifies market moves, <1 dampens, ~0 uncorrelated)
        beta = 0.0
        if bench_returns is not None:
            aligned = pd.concat(
                [daily_returns, bench_returns], axis=1, join="inner"
            ).dropna()
            aligned.columns = ["a", "b"]
            if len(aligned) > 1 and aligned["b"].var() > 0:
                beta = float(
                    aligned["a"].cov(aligned["b"]) / aligned["b"].var()
                )

        # 95% Value-at-Risk + Conditional VaR (Expected Shortfall)
        var_pct, cvar_pct = compute_var_cvar(daily_returns)
        position_value = end_price * units
        var_dollar = var_pct * position_value
        pnl_dollar = position_value - (start_price * units)

        rows.append({
            "Ticker": ticker,
            "Name": info["name"],
            "Class": info["class"],
            "Units": units,
            "Price": end_price,
            "Value": position_value,
            "Return %": total_return * 100,
            "Volatility %": volatility * 100,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max DD %": max_dd * 100,
            "Beta": beta,
            "VaR 95% $": var_dollar,
            "CVaR 95% %": cvar_pct * 100,
            "PnL $": pnl_dollar,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        # Each position's share of total P&L (positive AND negative contributors
        # are normalised by the absolute portfolio P&L so signs stay intuitive).
        total_abs_pnl = df["PnL $"].abs().sum()
        df["Contribution %"] = (
            df["PnL $"] / total_abs_pnl * 100 if total_abs_pnl != 0 else 0.0
        )
    return df


# ---------------------------------------------------------------------------
# 5. DASHBOARD (interactive HTML via Plotly)
# ---------------------------------------------------------------------------
def build_dashboard(
    holdings: pd.DataFrame,
    port_curve: pd.Series,
    bench_curves: dict[str, pd.Series],
    corr_matrix: pd.DataFrame,
    rolling_sharpe: pd.Series,
    out_path: str = "dashboard.html",
) -> None:
    """Write an interactive 6-panel Plotly dashboard to `out_path`."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    total_value = float(holdings["Value"].sum())
    total_ret = float((port_curve.iloc[-1] / port_curve.iloc[0] - 1) * 100)
    best = holdings.loc[holdings["Return %"].idxmax()]
    worst = holdings.loc[holdings["Return %"].idxmin()]
    weights = holdings["Value"] / total_value
    avg_sharpe = float((holdings["Sharpe"] * weights).sum())
    avg_sortino = float((holdings["Sortino"] * weights).sum())
    port_dd_series = compute_drawdown(port_curve)
    port_dd = float(port_dd_series.min())

    fig = make_subplots(
        rows=6, cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{"type": "domain"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"colspan": 2}, None],
        ],
        subplot_titles=(
            "Portfolio value vs benchmarks (rebased to 100)",
            "Portfolio drawdown (% below running peak)",
            f"Rolling {ROLLING_WINDOW}-day Sharpe ratio (annualised)",
            "Allocation by asset class",
            "Return % by holding",
            "Contribution to portfolio P&L ($)",
            "Risk vs return (bubble size = position value)",
            "Daily-return correlation between holdings",
        ),
        vertical_spacing=0.055,
        horizontal_spacing=0.12,
        row_heights=[0.15, 0.12, 0.12, 0.20, 0.18, 0.23],
    )

    # Row 1: equity vs benchmarks
    fig.add_trace(go.Scatter(
        x=port_curve.index, y=normalise(port_curve),
        name="My Portfolio", line=dict(color="#1D9E75", width=3)),
        row=1, col=1)
    palette = ["#888780", "#378ADD"]
    for (label, series), col_hex in zip(bench_curves.items(), palette):
        fig.add_trace(go.Scatter(
            x=series.index, y=normalise(series),
            name=label, line=dict(color=col_hex, width=1.5, dash="dot")),
            row=1, col=1)

    # Row 2: portfolio drawdown
    fig.add_trace(go.Scatter(
        x=port_dd_series.index, y=port_dd_series.values,
        name="Drawdown", fill="tozeroy",
        line=dict(color="#A23B1E", width=1.2),
        fillcolor="rgba(162, 59, 30, 0.25)",
        showlegend=False),
        row=2, col=1)

    # Row 3: rolling Sharpe
    fig.add_trace(go.Scatter(
        x=rolling_sharpe.index, y=rolling_sharpe.values,
        name=f"Rolling Sharpe ({ROLLING_WINDOW}d)",
        line=dict(color="#378ADD", width=1.8),
        showlegend=False),
        row=3, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#888780", row=3, col=1)

    # Row 4 left: allocation pie
    alloc = holdings.groupby("Class")["Value"].sum()
    fig.add_trace(go.Pie(
        labels=alloc.index, values=alloc.values, hole=0.55,
        marker=dict(colors=["#7F77DD", "#1D9E75", "#EF9F27"]),
        textinfo="label+percent"),
        row=4, col=1)

    # Row 4 right: return % by holding
    sorted_h = holdings.sort_values("Return %")
    bar_colors = [
        "#D85A30" if r < 0 else "#1D9E75" for r in sorted_h["Return %"]
    ]
    fig.add_trace(go.Bar(
        x=sorted_h["Return %"], y=sorted_h["Name"], orientation="h",
        marker_color=bar_colors, showlegend=False),
        row=4, col=2)

    # Row 5 left: $ contribution to total P&L
    contrib = holdings.sort_values("PnL $")
    contrib_colors = [
        "#D85A30" if v < 0 else "#1D9E75" for v in contrib["PnL $"]
    ]
    fig.add_trace(go.Bar(
        x=contrib["PnL $"], y=contrib["Name"], orientation="h",
        marker_color=contrib_colors, showlegend=False,
        text=[f"${v:+,.0f}" for v in contrib["PnL $"]],
        textposition="auto"),
        row=5, col=1)

    # Row 5 right: risk-return bubble chart
    cls_color = {"MY Stock": "#7F77DD", "US Stock": "#378ADD", "Crypto": "#EF9F27"}
    for cls in holdings["Class"].unique():
        sub = holdings[holdings["Class"] == cls]
        fig.add_trace(go.Scatter(
            x=sub["Volatility %"], y=sub["Return %"], mode="markers+text",
            text=sub["Name"], textposition="top center", name=cls,
            marker=dict(
                size=sub["Value"] / total_value * 120 + 10,
                color=cls_color.get(cls, "#888780"),
                line=dict(width=1, color="#444441"))),
            row=5, col=2)

    # Row 6: correlation heatmap (red = negative, cream = zero, green = positive)
    fig.add_trace(go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns, y=corr_matrix.index,
        colorscale=[
            [0.0, "#A23B1E"], [0.5, "#FBF9F4"], [1.0, "#1D9E75"]
        ],
        zmid=0, zmin=-1, zmax=1,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=10, color="#222"),
        showscale=True,
        colorbar=dict(thickness=12, len=0.18, x=1.02, y=0.10),
    ), row=6, col=1)

    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    fig.update_yaxes(title_text="Sharpe", row=3, col=1)
    fig.update_xaxes(title_text="Return %", row=4, col=2)
    fig.update_xaxes(title_text="P&L ($)", row=5, col=1)
    fig.update_xaxes(title_text="Volatility % (annualised)", row=5, col=2)
    fig.update_yaxes(title_text="Return %", row=5, col=2)

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Multi-Asset Portfolio Analyser</b><br>"
                f"<span style='font-size:14px;color:#5F5E5A'>"
                f"Value ${total_value:,.0f} &nbsp;|&nbsp; "
                f"Return {total_ret:+.1f}% &nbsp;|&nbsp; "
                f"Max DD {port_dd:+.1f}% &nbsp;|&nbsp; "
                f"Sharpe {avg_sharpe:.2f} &nbsp;|&nbsp; "
                f"Sortino {avg_sortino:.2f} &nbsp;|&nbsp; "
                f"Best: {best['Name']} ({best['Return %']:+.1f}%) &nbsp;|&nbsp; "
                f"Worst: {worst['Name']} ({worst['Return %']:+.1f}%)</span>"
            ),
            x=0.5, xanchor="center"),
        template="plotly_white",
        height=1950,
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.02,
            xanchor="center", x=0.5,
        ),
        margin=dict(t=130, b=80, l=70, r=90),
    )

    fig.write_html(out_path, include_plotlyjs="cdn")
    print(f"Dashboard written -> {out_path}")


# ---------------------------------------------------------------------------
# 6. LINKEDIN REPORT IMAGE (editorial style, via matplotlib)
# ---------------------------------------------------------------------------
def build_report_image(
    holdings: pd.DataFrame,
    port_curve: pd.Series,
    bench_curves: dict[str, pd.Series],
    out_path: str = "portfolio_report.png",
) -> None:
    """Render a magazine-style 1-page PNG report for sharing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec

    total_value = float(holdings["Value"].sum())
    total_ret = float((port_curve.iloc[-1] / port_curve.iloc[0] - 1) * 100)
    best = holdings.loc[holdings["Return %"].idxmax()]
    worst = holdings.loc[holdings["Return %"].idxmin()]
    weights = holdings["Value"] / total_value
    weighted_sharpe = float((holdings["Sharpe"] * weights).sum())
    weighted_sortino = float((holdings["Sortino"] * weights).sum())
    dd_series = compute_drawdown(port_curve)
    max_dd = float(dd_series.min())

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(12, 17), facecolor="#FBF9F4")
    gs = gridspec.GridSpec(
        5, 2, height_ratios=[0.6, 1.3, 0.75, 1.2, 1.1],
        hspace=0.50, wspace=0.25,
    )

    # --- Masthead ---
    ax_t = fig.add_subplot(gs[0, :]); ax_t.axis("off")
    ax_t.text(0.5, 0.78, "THE PORTFOLIO REVIEW", ha="center",
              fontsize=30, fontweight="bold", color="#1a1a1a")
    ax_t.text(0.5, 0.42,
              "Multi-Asset Performance Report  —  "
              "Malaysian Equities  ·  US Equities  ·  Digital Assets",
              ha="center", fontsize=12, style="italic", color="#444444")
    ax_t.axhline(0.20, color="#1a1a1a", linewidth=1.4)
    ax_t.axhline(0.13, color="#1a1a1a", linewidth=0.6)
    ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1)

    # --- Headline equity curve ---
    ax1 = fig.add_subplot(gs[1, :])
    ax1.plot(port_curve.index, normalise(port_curve),
             color="#0F6E56", linewidth=2.4, label="My Portfolio")
    for label, series in bench_curves.items():
        ax1.plot(series.index, normalise(series), linewidth=1.2,
                 linestyle="--", label=label)
    ax1.set_title("Portfolio Growth vs Benchmarks (rebased to 100)",
                  fontsize=14, fontweight="bold", pad=10, loc="left")
    ax1.legend(frameon=False, fontsize=10)
    ax1.grid(alpha=0.25, linewidth=0.5)
    ax1.set_facecolor("#FBF9F4")

    # --- Drawdown ---
    ax_dd = fig.add_subplot(gs[2, :])
    ax_dd.fill_between(dd_series.index, dd_series.values, 0,
                       color="#A23B1E", alpha=0.30)
    ax_dd.plot(dd_series.index, dd_series.values,
               color="#A23B1E", linewidth=1.4)
    ax_dd.set_title(f"Drawdown from peak (worst: {max_dd:+.1f}%)",
                    fontsize=12, fontweight="bold", loc="left")
    ax_dd.grid(alpha=0.2, linewidth=0.5)
    ax_dd.set_facecolor("#FBF9F4")
    ax_dd.set_ylabel("%")

    # --- Contribution to portfolio P&L (dollar contribution per position) ---
    ax2 = fig.add_subplot(gs[3, 0])
    contrib = holdings.sort_values("PnL $")
    contrib_colors = [
        "#A23B1E" if v < 0 else "#0F6E56" for v in contrib["PnL $"]
    ]
    ax2.barh(contrib["Name"], contrib["PnL $"], color=contrib_colors)
    ax2.axvline(0, color="#333333", linewidth=0.8)
    ax2.set_title("Contribution to Portfolio P&L ($)",
                  fontsize=12, fontweight="bold", loc="left")
    ax2.grid(alpha=0.2, axis="x", linewidth=0.5)
    ax2.set_facecolor("#FBF9F4")
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    # --- Allocation ---
    ax3 = fig.add_subplot(gs[3, 1])
    alloc = holdings.groupby("Class")["Value"].sum()
    ax3.pie(alloc.values, labels=alloc.index, autopct="%1.0f%%",
            colors=["#534AB7", "#0F6E56", "#BA7517"],
            wedgeprops=dict(width=0.45, edgecolor="#FBF9F4"),
            textprops=dict(fontsize=10))
    ax3.set_title("Allocation by Asset Class", fontsize=12,
                  fontweight="bold", loc="left")

    # --- Key stats panel (6 cells) ---
    ax4 = fig.add_subplot(gs[4, :]); ax4.axis("off")
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
    ax4.axhline(0.95, color="#1a1a1a", linewidth=0.6)
    dd_color = "#A23B1E"
    green = "#0F6E56"
    stats = [
        ("TOTAL VALUE",     f"${total_value:,.0f}",     None,                              green),
        ("TOTAL RETURN",    f"{total_ret:+.1f}%",       None,                              green if total_ret >= 0 else dd_color),
        ("MAX DRAWDOWN",    f"{max_dd:+.1f}%",          None,                              dd_color),
        ("SHARPE / SORTINO", f"{weighted_sharpe:.2f}",  f"/ {weighted_sortino:.2f}",       green),
        ("BEST PERFORMER",  best["Name"],               f"{best['Return %']:+.0f}%",       green),
        ("WORST PERFORMER", worst["Name"],              f"{worst['Return %']:+.0f}%",      dd_color),
    ]
    for i, (label, val, sub, color) in enumerate(stats):
        x = 0.085 + i * 0.165
        ax4.text(x, 0.66, val, ha="center", fontsize=14,
                 fontweight="bold", color=color)
        if sub is not None:
            ax4.text(x, 0.50, sub, ha="center", fontsize=11,
                     fontweight="bold", color=color)
        ax4.text(x, 0.32, label, ha="center", fontsize=8.5,
                 color="#555555", fontweight="bold")
    ax4.text(0.5, 0.05,
             f"Generated {dt.date.today().isoformat()}  ·  "
             f"github.com/JollyChenn  ·  Data: Yahoo Finance",
             ha="center", fontsize=8.5, style="italic", color="#777777")

    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor="#FBF9F4")
    plt.close(fig)
    print(f"Report image written -> {out_path}")


# ---------------------------------------------------------------------------
# 7. CLI + MAIN
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="portfolio_analyser",
        description=(
            "Multi-asset portfolio analyser with risk-adjusted metrics, "
            "interactive dashboard, and editorial report."
        ),
    )
    p.add_argument(
        "--portfolio", type=str, default=None,
        help="Path to a JSON portfolio file (see portfolio.example.json). "
             "Defaults to the built-in portfolio.",
    )
    p.add_argument(
        "--lookback", type=int, default=DEFAULT_LOOKBACK_DAYS,
        help=f"Days of price history to fetch (default: {DEFAULT_LOOKBACK_DAYS}).",
    )
    p.add_argument(
        "--risk-free", type=float, default=DEFAULT_RISK_FREE_RATE,
        help=f"Annual risk-free rate as a decimal (default: {DEFAULT_RISK_FREE_RATE}).",
    )
    p.add_argument(
        "--output-dir", type=str, default=".",
        help="Directory to write dashboard.html and portfolio_report.png.",
    )
    p.add_argument(
        "--no-dashboard", action="store_true",
        help="Skip generating the interactive dashboard.html.",
    )
    p.add_argument(
        "--no-report", action="store_true",
        help="Skip generating the editorial portfolio_report.png.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    portfolio = load_portfolio(args.portfolio)
    all_tickers = list(portfolio.keys()) + list(BENCHMARKS.keys())
    prices = fetch_prices(all_tickers, args.lookback)

    holdings = compute_holdings(
        prices, portfolio,
        benchmark_ticker="^GSPC",
        risk_free=args.risk_free,
    )
    if holdings.empty:
        print("No usable holdings — exiting.")
        return 1

    port_curve = compute_portfolio_curve(prices, portfolio)
    bench_curves = {
        name: prices[tic].dropna()
        for tic, name in BENCHMARKS.items() if tic in prices.columns
    }
    port_returns = port_curve.pct_change().dropna()
    rolling_sharpe = compute_rolling_sharpe(
        port_returns, window=ROLLING_WINDOW, risk_free=args.risk_free
    ).dropna()
    corr_matrix = compute_correlation_matrix(prices, portfolio)

    # Portfolio-level summary
    total_value = float(holdings["Value"].sum())
    total_return = (port_curve.iloc[-1] / port_curve.iloc[0] - 1) * 100
    port_dd = float(compute_drawdown(port_curve).min())
    weights = holdings["Value"] / total_value
    weighted_sharpe = float((holdings["Sharpe"] * weights).sum())
    weighted_sortino = float((holdings["Sortino"] * weights).sum())
    port_var, port_cvar = compute_var_cvar(port_returns)
    port_var_dollar = port_var * total_value
    port_cvar_dollar = port_cvar * total_value

    print("\n--- Portfolio Summary ---")
    pd.options.display.float_format = "{:,.2f}".format
    display_cols = [
        "Ticker", "Name", "Class", "Units", "Price", "Value",
        "Return %", "Volatility %", "Sharpe", "Sortino",
        "Max DD %", "Beta", "VaR 95% $", "Contribution %",
    ]
    print(holdings[display_cols].to_string(index=False))

    print(f"\nTotal value:              ${total_value:,.2f}")
    print(f"Total return:             {total_return:+.2f}%")
    print(f"Max drawdown:             {port_dd:+.2f}%")
    print(f"Weighted Sharpe:          {weighted_sharpe:.2f}")
    print(f"Weighted Sortino:         {weighted_sortino:.2f}")
    print(f"95% VaR (1-day):          ${port_var_dollar:,.0f}  ({port_var*100:.2f}%)")
    print(f"95% CVaR (1-day):         ${port_cvar_dollar:,.0f}  ({port_cvar*100:.2f}%)")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.no_dashboard:
        build_dashboard(
            holdings, port_curve, bench_curves, corr_matrix, rolling_sharpe,
            out_path=str(out / "dashboard.html"),
        )
    if not args.no_report:
        build_report_image(
            holdings, port_curve, bench_curves,
            out_path=str(out / "portfolio_report.png"),
        )

    print("\nDone. Open dashboard.html in your browser.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
