"""
visualization.py — All Matplotlib/Seaborn charts for the dashboard.
Each function accepts an enriched DataFrame and saves a PNG to output/.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
plt.style.use("seaborn-v0_8-darkgrid")

PALETTE = {
    "price":      "#00C6FF",
    "ma_20":      "#FFC107",
    "ma_50":      "#FF7043",
    "ma_200":     "#AB47BC",
    "buy":        "#00E676",
    "sell":       "#FF1744",
    "returns":    "#64B5F6",
    "vol":        "#FF8A65",
    "background": "#1A1A2E",
    "text":       "#E0E0E0",
}

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def _apply_theme(fig: plt.Figure) -> None:
    fig.patch.set_facecolor(PALETTE["background"])
    for ax in fig.axes:
        ax.set_facecolor("#16213E")
        ax.tick_params(colors=PALETTE["text"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2A2A4A")


def _format_dates(ax: plt.Axes) -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")


def _save(fig: plt.Figure, filename: str) -> None:
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [saved] {path}")


def plot_price_with_signals(df: pd.DataFrame, ticker: str, save: bool = True) -> plt.Figure:
    """Closing price with MA overlays and buy/sell signal markers."""
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df.index, df["Close"], color=PALETTE["price"], linewidth=1.4, label="Close")

    for col, color, ls, label in [
        ("MA_20",  PALETTE["ma_20"],  "--", "MA 20"),
        ("MA_50",  PALETTE["ma_50"],  "-.", "MA 50"),
        ("MA_200", PALETTE["ma_200"], ":",  "MA 200"),
    ]:
        if col in df.columns:
            ax.plot(df.index, df[col], color=color, linewidth=1.1,
                    linestyle=ls, label=label, alpha=0.85)

    if "Signal" in df.columns:
        buys  = df["Signal"] ==  1
        sells = df["Signal"] == -1
        ax.scatter(df.index[buys],  df["Close"][buys],  marker="^", color=PALETTE["buy"],
                   s=120, label="Buy",  zorder=5, linewidths=0)
        ax.scatter(df.index[sells], df["Close"][sells], marker="v", color=PALETTE["sell"],
                   s=120, label="Sell", zorder=5, linewidths=0)

    ax.set_title(f"{ticker} — Price & MA Crossover Signals", fontsize=14)
    ax.set_ylabel("Price (adjusted)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.2f}"))
    ax.legend(loc="upper left", fontsize=8, framealpha=0.25, labelcolor=PALETTE["text"])
    _format_dates(ax)
    _apply_theme(fig)
    fig.tight_layout()
    if save:
        _save(fig, f"{ticker}_price_signals.png")
    return fig


def plot_returns_distribution(df: pd.DataFrame, ticker: str, save: bool = True) -> plt.Figure:
    """Histogram and KDE of daily log-returns with mean and ±1σ markers."""
    from scipy.stats import kurtosis

    returns = df["Daily_Return"].dropna()
    mu, sigma = returns.mean(), returns.std()

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(returns, bins=80, stat="density", color=PALETTE["returns"], alpha=0.55, ax=ax)
    sns.kdeplot(returns, color="#FFFFFF", linewidth=1.6, ax=ax)
    ax.axvspan(mu - sigma, mu + sigma, alpha=0.08, color=PALETTE["buy"],  label="±1σ")
    ax.axvline(0,  color=PALETTE["sell"], linewidth=1.2, linestyle="--", label="Zero")
    ax.axvline(mu, color=PALETTE["buy"],  linewidth=1.2, linestyle="--", label=f"Mean ({mu:.4f})")
    ax.text(0.98, 0.96, f"Excess kurtosis: {kurtosis(returns, fisher=True):.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=PALETTE["text"], alpha=0.8)

    ax.set_title(f"{ticker} — Daily Log-Return Distribution", fontsize=14)
    ax.set_xlabel("Daily Log-Return")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, framealpha=0.25, labelcolor=PALETTE["text"])
    _apply_theme(fig)
    fig.tight_layout()
    if save:
        _save(fig, f"{ticker}_returns_dist.png")
    return fig


def plot_rolling_volatility(df: pd.DataFrame, ticker: str, save: bool = True) -> plt.Figure:
    """Annualised 21-day rolling volatility over time."""
    if "Rolling_Volatility" not in df.columns:
        return None

    vol = df["Rolling_Volatility"].dropna()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(vol.index, vol, alpha=0.35, color=PALETTE["vol"])
    ax.plot(vol.index, vol, color=PALETTE["vol"], linewidth=1.2)

    for level, label in [(0.20, "20%"), (0.40, "40%"), (0.60, "60%")]:
        ax.axhline(level, color="#FFFFFF", linestyle=":", linewidth=0.6, alpha=0.3)
        ax.text(vol.index[-1], level + 0.005, label,
                color=PALETTE["text"], fontsize=7, alpha=0.5, ha="right")

    ax.set_title(f"{ticker} — Rolling 21-Day Annualised Volatility", fontsize=14)
    ax.set_ylabel("Annualised Volatility")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    _format_dates(ax)
    _apply_theme(fig)
    fig.tight_layout()
    if save:
        _save(fig, f"{ticker}_volatility.png")
    return fig


def plot_cumulative_return(df: pd.DataFrame, ticker: str, save: bool = True) -> plt.Figure:
    """Buy-and-hold equity curve (rebased to 100) with a drawdown panel."""
    cum      = np.exp(df["Daily_Return"].fillna(0).cumsum()) * 100
    drawdown = (cum - cum.cummax()) / cum.cummax()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)

    ax1.plot(cum.index, cum, color=PALETTE["price"], linewidth=1.4)
    ax1.fill_between(cum.index, 100, cum, where=(cum >= 100), alpha=0.15, color=PALETTE["buy"])
    ax1.fill_between(cum.index, 100, cum, where=(cum  < 100), alpha=0.15, color=PALETTE["sell"])
    ax1.axhline(100, color="#FFFFFF", linewidth=0.7, linestyle="--", alpha=0.4)
    ax1.set_ylabel("Indexed Return (base 100)")
    ax1.set_title(f"{ticker} — Cumulative Return & Drawdown", fontsize=14)

    worst = drawdown.idxmin()
    ax2.annotate(f"Max DD: {drawdown[worst]:.1%}",
                 xy=(worst, drawdown[worst]),
                 xytext=(worst, drawdown[worst] - 0.05),
                 color=PALETTE["sell"], fontsize=8,
                 arrowprops=dict(arrowstyle="->", color=PALETTE["sell"]))
    ax2.fill_between(drawdown.index, drawdown, 0, color=PALETTE["sell"], alpha=0.4)
    ax2.plot(drawdown.index, drawdown, color=PALETTE["sell"], linewidth=0.8)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax2.axhline(0, color="#FFFFFF", linewidth=0.5, alpha=0.3)

    _format_dates(ax2)
    _apply_theme(fig)
    fig.tight_layout()
    if save:
        _save(fig, f"{ticker}_equity_curve.png")
    return fig


def plot_comparison(norm_df: pd.DataFrame, tickers: list[str], save: bool = True) -> plt.Figure:
    """Relative performance of two or more tickers rebased to 100."""
    colors = ["#00C6FF", "#FF7043", "#AB47BC", "#00E676"]
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, ticker in enumerate(tickers):
        if ticker in norm_df.columns:
            ax.plot(norm_df.index, norm_df[ticker],
                    color=colors[i % len(colors)], linewidth=1.5, label=ticker)

    ax.axhline(100, color="#FFFFFF", linewidth=0.6, linestyle="--", alpha=0.3)
    ax.set_title("Relative Performance Comparison (base = 100)", fontsize=14)
    ax.set_ylabel("Indexed Price")
    ax.legend(fontsize=9, framealpha=0.25, labelcolor=PALETTE["text"])
    _format_dates(ax)
    _apply_theme(fig)
    fig.tight_layout()
    if save:
        _save(fig, "comparison_chart.png")
    return fig


def plot_dashboard(df: pd.DataFrame, ticker: str, save: bool = True) -> plt.Figure:
    """4-panel composite dashboard: price, returns, volatility, equity curve."""
    from scipy.stats import kurtosis

    fig = plt.figure(figsize=(18, 10))
    gs  = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
    ax_price  = fig.add_subplot(gs[0, 0])
    ax_ret    = fig.add_subplot(gs[0, 1])
    ax_vol    = fig.add_subplot(gs[1, 0])
    ax_equity = fig.add_subplot(gs[1, 1])

    # Price + MAs + signals
    ax_price.plot(df.index, df["Close"], color=PALETTE["price"], linewidth=1.2, label="Close")
    for col, color, ls, lbl in [
        ("MA_20",  PALETTE["ma_20"],  "--", "MA 20"),
        ("MA_50",  PALETTE["ma_50"],  "-.", "MA 50"),
        ("MA_200", PALETTE["ma_200"], ":",  "MA 200"),
    ]:
        if col in df.columns:
            ax_price.plot(df.index, df[col], color=color, linewidth=0.9,
                          linestyle=ls, label=lbl, alpha=0.8)
    if "Signal" in df.columns:
        ax_price.scatter(df.index[df["Signal"] ==  1], df["Close"][df["Signal"] ==  1],
                         marker="^", color=PALETTE["buy"],  s=60, zorder=5)
        ax_price.scatter(df.index[df["Signal"] == -1], df["Close"][df["Signal"] == -1],
                         marker="v", color=PALETTE["sell"], s=60, zorder=5)
    ax_price.set_title(f"{ticker} — Price & Signals", fontsize=11)
    ax_price.legend(fontsize=6, framealpha=0.2, labelcolor=PALETTE["text"])
    _format_dates(ax_price)

    # Return distribution
    returns = df["Daily_Return"].dropna()
    sns.histplot(returns, bins=60, stat="density", color=PALETTE["returns"], alpha=0.5, ax=ax_ret)
    sns.kdeplot(returns, color="#FFFFFF", linewidth=1.2, ax=ax_ret)
    ax_ret.axvline(0,              color=PALETTE["sell"], linewidth=1.0, linestyle="--")
    ax_ret.axvline(returns.mean(), color=PALETTE["buy"],  linewidth=1.0, linestyle="--")
    ax_ret.set_title("Return Distribution", fontsize=11)
    ax_ret.set_xlabel("Log-Return", fontsize=9)

    # Rolling volatility
    if "Rolling_Volatility" in df.columns:
        vol = df["Rolling_Volatility"].dropna()
        ax_vol.fill_between(vol.index, vol, alpha=0.35, color=PALETTE["vol"])
        ax_vol.plot(vol.index, vol, color=PALETTE["vol"], linewidth=1.0)
        ax_vol.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax_vol.set_title("Rolling 21-Day Volatility (Ann.)", fontsize=11)
        _format_dates(ax_vol)

    # Equity curve
    cum = np.exp(df["Daily_Return"].fillna(0).cumsum()) * 100
    ax_equity.plot(cum.index, cum, color=PALETTE["price"], linewidth=1.2)
    ax_equity.fill_between(cum.index, 100, cum, where=(cum >= 100), alpha=0.12, color=PALETTE["buy"])
    ax_equity.fill_between(cum.index, 100, cum, where=(cum  < 100), alpha=0.12, color=PALETTE["sell"])
    ax_equity.axhline(100, color="#FFFFFF", linewidth=0.5, linestyle="--", alpha=0.4)
    ax_equity.set_title("Cumulative Return (base 100)", fontsize=11)
    _format_dates(ax_equity)

    fig.suptitle(f"Stock Analysis Dashboard — {ticker}",
                 fontsize=16, color=PALETTE["text"], y=1.01)
    _apply_theme(fig)
    if save:
        _save(fig, f"{ticker}_dashboard.png")
    return fig