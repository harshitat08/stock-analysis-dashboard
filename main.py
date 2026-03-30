"""
main.py — Entry point for the Stock Analysis Dashboard.

Usage:
  python main.py                                         # interactive
  python main.py --ticker AAPL --period 2y
  python main.py --ticker AAPL --compare MSFT --period 1y
  python main.py --ticker TSLA --period 6mo --no-display
"""

import argparse
import sys
import textwrap

import matplotlib.pyplot as plt

from data          import fetch_stock_data, fetch_multiple, describe_data
from analysis      import (enrich, compute_summary, latest_signal,
                           compute_correlation, normalised_prices)
from visualization import (plot_price_with_signals, plot_returns_distribution,
                           plot_rolling_volatility, plot_cumulative_return,
                           plot_comparison, plot_dashboard)

VALID_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stock-dashboard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python main.py --ticker AAPL --period 2y
              python main.py --ticker AAPL --compare MSFT --period 1y
        """),
    )
    p.add_argument("--ticker",     "-t", type=str, default=None, help="Ticker symbol (e.g. AAPL)")
    p.add_argument("--period",     "-p", type=str, default=None, help="Period: 1d 5d 1mo 3mo 6mo 1y 2y 5y 10y ytd max")
    p.add_argument("--compare",    "-c", type=str, default=None, help="Second ticker to compare against")
    p.add_argument("--no-display", action="store_true",          help="Save charts only, no GUI windows")
    return p


def prompt_ticker(prompt: str = "Enter ticker symbol (e.g. AAPL): ") -> str:
    ticker = input(prompt).strip().upper()
    if not ticker:
        print("[X] Ticker cannot be empty.")
        sys.exit(1)
    return ticker


def prompt_period() -> str:
    print(f"  Valid periods: {', '.join(sorted(VALID_PERIODS))}")
    period = input("Enter period [default: 1y]: ").strip().lower() or "1y"
    if period not in VALID_PERIODS:
        print(f"[X] '{period}' is not valid.")
        sys.exit(1)
    return period


def print_summary(summary: dict, signal: str) -> None:
    bar = "═" * 52
    print(f"\n  {bar}")
    print(f"  {'STOCK ANALYSIS SUMMARY':^50}")
    print(f"  {bar}")
    rows = [
        ("Ticker",                summary["ticker"]),
        ("Period",                f"{summary['period_start']}  to  {summary['period_end']}"),
        ("Trading days",          str(summary["trading_days"])),
        ("", ""),
        ("Total return",          f"{summary['total_return_pct']:>+.2f} %"),
        ("Annualised return",     f"{summary['annualised_return_pct']:>+.2f} %"),
        ("Annualised volatility", f"{summary['annualised_vol_pct']:>.2f} %"),
        ("Sharpe ratio",          f"{summary['sharpe_ratio']:>.2f}"),
        ("Max drawdown",          f"{summary['max_drawdown_pct']:>.2f} %"),
        ("", ""),
        ("Latest MA signal",      signal),
    ]
    for label, value in rows:
        print(f"  {'─'*50}" if not label else f"  {label:<26}  {value}")
    print(f"  {bar}\n")


def print_comparison(s1: dict, s2: dict, corr: float) -> None:
    t1, t2 = s1["ticker"], s2["ticker"]
    bar = "═" * 60
    print(f"\n  {bar}")
    print(f"  {'COMPARISON SUMMARY':^58}")
    print(f"  {bar}")
    print(f"  {'Metric':<28}  {t1:>12}  {t2:>12}")
    print(f"  {'─'*58}")
    for label, key in [
        ("Total return (%)",    "total_return_pct"),
        ("Ann. return (%)",     "annualised_return_pct"),
        ("Ann. volatility (%)", "annualised_vol_pct"),
        ("Sharpe ratio",        "sharpe_ratio"),
        ("Max drawdown (%)",    "max_drawdown_pct"),
    ]:
        fmt = ">+.2f" if "return" in key or "draw" in key else ">.2f"
        print(f"  {label:<28}  {s1[key]:{fmt}}  {s2[key]:{fmt}}")
    print(f"  {'─'*58}")
    print(f"  {'Return correlation':<28}  {corr:>27.4f}")
    print(f"  {bar}\n")


def run_single(ticker: str, period: str, display: bool = True) -> None:
    df = enrich(fetch_stock_data(ticker, period))
    describe_data(df, ticker)
    print_summary(compute_summary(df, ticker), latest_signal(df))

    print("\n[->] Generating charts...\n")
    plot_price_with_signals(df, ticker)
    plot_returns_distribution(df, ticker)
    plot_rolling_volatility(df, ticker)
    plot_cumulative_return(df, ticker)
    plot_dashboard(df, ticker)

    if display:
        plt.show()


def run_comparison(t1: str, t2: str, period: str, display: bool = True) -> None:
    enriched = {t: enrich(df) for t, df in fetch_multiple([t1, t2], period).items()}

    for t, df in enriched.items():
        print_summary(compute_summary(df, t), latest_signal(df))

    print_comparison(
        compute_summary(enriched[t1], t1),
        compute_summary(enriched[t2], t2),
        compute_correlation(enriched[t1], enriched[t2]),
    )

    print("\n[->] Generating charts...\n")
    for t, df in enriched.items():
        plot_price_with_signals(df, t)
        plot_returns_distribution(df, t)
        plot_rolling_volatility(df, t)
        plot_cumulative_return(df, t)

    plot_comparison(normalised_prices(enriched), tickers=[t1, t2])

    if display:
        plt.show()


def main() -> None:
    args    = build_parser().parse_args()
    display = not args.no_display

    print("\n" + "═" * 50)
    print("        STOCK ANALYSIS DASHBOARD")
    print("═" * 50)

    ticker  = (args.ticker or prompt_ticker()).upper()
    period  = args.period  or prompt_period()
    compare = args.compare

    if compare is None and args.ticker is None:
        inp     = input("\nCompare with a second ticker? (press Enter to skip): ").strip().upper()
        compare = inp or None

    if compare:
        run_comparison(ticker, compare.upper(), period, display)
    else:
        run_single(ticker, period, display)

    print("\n[OK] Done. Charts saved to ./output/\n")


if __name__ == "__main__":
    main()