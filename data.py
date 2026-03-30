"""
data.py — Fetches and preprocesses historical stock data from Yahoo Finance.
"""

import sys
import yfinance as yf
import pandas as pd


def fetch_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download adjusted OHLCV data for a single ticker."""
    print(f"\n[->] Fetching '{ticker}' ({period}) ...")

    raw = yf.download(tickers=ticker, period=period, auto_adjust=True, progress=False)

    if raw.empty:
        print(f"[X] No data found for '{ticker}'. Check the symbol and try again.")
        sys.exit(1)

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = raw[[c for c in cols if c in raw.columns]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    df.dropna(subset=["Close"], inplace=True)

    print(f"[OK] {len(df)} trading days ({df.index[0].date()} to {df.index[-1].date()})")
    return df


def fetch_multiple(tickers: list[str], period: str = "1y") -> dict[str, pd.DataFrame]:
    """Fetch data for multiple tickers. Returns {ticker: DataFrame}."""
    return {t: fetch_stock_data(t, period) for t in tickers}


def describe_data(df: pd.DataFrame, ticker: str) -> None:
    """Print a statistical summary of the raw OHLCV data."""
    print(f"\n{'─'*50}\n  {ticker} — Raw Data Summary\n{'─'*50}")
    print(df[["Open", "High", "Low", "Close", "Volume"]].describe().round(4))
    print(f"{'─'*50}\n")
