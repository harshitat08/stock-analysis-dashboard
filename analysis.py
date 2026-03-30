"""
analysis.py — Quantitative calculations: returns, moving averages, volatility,
MA crossover signals, Sharpe ratio, and max drawdown.
"""

import numpy as np
import pandas as pd

TRADING_DAYS  = 252
RISK_FREE_RATE = 0.05  # annual — update to current T-bill rate as needed


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Append daily log-returns column."""
    df = df.copy()
    df["Daily_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    return df


def add_moving_averages(df: pd.DataFrame, windows: tuple = (20, 50, 200)) -> pd.DataFrame:
    """Append simple moving average columns for each window."""
    df = df.copy()
    for w in windows:
        df[f"MA_{w}"] = df["Close"].rolling(window=w, min_periods=w).mean()
    return df


def add_rolling_volatility(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Append annualised rolling volatility: std(returns) x sqrt(252)."""
    df = df.copy()
    df["Rolling_Volatility"] = (
        df["Daily_Return"].rolling(window=window, min_periods=window).std()
        * np.sqrt(TRADING_DAYS)
    )
    return df


def add_ma_signals(df: pd.DataFrame, short: int = 20, long: int = 50) -> pd.DataFrame:
    """
    Append MA crossover signals.
      +1  Golden Cross — short MA crosses above long MA (Buy)
      -1  Death Cross  — short MA crosses below long MA (Sell)
       0  No crossover
    """
    df = df.copy()
    s_col, l_col = f"MA_{short}", f"MA_{long}"

    if s_col not in df.columns or l_col not in df.columns:
        df = add_moving_averages(df, windows=(short, long))

    df["Position"] = np.where(
        df[s_col].notna() & df[l_col].notna(),
        np.where(df[s_col] > df[l_col], 1, 0),
        np.nan,
    )
    df["Position"] = df["Position"].ffill().fillna(0)
    df["Signal"]   = df["Position"].diff().fillna(0).astype(int)
    return df


def latest_signal(df: pd.DataFrame) -> str:
    """Return the most recent buy/sell signal as a readable string."""
    if "Signal" not in df.columns:
        return "Hold"
    last = df[df["Signal"] != 0]
    if last.empty:
        return "Hold (no crossover detected)"
    row = last.iloc[-1]
    direction = "BUY" if row["Signal"] == 1 else "SELL"
    return f"{direction}  (last crossover on {row.name.strftime('%Y-%m-%d')})"


def compute_summary(df: pd.DataFrame, ticker: str) -> dict:
    """Compute annualised return, volatility, Sharpe ratio, max drawdown, and total return."""
    ret        = df["Daily_Return"].dropna()
    ann_return = ret.mean() * TRADING_DAYS
    ann_vol    = ret.std()  * np.sqrt(TRADING_DAYS)
    sharpe     = (ann_return - RISK_FREE_RATE) / ann_vol if ann_vol != 0 else np.nan
    max_dd     = ((df["Close"] - df["Close"].cummax()) / df["Close"].cummax()).min()
    total_ret  = (df["Close"].iloc[-1] / df["Close"].iloc[0]) - 1

    return {
        "ticker":                ticker,
        "period_start":          df.index[0].date(),
        "period_end":            df.index[-1].date(),
        "trading_days":          len(df),
        "total_return_pct":      round(total_ret  * 100, 2),
        "annualised_return_pct": round(ann_return * 100, 2),
        "annualised_vol_pct":    round(ann_vol    * 100, 2),
        "sharpe_ratio":          round(sharpe,           2),
        "max_drawdown_pct":      round(max_dd     * 100, 2),
    }


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full pipeline: returns -> MAs -> volatility -> signals."""
    df = add_returns(df)
    df = add_moving_averages(df)
    df = add_rolling_volatility(df)
    df = add_ma_signals(df)
    return df


def compute_correlation(df1: pd.DataFrame, df2: pd.DataFrame) -> float:
    """Pearson correlation of daily log-returns between two stocks."""
    r1, r2   = df1["Daily_Return"].dropna(), df2["Daily_Return"].dropna()
    combined = pd.concat([r1, r2], axis=1, join="inner")
    return combined.iloc[:, 0].corr(combined.iloc[:, 1])


def normalised_prices(dfs: dict) -> pd.DataFrame:
    """Rebase all stocks to 100 on the first common date for fair comparison."""
    closes = pd.DataFrame({t: df["Close"] for t, df in dfs.items()})
    closes.dropna(inplace=True)
    return closes / closes.iloc[0] * 100