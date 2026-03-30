# Stock Analysis Dashboard

A Python CLI tool for quantitative stock analysis. Fetches real market data via Yahoo Finance, computes key financial metrics, generates buy/sell signals, and produces publication-quality charts — all from the terminal.

---

## Features

- **Price & Signal Chart** — closing price with 20 / 50 / 200-day moving averages and Golden Cross / Death Cross markers
- **Return Distribution** — histogram + KDE of daily log-returns with ±1σ bands and excess kurtosis annotation
- **Rolling Volatility** — annualised 21-day realised volatility over time
- **Equity Curve & Drawdown** — buy-and-hold return indexed to 100 with an underwater drawdown panel
- **4-Panel Dashboard** — all charts combined into a single exportable figure
- **Stock Comparison** — relative performance of two tickers rebased to a common start date, with return correlation

---

## Metrics

| Metric | Method |
|--------|--------|
| Daily returns | Log-return: `ln(Pₜ / Pₜ₋₁)` |
| Moving averages | 20-day, 50-day, 200-day SMA |
| Rolling volatility | `std(r) × √252` (annualised) |
| Sharpe ratio | `(Rₐₙₙ − Rƒ) / σₐₙₙ` |
| Max drawdown | `min((P − peak) / peak)` |
| Total return | Buy-and-hold over selected period |

---

## Project Structure

```
stock-analysis-dashboard/
├── data.py            # Data fetching and cleaning (yfinance)
├── analysis.py        # Quantitative calculations and trading signals
├── visualization.py   # Matplotlib / Seaborn charts
├── main.py            # CLI entry point
├── requirements.txt
└── README.md
```

Each module has a single responsibility — `data.py` handles I/O, `analysis.py` handles computation, `visualization.py` handles rendering. This makes every layer independently testable and easy to extend.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR-USERNAME/stock-analysis-dashboard.git
cd stock-analysis-dashboard

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

**Interactive**
```bash
python main.py
```

**Single stock**
```bash
python main.py --ticker AAPL --period 2y
```

**Indian / international stocks**
```bash
python main.py --ticker RELIANCE.NS --period 1y
```

**Compare two stocks**
```bash
python main.py --ticker AAPL --compare MSFT --period 1y
```

**Headless — save charts without opening windows**
```bash
python main.py --ticker TSLA --period 6mo --no-display
```

Generated charts are saved to `output/` automatically.

### CLI Reference

| Flag | Short | Description |
|------|-------|-------------|
| `--ticker` | `-t` | Primary ticker symbol (e.g. `AAPL`, `RELIANCE.NS`) |
| `--period` | `-p` | `1d` `5d` `1mo` `3mo` `6mo` `1y` `2y` `5y` `10y` `ytd` `max` |
| `--compare` | `-c` | Second ticker for side-by-side comparison |
| `--no-display` | | Save PNGs only, skip GUI windows |

---

## Sample Output

```
  ════════════════════════════════════════════════════
                  STOCK ANALYSIS SUMMARY
  ════════════════════════════════════════════════════
  Ticker                      AAPL
  Period                      2022-01-03  to  2023-12-29
  Trading days                504
  ────────────────────────────────────────────────────
  Total return                +32.14 %
  Annualised return           +15.22 %
  Annualised volatility        27.84 %
  Sharpe ratio                  0.37
  Max drawdown                -27.93 %
  ────────────────────────────────────────────────────
  Latest MA signal            BUY  (last crossover on 2023-11-08)
  ════════════════════════════════════════════════════
```

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `yfinance` | Market data via Yahoo Finance |
| `pandas` | Data manipulation and time series |
| `numpy` | Numerical computation |
| `matplotlib` | Charting and visualisation |
| `seaborn` | Statistical plots (KDE, histograms) |
| `scipy` | Kurtosis calculation |

---

## Possible Extensions

- [ ] RSI, MACD, and Bollinger Bands
- [ ] Strategy backtester with P&L simulation
- [ ] Portfolio optimisation (mean-variance / Sharpe maximisation)
- [ ] Streamlit web interface
- [ ] Multi-ticker correlation heatmap