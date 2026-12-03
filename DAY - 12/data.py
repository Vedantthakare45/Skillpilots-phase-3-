"""Step 1: historical prices as a pandas DataFrame (Yahoo Finance, a CSV file, or synthetic).

All sources return a DataFrame indexed by date (ascending) with a "Close" column.
Downloaded data is cached as CSV so later runs work offline and give identical results.
"""

import os
from typing import Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # reported with a helpful message by download_prices()
    yf = None

PRICE_COLUMN = "Close"


def download_prices(ticker: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Download daily prices from Yahoo Finance (split/dividend adjusted).

    Returns columns Open, High, Low, Close, Volume indexed by (timezone-free) date.
    """
    if yf is None:
        raise RuntimeError("yfinance is not installed. Run: pip install yfinance "
                           "(or use --csv your_prices.csv / --demo)")
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No data returned for '{ticker}' ({start} to {end or 'today'}). "
                         "Check the ticker symbol, the dates and your internet connection.")
    index = pd.DatetimeIndex(df.index)
    df.index = (index.tz_localize(None) if index.tz is not None else index).rename("Date")
    columns = [c for c in ("Open", "High", "Low", PRICE_COLUMN, "Volume") if c in df.columns]
    if PRICE_COLUMN not in columns:
        raise ValueError(f"Downloaded data for '{ticker}' has no '{PRICE_COLUMN}' column.")
    return df[columns].sort_index()


def read_price_csv(path: str, date_col: str = "Date", price_col: str = PRICE_COLUMN) -> pd.DataFrame:
    """Read prices from a CSV file (column names are matched case-insensitively).

    The price column is renamed to "Close". Rows without a price are dropped,
    duplicate dates keep the last row, and the result is sorted by date.
    """
    df = pd.read_csv(path)
    lookup = {c.lower(): c for c in df.columns}
    for wanted in (date_col, price_col):
        if wanted.lower() not in lookup:
            raise ValueError(f"Column '{wanted}' not found in {path}. Columns: {list(df.columns)}")
    date_name, price_name = lookup[date_col.lower()], lookup[price_col.lower()]

    if price_name != PRICE_COLUMN and PRICE_COLUMN in df.columns:
        df = df.drop(columns=[PRICE_COLUMN])           # avoid two columns called Close
    df = df.rename(columns={price_name: PRICE_COLUMN})
    df[date_name] = pd.to_datetime(df[date_name])
    df[PRICE_COLUMN] = pd.to_numeric(df[PRICE_COLUMN], errors="coerce")
    df = (df.dropna(subset=[PRICE_COLUMN]).drop_duplicates(subset=[date_name], keep="last")
            .set_index(date_name).sort_index())
    df.index.name = "Date"
    if len(df) < 2:
        raise ValueError(f"{path} has fewer than 2 usable price rows.")
    return df


def cache_path(cache_dir: str, ticker: str, start: str, end: Optional[str]) -> str:
    return os.path.join(cache_dir, f"{ticker.upper()}_{start}_{end or 'latest'}.csv")


def load_prices(ticker: str, start: str, end: Optional[str] = None, cache_dir: str = "data",
                refresh: bool = False) -> pd.DataFrame:
    """Prices for `ticker`, downloaded once and cached as CSV in `cache_dir`.

    The cache is reused on later runs (use refresh=True to download again). A run
    with end=None is cached as '..._latest.csv': refresh it to get newer prices.
    """
    path = cache_path(cache_dir, ticker, start, end)
    if os.path.exists(path) and not refresh:
        return read_price_csv(path)
    df = download_prices(ticker, start, end)
    os.makedirs(cache_dir, exist_ok=True)
    df.to_csv(path)
    return df


def make_synthetic_prices(n: int = 1500, seed: int = 0, start_price: float = 100.0) -> pd.DataFrame:
    """Offline demo data: a random walk with drift plus a slow yearly-like cycle (business days).

    This is NOT real market data; it only lets you try the pipeline without internet.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0003, 0.01, n)
    walk = start_price * np.exp(np.cumsum(returns))
    cycle = 1 + 0.05 * np.sin(2 * np.pi * np.arange(n) / 250)
    index = pd.bdate_range("2018-01-01", periods=n, name="Date")
    return pd.DataFrame({PRICE_COLUMN: walk * cycle}, index=index)
