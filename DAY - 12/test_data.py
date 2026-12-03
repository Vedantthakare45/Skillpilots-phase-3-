"""Tests for loading prices: CSV, Yahoo Finance download (with a stand-in), caching, synthetic data."""

import types

import numpy as np
import pandas as pd
import pytest

import data


def write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---------- read_price_csv ----------
def test_read_csv_sorts_by_date_and_matches_columns_case_insensitively(tmp_path):
    path = write_csv(tmp_path / "p.csv", "date,close\n2020-01-03,12\n2020-01-01,10\n2020-01-02,11\n")
    df = data.read_price_csv(path)
    assert df["Close"].tolist() == [10, 11, 12]
    assert df.index.name == "Date" and df.index.is_monotonic_increasing
    assert isinstance(df.index, pd.DatetimeIndex)


def test_read_csv_drops_missing_prices_and_duplicate_dates(tmp_path):
    path = write_csv(tmp_path / "p.csv", "Date,Close\n2020-01-01,10\n2020-01-02,\n2020-01-03,12\n2020-01-03,13\n")
    df = data.read_price_csv(path)
    assert df["Close"].tolist() == [10, 13]                      # NaN row dropped, duplicate keeps the last


def test_read_csv_ignores_non_numeric_prices(tmp_path):
    path = write_csv(tmp_path / "p.csv", "Date,Close\n2020-01-01,10\n2020-01-02,n/a\n2020-01-03,12\n")
    assert data.read_price_csv(path)["Close"].tolist() == [10, 12]


def test_read_csv_custom_columns_become_close(tmp_path):
    path = write_csv(tmp_path / "p.csv", "Day,Close,Adj\n2020-01-01,1,10\n2020-01-02,2,11\n")
    df = data.read_price_csv(path, date_col="Day", price_col="Adj")
    assert df["Close"].tolist() == [10, 11] and df.columns.tolist() == ["Close"]


def test_read_csv_missing_column(tmp_path):
    path = write_csv(tmp_path / "p.csv", "Date,Price\n2020-01-01,1\n2020-01-02,2\n")
    with pytest.raises(ValueError, match="'Close'"):
        data.read_price_csv(path)


def test_read_csv_too_few_rows(tmp_path):
    path = write_csv(tmp_path / "p.csv", "Date,Close\n2020-01-01,10\n")
    with pytest.raises(ValueError, match="fewer than 2"):
        data.read_price_csv(path)


# ---------- download_prices (stand-in for yfinance) ----------
class FakeTicker:
    calls = []

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, start, end, auto_adjust):
        FakeTicker.calls.append((self.symbol, start, end, auto_adjust))
        if self.symbol == "BAD":
            return pd.DataFrame()
        index = pd.date_range("2024-01-02", periods=5, freq="B", tz="America/New_York")
        return pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": np.arange(10.0, 15.0),
                             "Volume": 100, "Dividends": 0.0}, index=index)


@pytest.fixture
def fake_yf(monkeypatch):
    FakeTicker.calls = []
    monkeypatch.setattr(data, "yf", types.SimpleNamespace(Ticker=FakeTicker))


def test_download_returns_clean_dataframe(fake_yf):
    df = data.download_prices("AAPL", "2024-01-01", "2024-02-01")
    assert df.columns.tolist() == ["Open", "High", "Low", "Close", "Volume"]       # extras dropped
    assert df.index.tz is None and df.index.name == "Date"                          # timezone removed
    assert str(df.index[0].date()) == "2024-01-02" and df["Close"].tolist() == [10, 11, 12, 13, 14]
    assert FakeTicker.calls == [("AAPL", "2024-01-01", "2024-02-01", True)]          # adjusted prices requested


def test_download_empty_result_gives_helpful_error(fake_yf):
    with pytest.raises(ValueError, match="No data returned for 'BAD'"):
        data.download_prices("BAD", "2024-01-01")


def test_download_without_yfinance_installed(monkeypatch):
    monkeypatch.setattr(data, "yf", None)
    with pytest.raises(RuntimeError, match="pip install yfinance"):
        data.download_prices("AAPL", "2024-01-01")


# ---------- load_prices (caching) ----------
def test_load_prices_downloads_once_then_uses_the_cache(fake_yf, tmp_path):
    first = data.load_prices("aapl", "2024-01-01", "2024-02-01", cache_dir=str(tmp_path))
    second = data.load_prices("aapl", "2024-01-01", "2024-02-01", cache_dir=str(tmp_path))
    assert len(FakeTicker.calls) == 1
    assert (tmp_path / "AAPL_2024-01-01_2024-02-01.csv").exists()
    np.testing.assert_allclose(first["Close"].to_numpy(), second["Close"].to_numpy())
    assert (second.index == first.index).all()


def test_load_prices_refresh_downloads_again(fake_yf, tmp_path):
    data.load_prices("AAPL", "2024-01-01", cache_dir=str(tmp_path))
    data.load_prices("AAPL", "2024-01-01", cache_dir=str(tmp_path), refresh=True)
    assert len(FakeTicker.calls) == 2
    assert (tmp_path / "AAPL_2024-01-01_latest.csv").exists()


def test_cache_works_offline(monkeypatch, tmp_path, fake_yf):
    data.load_prices("AAPL", "2024-01-01", cache_dir=str(tmp_path))
    monkeypatch.setattr(data, "yf", None)                                           # no internet / package
    assert len(data.load_prices("AAPL", "2024-01-01", cache_dir=str(tmp_path))) == 5


# ---------- synthetic data ----------
def test_synthetic_prices_shape_and_properties():
    df = data.make_synthetic_prices(n=300, seed=1)
    assert len(df) == 300 and df.columns.tolist() == ["Close"]
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.is_monotonic_increasing
    assert (df["Close"] > 0).all() and df["Close"].nunique() > 250


def test_synthetic_prices_reproducible_and_seed_dependent():
    a, b, c = (data.make_synthetic_prices(100, seed=s) for s in (3, 3, 4))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["Close"], c["Close"])
