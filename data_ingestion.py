"""Модуль завантаження фінансових даних (ETL — Extract)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from config import DEFAULT_TICKERS, INTERVAL, YEARS_BACK


def fetch_stock_data(
    tickers: list[str] | None = None,
    years_back: int = YEARS_BACK,
    interval: str = INTERVAL,
) -> dict[str, pd.DataFrame]:
    """
    Завантажує OHLCV-дані з Yahoo Finance.

    Returns:
        dict: {ticker: DataFrame з колонками Date, Open, High, Low, Close, Volume}
    """
    tickers = tickers or DEFAULT_TICKERS
    end = datetime.now()
    start = end - timedelta(days=years_back * 365)

    result: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            raise ValueError(f"Не вдалося завантажити дані для {ticker}")

        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.rename(columns={"Date": "Date"})
        df["Date"] = pd.to_datetime(df["Date"])
        result[ticker] = df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()

    return result


def combine_close_prices(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Об'єднує ціни Close у широкий DataFrame (Date × tickers)."""
    closes = {}
    for ticker, df in data.items():
        closes[ticker] = df.set_index("Date")["Close"]
    return pd.DataFrame(closes)


def combine_volumes(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Об'єднує Volume у широкий DataFrame."""
    volumes = {}
    for ticker, df in data.items():
        volumes[ticker] = df.set_index("Date")["Volume"]
    return pd.DataFrame(volumes)
