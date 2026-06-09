"""Модуль формування критеріїв оцінки активів."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import CRITERIA, CRITERION_TYPE, NORMALIZATION


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Щоденні/тижневі дохідності."""
    return prices.pct_change().dropna(how="all")


def compute_criteria(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
) -> pd.DataFrame:
    """
    Обчислює критерії для кожного активу.

    Returns:
        DataFrame (tickers × criteria): return, risk, liquidity, drawdown
    """
    returns = compute_returns(prices)
    records = {}

    for ticker in prices.columns:
        r = returns[ticker].dropna()
        p = prices[ticker].dropna()
        v = volumes[ticker].dropna()

        mean_return = r.mean()
        volatility = r.std()
        liquidity = v.mean()
        drawdown = _max_drawdown(p)

        records[ticker] = {
            "return": mean_return,
            "risk": volatility,
            "liquidity": liquidity,
            "drawdown": drawdown,
        }

    return pd.DataFrame.from_dict(records, orient="index")[CRITERIA]


def _max_drawdown(prices: pd.Series) -> float:
    """Максимальна просадка (додатне значення, % від піку)."""
    cumulative = prices / prices.cummax()
    return abs((cumulative.min() - 1.0))


def normalize_criteria(
    criteria: pd.DataFrame,
    method: str = NORMALIZATION,
) -> pd.DataFrame:
    """Min-Max або Z-score нормалізація з урахуванням benefit/cost."""
    normalized = pd.DataFrame(index=criteria.index, columns=criteria.columns, dtype=float)

    for col in criteria.columns:
        values = criteria[col].astype(float)
        if method == "zscore":
            mu, sigma = values.mean(), values.std()
            scaled = (values - mu) / sigma if sigma > 0 else values * 0
        else:
            vmin, vmax = values.min(), values.max()
            scaled = (values - vmin) / (vmax - vmin) if vmax > vmin else values * 0 + 0.5

        if CRITERION_TYPE[col] == "cost":
            scaled = 1.0 - scaled if method == "minmax" else -scaled

        normalized[col] = scaled

    return normalized


def criteria_to_scores(normalized: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Зважена сума нормалізованих критеріїв → фінальний бал."""
    w = np.asarray(weights, dtype=float)
    scores = normalized.values @ w
    return pd.Series(scores, index=normalized.index, name="score")
