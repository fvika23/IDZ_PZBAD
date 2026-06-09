"""Модуль симуляції погіршення якості даних."""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd


class NoiseType(str, Enum):
    NAN = "nan"
    OUTLIER = "outlier"
    LAG = "lag"


# Який стовпець сирих даних впливає на критерій
CRITERION_SOURCE = {
    "return": "close",
    "risk": "close",
    "liquidity": "volume",
    "drawdown": "close",
}


def apply_noise(
    series: pd.Series,
    noise_type: NoiseType,
    level: float,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Застосовує шум до одного часового ряду.

    Args:
        series: вхідний ряд (Close або Volume)
        noise_type: nan | outlier | lag
        level: рівень деградації (0.05–0.30)
        rng: генератор випадкових чисел
    """
    result = series.copy().astype(float)
    n = len(result)
    n_affected = max(1, int(n * level))
    indices = rng.choice(n, size=n_affected, replace=False)

    if noise_type == NoiseType.NAN:
        result.iloc[indices] = np.nan

    elif noise_type == NoiseType.OUTLIER:
        multiplier = rng.uniform(2.0, 5.0, size=n_affected)
        # Випадково збільшуємо або зменшуємо
        signs = rng.choice([-1, 1], size=n_affected)
        for idx, mult, sign in zip(indices, multiplier, signs):
            if sign > 0:
                result.iloc[idx] *= mult
            else:
                result.iloc[idx] /= mult

    elif noise_type == NoiseType.LAG:
        shift = max(1, int(n * level * 0.5))
        shifted = result.shift(shift)
        result.iloc[indices] = shifted.iloc[indices].values

    return result


def degrade_data(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    criterion: str,
    noise_type: NoiseType,
    level: float,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Деградує дані для одного критерію (одного активу або всіх).

    Повертає копії prices та volumes з застосованим шумом.
    """
    rng = rng or np.random.default_rng()
    prices = prices.copy()
    volumes = volumes.copy()
    source = CRITERION_SOURCE[criterion]

    for ticker in prices.columns:
        if source == "close":
            prices[ticker] = apply_noise(prices[ticker], noise_type, level, rng)
        else:
            volumes[ticker] = apply_noise(volumes[ticker], noise_type, level, rng)

    return prices, volumes


def compute_data_quality(
    original: pd.Series,
    degraded: pd.Series,
) -> float:
    """
    Метрика якості даних [0..1]: 1 — без деградації.

    Враховує: частку пропусків, відносну дисперсію, частку викидів (>3σ).
    """
    orig = original.dropna()
    deg = degraded.reindex(original.index)

    missing_ratio = deg.isna().mean()
    valid = deg.dropna()
    if len(valid) == 0:
        return 0.0

    orig_std = orig.std()
    if orig_std > 0:
        outlier_ratio = ((valid - orig.mean()).abs() > 3 * orig_std).mean()
    else:
        outlier_ratio = 0.0

    if len(valid) > 1 and orig.std() > 0:
        var_ratio = abs(valid.var() / orig.var() - 1.0)
        var_penalty = min(var_ratio, 1.0)
    else:
        var_penalty = 0.0

    quality = 1.0 - (0.5 * missing_ratio + 0.3 * outlier_ratio + 0.2 * var_penalty)
    return float(np.clip(quality, 0.0, 1.0))
