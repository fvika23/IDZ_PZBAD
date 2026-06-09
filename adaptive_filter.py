"""Адаптивний механізм корекції ваг критеріїв залежно від якості даних."""

from __future__ import annotations

import numpy as np

from config import ALPHA, CRITERIA, QUALITY_THRESHOLD


def adjust_weights(
    weights: np.ndarray,
    quality_scores: dict[str, float],
    threshold: float = QUALITY_THRESHOLD,
    alpha: float = ALPHA,
    mode: str = "soft",
) -> np.ndarray:
    """
    Коригує ваги критеріїв на основі якості даних.

    Args:
        weights: початкові ваги AHP
        quality_scores: {criterion: quality [0..1]}
        threshold: поріг якості
        alpha: множник зменшення (< 1)
        mode: "soft" — плавне зменшення; "hard" — відключення критерію

    Returns:
        Перенормалізовані ваги.
    """
    adjusted = weights.copy().astype(float)

    for i, criterion in enumerate(CRITERIA):
        quality = quality_scores.get(criterion, 1.0)
        if quality >= threshold:
            continue

        if mode == "hard":
            adjusted[i] = 0.0
        else:
            # Плавне зменшення пропорційно дефіциту якості
            deficit = (threshold - quality) / threshold
            factor = alpha + (1 - alpha) * (1 - deficit)
            adjusted[i] *= factor

    total = adjusted.sum()
    if total == 0:
        return weights / weights.sum()
    return adjusted / total


def quality_report(quality_scores: dict[str, float], threshold: float = QUALITY_THRESHOLD) -> str:
    """Текстовий звіт про якість критеріїв."""
    lines = ["Якість даних по критеріях:"]
    for criterion, q in quality_scores.items():
        status = "OK" if q >= threshold else "LOW"
        lines.append(f"  {criterion:12s}: {q:.3f}  [{status}]")
    return "\n".join(lines)
