"""Реалізація методу аналізу ієрархій (AHP, метод Сааті)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CRITERION_TYPE
from feature_engineering import criteria_to_scores, normalize_criteria

# Random Index (Saaty) для n = 1..15
RI_TABLE = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.46,
    10: 1.49,
    11: 1.51,
    12: 1.54,
    13: 1.56,
    14: 1.58,
    15: 1.59,
}


@dataclass
class AHPResult:
    weights: np.ndarray
    lambda_max: float
    ci: float
    cr: float
    rankings: pd.Series
    scores: pd.Series
    criteria_cr: float
    alternatives_cr_mean: float
    alternatives_cr: dict[str, float]
    max_alternative_cr: float


def _priority_vector(matrix: np.ndarray) -> np.ndarray:
    """Власний вектор матриці попарних порівнянь (метод власного значення)."""
    matrix = np.asarray(matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues.real)
    vec = eigenvectors[:, max_idx].real
    vec = np.abs(vec)
    return vec / vec.sum()


def consistency_metrics(matrix: np.ndarray) -> tuple[float, float, float]:
    """Обчислює λ_max, CI та CR."""
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    weights = _priority_vector(matrix)

    # λ_max = середнє (Aw / w)
    aw = matrix @ weights
    lambda_max = float(np.mean(aw / weights))

    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.59)
    cr = max(0.0, ci / ri) if ri > 0 else 0.0

    return lambda_max, ci, cr


def build_alternative_matrix(
    values: pd.Series,
    criterion: str,
) -> np.ndarray:
    """
    Формує матрицю попарних порівнянь альтернатив для одного критерію.
    Використовує відношення значень (Saaty scale clamped to 1/9..9).
    """
    n = len(values)
    matrix = np.ones((n, n))
    tickers = values.index.tolist()
    is_benefit = CRITERION_TYPE[criterion] == "benefit"

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            vi, vj = values.iloc[i], values.iloc[j]
            if vi == 0 or vj == 0:
                ratio = 1.0
            elif is_benefit:
                ratio = vi / vj
            else:
                ratio = vj / vi
            matrix[i, j] = np.clip(ratio, 1 / 9, 9)

    return matrix


def rank_alternatives(
    criteria: pd.DataFrame,
    pairwise_criteria: list[list[float]],
    criterion_weights: np.ndarray | None = None,
) -> AHPResult:
    """
    Повний AHP: ваги критеріїв + пріоритети альтернатив + фінальний рейтинг.
    """
    criteria_matrix = np.array(pairwise_criteria, dtype=float)
    if criterion_weights is None:
        criterion_weights = _priority_vector(criteria_matrix)

    lambda_max, ci, cr = consistency_metrics(criteria_matrix)

    alt_priorities = []
    alt_crs: dict[str, float] = {}
    for col in criteria.columns:
        alt_matrix = build_alternative_matrix(criteria[col], col)
        alt_priorities.append(_priority_vector(alt_matrix))
        _, _, alt_cr = consistency_metrics(alt_matrix)
        alt_crs[col] = alt_cr

    alt_priorities = np.column_stack(alt_priorities)
    normalized = normalize_criteria(criteria)
    scores = criteria_to_scores(normalized, criterion_weights)

    # AHP-комбінований бал
    ahp_scores = alt_priorities @ criterion_weights
    ahp_scores = pd.Series(ahp_scores, index=criteria.index, name="ahp_score")

    rankings = ahp_scores.rank(ascending=False, method="min").astype(int)
    rankings.name = "rank"

    return AHPResult(
        weights=criterion_weights,
        lambda_max=lambda_max,
        ci=ci,
        cr=cr,
        rankings=rankings,
        scores=ahp_scores,
        criteria_cr=cr,
        alternatives_cr_mean=float(np.mean(list(alt_crs.values()))),
        alternatives_cr=alt_crs,
        max_alternative_cr=float(max(alt_crs.values())),
    )


def get_baseline_ranking(criteria: pd.DataFrame, pairwise_criteria: list[list[float]]) -> AHPResult:
    """Базовий рейтинг без деградації."""
    return rank_alternatives(criteria, pairwise_criteria)
