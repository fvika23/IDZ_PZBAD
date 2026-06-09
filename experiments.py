"""Експериментальна частина: дослідження впливу якості даних на AHP."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from adaptive_filter import adjust_weights
from ahp import AHPResult, rank_alternatives
from config import (
    CRITERIA,
    N_REPETITIONS,
    NOISE_LEVELS,
    PAIRWISE_CRITERIA,
)
from data_degradation import NoiseType, compute_data_quality, degrade_data
from feature_engineering import compute_criteria


@dataclass
class ExperimentRecord:
    noise_type: str
    criterion: str
    noise_level: float
    repetition: int
    cr: float
    alt_cr_mean: float
    degraded_criterion_cr: float
    max_alt_cr: float
    rankings: dict[str, int]
    rank_shifts: dict[str, int]
    quality: float
    cr_adaptive: float | None = None
    rankings_adaptive: dict[str, int] | None = None


@dataclass
class ExperimentResults:
    records: list[ExperimentRecord] = field(default_factory=list)
    baseline: AHPResult | None = None

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for r in self.records:
            row = {
                "noise_type": r.noise_type,
                "criterion": r.criterion,
                "noise_level": r.noise_level,
                "repetition": r.repetition,
                "cr": r.cr,
                "alt_cr_mean": r.alt_cr_mean,
                "degraded_criterion_cr": r.degraded_criterion_cr,
                "max_alt_cr": r.max_alt_cr,
                "quality": r.quality,
                "cr_adaptive": r.cr_adaptive,
            }
            for ticker, rank in r.rankings.items():
                row[f"rank_{ticker}"] = rank
                row[f"shift_{ticker}"] = r.rank_shifts.get(ticker, 0)
            rows.append(row)
        return pd.DataFrame(rows)


def run_experiments(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    noise_types: list[NoiseType] | None = None,
    criteria_to_degrade: list[str] | None = None,
    noise_levels: list[float] | None = None,
    n_repetitions: int = N_REPETITIONS,
    seed: int = 42,
    use_adaptive: bool = True,
) -> ExperimentResults:
    """Запускає повний цикл експериментів."""
    noise_types = noise_types or list(NoiseType)
    criteria_to_degrade = criteria_to_degrade or CRITERIA
    noise_levels = noise_levels or NOISE_LEVELS

    baseline_criteria = compute_criteria(prices, volumes)
    baseline = rank_alternatives(baseline_criteria, PAIRWISE_CRITERIA)
    baseline_ranks = baseline.rankings.to_dict()

    results = ExperimentResults(baseline=baseline)
    rng = np.random.default_rng(seed)

    for noise_type in noise_types:
        for criterion in criteria_to_degrade:
            for level in noise_levels:
                for rep in range(n_repetitions):
                    rep_rng = np.random.default_rng(rng.integers(0, 2**31))

                    deg_prices, deg_volumes = degrade_data(
                        prices, volumes, criterion, noise_type, level, rep_rng
                    )
                    deg_criteria = compute_criteria(deg_prices, deg_volumes)
                    ahp_result = rank_alternatives(deg_criteria, PAIRWISE_CRITERIA)

                    rank_shifts = {
                        t: int(ahp_result.rankings[t] - baseline_ranks[t])
                        for t in baseline_ranks
                    }

                    # Якість деградованого критерію
                    if criterion in ("return", "risk", "drawdown"):
                        orig_series = prices.iloc[:, 0]
                        deg_series = deg_prices.iloc[:, 0]
                    else:
                        orig_series = volumes.iloc[:, 0]
                        deg_series = deg_volumes.iloc[:, 0]
                    quality = compute_data_quality(orig_series, deg_series)

                    cr_adaptive = None
                    rankings_adaptive = None
                    if use_adaptive:
                        quality_scores = {c: 1.0 for c in CRITERIA}
                        quality_scores[criterion] = quality
                        adj_weights = adjust_weights(ahp_result.weights, quality_scores)
                        adaptive_result = rank_alternatives(
                            deg_criteria, PAIRWISE_CRITERIA, adj_weights
                        )
                        cr_adaptive = adaptive_result.cr
                        rankings_adaptive = adaptive_result.rankings.to_dict()

                    results.records.append(
                        ExperimentRecord(
                            noise_type=noise_type.value,
                            criterion=criterion,
                            noise_level=level,
                            repetition=rep,
                            cr=ahp_result.cr,
                            alt_cr_mean=ahp_result.alternatives_cr_mean,
                            degraded_criterion_cr=ahp_result.alternatives_cr[criterion],
                            max_alt_cr=ahp_result.max_alternative_cr,
                            rankings=ahp_result.rankings.to_dict(),
                            rank_shifts=rank_shifts,
                            quality=quality,
                            cr_adaptive=cr_adaptive,
                            rankings_adaptive=rankings_adaptive,
                        )
                    )

    return results


def find_instability_threshold(df: pd.DataFrame, cr_col: str = "degraded_criterion_cr") -> float | None:
    """Знаходить мінімальний рівень шуму, при якому CR > 0.1."""
    grouped = df.groupby("noise_level")[cr_col].mean()
    unstable = grouped[grouped > 0.1]
    if unstable.empty:
        return None
    return float(unstable.index.min())


def find_rank_instability_threshold(df: pd.DataFrame, shift_threshold: float = 1.0) -> float | None:
    """Рівень шуму, при якому середня зміна рангу перевищує поріг."""
    shift_cols = [c for c in df.columns if c.startswith("shift_")]
    if not shift_cols:
        return None
    df = df.copy()
    df["mean_abs_shift"] = df[shift_cols].abs().mean(axis=1)
    grouped = df.groupby("noise_level")["mean_abs_shift"].mean()
    unstable = grouped[grouped > shift_threshold]
    if unstable.empty:
        return None
    return float(unstable.index.min())


def summarize_by_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегує CR та rank shift по рівню шуму."""
    shift_cols = [c for c in df.columns if c.startswith("shift_")]
    df = df.copy()
    if shift_cols:
        df["mean_abs_shift"] = df[shift_cols].abs().mean(axis=1)

    agg_dict = {
        "cr_mean": ("degraded_criterion_cr", "mean"),
        "cr_std": ("degraded_criterion_cr", "std"),
        "max_alt_cr_mean": ("max_alt_cr", "mean"),
        "cr_adaptive_mean": ("cr_adaptive", "mean"),
        "quality_mean": ("quality", "mean"),
    }
    if shift_cols:
        agg_dict["rank_shift_mean"] = ("mean_abs_shift", "mean")

    agg = df.groupby(["noise_type", "criterion", "noise_level"]).agg(**agg_dict)
    return agg.reset_index()
