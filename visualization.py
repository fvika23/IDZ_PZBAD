"""Візуалізація результатів експериментів."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import CR_THRESHOLD

OUTPUT_DIR = Path(__file__).parent / "output"


def _ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR


def plot_cr_vs_noise(df: pd.DataFrame, save: bool = True) -> None:
    """CR vs % шуму для різних типів шуму та критеріїв."""
    out = _ensure_output_dir()
    summary = (
        df.groupby(["noise_type", "criterion", "noise_level"])
        .agg(
            cr_mean=("degraded_criterion_cr", "mean"),
            cr_adaptive=("cr_adaptive", "mean"),
        )
        .reset_index()
    )
    summary["noise_pct"] = summary["noise_level"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, noise_type in zip(axes, summary["noise_type"].unique()):
        sub = summary[summary["noise_type"] == noise_type]
        for criterion in sub["criterion"].unique():
            csub = sub[sub["criterion"] == criterion]
            ax.plot(
                csub["noise_pct"],
                csub["cr_mean"],
                marker="o",
                label=f"{criterion} (без фільтра)",
            )
            if csub["cr_adaptive"].notna().any():
                ax.plot(
                    csub["noise_pct"],
                    csub["cr_adaptive"],
                    marker="s",
                    linestyle="--",
                    label=f"{criterion} (адаптивний)",
                )
        ax.axhline(CR_THRESHOLD, color="red", linestyle=":", label=f"CR={CR_THRESHOLD}")
        ax.set_title(f"Тип шуму: {noise_type}")
        ax.set_xlabel("Рівень шуму (%)")
        ax.set_ylabel("Consistency Ratio (CR)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("CR vs рівень шуму", fontsize=14)
    plt.tight_layout()
    if save:
        fig.savefig(out / "cr_vs_noise.png", dpi=150)
    plt.close(fig)


def plot_rank_shifts(df: pd.DataFrame, save: bool = True) -> None:
    """Зміна рангу активів vs рівень шуму."""
    out = _ensure_output_dir()
    shift_cols = [c for c in df.columns if c.startswith("shift_")]
    if not shift_cols:
        return

    melted_rows = []
    for _, row in df.iterrows():
        for col in shift_cols:
            ticker = col.replace("shift_", "")
            melted_rows.append(
                {
                    "noise_type": row["noise_type"],
                    "criterion": row["criterion"],
                    "noise_level": row["noise_level"],
                    "ticker": ticker,
                    "shift": abs(row[col]),
                }
            )
    melted = pd.DataFrame(melted_rows)
    summary = (
        melted.groupby(["noise_type", "criterion", "noise_level"])
        .agg(mean_shift=("shift", "mean"))
        .reset_index()
    )
    summary["noise_pct"] = summary["noise_level"] * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    for (noise_type, criterion), grp in summary.groupby(["noise_type", "criterion"]):
        ax.plot(
            grp["noise_pct"],
            grp["mean_shift"],
            marker="o",
            label=f"{noise_type}/{criterion}",
        )
    ax.set_xlabel("Рівень шуму (%)")
    ax.set_ylabel("Середня абс. зміна рангу")
    ax.set_title("Стабільність ранжування (rank shift)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(out / "rank_shifts.png", dpi=150)
    plt.close(fig)


def plot_noise_type_comparison(df: pd.DataFrame, save: bool = True) -> None:
    """Порівняння впливу різних типів шуму на CR."""
    out = _ensure_output_dir()
    summary = (
        df.groupby(["noise_type", "noise_level"])
        .agg(cr_mean=("degraded_criterion_cr", "mean"))
        .reset_index()
    )
    summary["noise_pct"] = summary["noise_level"] * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x="noise_pct",
        y="cr_mean",
        hue="noise_type",
        marker="o",
        ax=ax,
    )
    ax.axhline(CR_THRESHOLD, color="red", linestyle=":", label=f"CR={CR_THRESHOLD}")
    ax.set_xlabel("Рівень шуму (%)")
    ax.set_ylabel("Середній CR")
    ax.set_title("Вплив типів шуму на узгодженість AHP")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(out / "noise_type_comparison.png", dpi=150)
    plt.close(fig)


def plot_architecture(save: bool = True) -> None:
    """Схема архітектури системи."""
    out = _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    boxes = [
        (1, 6, "Yahoo Finance\n(yfinance)", "#AED6F1"),
        (4, 6, "Data Ingestion\n(ETL)", "#A9DFBF"),
        (7, 6, "Feature\nEngineering", "#F9E79F"),
        (10, 6, "AHP\n(метод Сааті)", "#F5B7B1"),
        (4, 3.5, "Data\nDegradation", "#D7BDE2"),
        (7, 3.5, "Adaptive\nFilter", "#AEB6BF"),
        (10, 3.5, "Experiments\n& Plots", "#85C1E9"),
    ]
    for x, y, label, color in boxes:
        ax.add_patch(plt.Rectangle((x - 1, y - 0.7), 2.2, 1.4, fill=True, color=color, ec="black"))
        ax.text(x + 0.1, y, label, ha="center", va="center", fontsize=9, fontweight="bold")

    arrows = [
        ((2.2, 6), (3, 6)),
        ((5.2, 6), (6, 6)),
        ((8.2, 6), (9, 6)),
        ((5, 5.3), (5, 4.2)),
        ((5.2, 3.5), (6, 3.5)),
        ((8.2, 3.5), (9, 3.5)),
        ((8, 4.2), (8, 5.3)),
        ((10, 5.3), (10, 4.2)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.5))

    ax.set_title("Архітектура адаптивної системи AHP", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(out / "architecture.png", dpi=150)
    plt.close(fig)
