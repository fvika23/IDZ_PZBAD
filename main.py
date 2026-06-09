"""
Адаптивна система вибору інвестиційної стратегії на основі AHP (метод Сааті).

Точка входу: завантаження даних → AHP → експерименти з деградацією → графіки.
"""

from __future__ import annotations

import argparse
import sys

from ahp import get_baseline_ranking
from config import DEFAULT_TICKERS, PAIRWISE_CRITERIA
from data_ingestion import combine_close_prices, combine_volumes, fetch_stock_data
from experiments import (
    find_instability_threshold,
    find_rank_instability_threshold,
    run_experiments,
    summarize_by_noise,
)
from feature_engineering import compute_criteria
from visualization import (
    OUTPUT_DIR,
    plot_architecture,
    plot_cr_vs_noise,
    plot_noise_type_comparison,
    plot_rank_shifts,
    _ensure_output_dir,
)


def print_baseline(prices, volumes) -> None:
    """Виводить базовий рейтинг без шуму."""
    criteria = compute_criteria(prices, volumes)
    result = get_baseline_ranking(criteria, PAIRWISE_CRITERIA)

    print("\n" + "=" * 60)
    print("БАЗОВИЙ РЕЙТИНГ АКТИВІВ (без деградації)")
    print("=" * 60)
    print("\nКритерії (сирі значення):")
    print(criteria.round(6).to_string())
    print(f"\nВаги критеріїв: {dict(zip(criteria.columns, [round(float(w), 4) for w in result.weights]))}")
    print(f"λ_max = {result.lambda_max:.4f}, CI = {result.ci:.4f}, CR = {result.cr:.4f}")
    print(f"Узгодженість: {'OK (CR <= 0.1)' if result.cr <= 0.1 else 'НЕУЗГОДЖЕНО'}")

    ranking_df = result.scores.to_frame("score")
    ranking_df["rank"] = result.rankings
    ranking_df = ranking_df.sort_values("rank")
    print("\nРейтинг активів:")
    print(ranking_df.round(4).to_string())


def print_conclusions(df, summary) -> None:
    """Виводить висновки експериментів."""
    print("\n" + "=" * 60)
    print("ВИСНОВКИ")
    print("=" * 60)

    threshold = find_instability_threshold(df, "degraded_criterion_cr")
    if threshold is not None:
        print(f"\n- Порiг CR > 0.1 (деградований критерiй): шум >= {threshold * 100:.0f}%")
    else:
        print("\n- CR деградованого критерiю залишається <= 0.1 на всіх рiвнях")

    rank_threshold = find_rank_instability_threshold(df)
    if rank_threshold is not None:
        print(f"- Порiг нестабiльностi рангу (shift > 1): шум >= {rank_threshold * 100:.0f}%")
    else:
        print("- Ранжування стабiльне (shift <= 1) на всіх рiвнях")

    max_shift = df[[c for c in df.columns if c.startswith("shift_")]].abs().max().max()
    print(f"- Максимальна змiна рангу: {max_shift:.0f} позицiй")

    by_noise = df.groupby("noise_type")["degraded_criterion_cr"].mean()
    worst = by_noise.idxmax()
    print(f"- Найбільш руйнiвний тип шуму: {worst} (середнiй CR = {by_noise[worst]:.4f})")

    by_crit = df.groupby("criterion")["degraded_criterion_cr"].mean()
    sensitive = by_crit.idxmax()
    print(f"- Найчутливiший критерiй: {sensitive} (середнiй CR = {by_crit[sensitive]:.4f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AHP Investment Strategy System")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Тикери компаній (3–9)",
    )
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Лише базовий рейтинг, без експериментів",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if len(args.tickers) < 3 or len(args.tickers) > 9:
        print("Помилка: потрібно від 3 до 9 тикерів", file=sys.stderr)
        return 1

    print(f"Завантаження даних для: {', '.join(args.tickers)} ...")
    raw_data = fetch_stock_data(tickers=args.tickers)
    prices = combine_close_prices(raw_data)
    volumes = combine_volumes(raw_data)
    print(f"Отримано {len(prices)} спостережень x {len(prices.columns)} активів")

    print_baseline(prices, volumes)

    if args.skip_experiments:
        plot_architecture()
        print(f"\nСхема архітектури: {OUTPUT_DIR / 'architecture.png'}")
        return 0

    print("\nЗапуск експериментів (5 повторів x 6 рівнів x 3 типи шуму x 4 критерії)...")
    results = run_experiments(prices, volumes, seed=args.seed)
    df = results.to_dataframe()
    summary = summarize_by_noise(df)

    _ensure_output_dir()

    df.to_csv(OUTPUT_DIR / "experiment_results.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "experiment_summary.csv")

    print("Побудова графіків...")
    plot_architecture()
    plot_cr_vs_noise(df)
    plot_rank_shifts(df)
    plot_noise_type_comparison(df)

    print_conclusions(df, summary)

    print(f"\nРезультати збережено в: {OUTPUT_DIR.resolve()}")
    print("  - architecture.png")
    print("  - cr_vs_noise.png")
    print("  - rank_shifts.png")
    print("  - noise_type_comparison.png")
    print("  - experiment_results.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
