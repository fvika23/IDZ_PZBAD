# Адаптивна система вибору інвестиційної стратегії (AHP)

Програмна система для дослідження впливу якості фінансових даних на рейтинг активів, побудований за методом Сааті (AHP). Дані отримуються з Yahoo Finance.

## Архітектура

```
Yahoo Finance → Data Ingestion → Feature Engineering → AHP
                                      ↑                    ↓
                              Data Degradation    Adaptive Filter
                                      ↓                    ↓
                              Experiments & Visualization
```

| Модуль | Призначення |
|--------|-------------|
| `config.py` | Конфігурація: тикери, критерії, рівні шуму |
| `data_ingestion.py` | Завантаження OHLCV через `yfinance` |
| `feature_engineering.py` | Return, Risk, Liquidity, Drawdown + нормалізація |
| `ahp.py` | Метод Сааті: ваги, CR, ранжування |
| `data_degradation.py` | Генератор шуму: NaN, outliers, lag |
| `adaptive_filter.py` | Корекція ваг критеріїв за якістю даних |
| `experiments.py` | Експерименти (5 повторів × 6 рівнів шуму) |
| `visualization.py` | Графіки CR, rank shift, архітектура |
| `main.py` | Точка входу |

## Встановлення

```bash
pip install -r requirements.txt
```

## Запуск

```bash
# Повний цикл (базовий рейтинг + експерименти + графіки)
python main.py

# Свої тикери (3–9)
python main.py --tickers AAPL MSFT GOOGL AMZN

# Лише базовий рейтинг
python main.py --skip-experiments
```

Результати зберігаються в папці `output/`:
- `architecture.png` — схема системи
- `cr_vs_noise.png` — CR vs рівень шуму
- `rank_shifts.png` — стабільність ранжування
- `noise_type_comparison.png` — порівняння типів шуму
- `experiment_results.csv` — сирі дані експериментів

## Критерії оцінки

| Критерій | Опис | Тип |
|----------|------|-----|
| return | Середня дохідність | benefit |
| risk | Волатильність (σ) | cost |
| liquidity | Середній обсяг торгів | benefit |
| drawdown | Максимальна просадка | cost |

## Модуль деградації

- **Пропуски (NaN)** — випадкові пропуски у ряді
- **Викиди (outlier)** — множення/ділення на 2–5
- **Затримки (lag)** — зсув значень у часі

Рівні: 5%, 10%, 15%, 20%, 25%, 30%. Деградується один критерій за раз.

## AHP (метод Сааті)

1. Матриця попарних порівнянь критеріїв
2. Власний вектор → ваги
3. CR = CI / RI, допустимо CR ≤ 0.1

## Адаптивний фільтр

Метрика якості: пропуски, викиди, зміна дисперсії.

```
if quality < threshold:
    weight_i = weight_i * alpha   # alpha = 0.5
```

Плавне зменшення ваги критерію з низькою якістю даних.
