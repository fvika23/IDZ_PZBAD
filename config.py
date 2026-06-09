"""Конфігурація системи."""

# Тикери компаній (3–9)
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

# Період завантаження даних
YEARS_BACK = 5
INTERVAL = "1d"  # "1d" — daily, "1wk" — weekly

# Критерії оцінки
CRITERIA = ["return", "risk", "liquidity", "drawdown"]

# benefit — вище краще; cost — нижче краще
CRITERION_TYPE = {
    "return": "benefit",
    "risk": "cost",
    "liquidity": "benefit",
    "drawdown": "cost",
}

# Матриця попарних порівнянь критеріїв (Saaty scale 1–9)
# Порядок: return, risk, liquidity, drawdown
PAIRWISE_CRITERIA = [
    [1, 3, 2, 4],
    [1 / 3, 1, 1 / 2, 2],
    [1 / 2, 2, 1, 3],
    [1 / 4, 1 / 2, 1 / 3, 1],
]

# Рівні деградації даних (%)
NOISE_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

# Кількість повторів експерименту
N_REPETITIONS = 5

# Поріг CR для допустимої узгодженості
CR_THRESHOLD = 0.1

# Адаптивний фільтр
QUALITY_THRESHOLD = 0.7
ALPHA = 0.5  # коефіцієнт зменшення ваги при низькій якості

# Нормалізація: "minmax" або "zscore"
NORMALIZATION = "minmax"
