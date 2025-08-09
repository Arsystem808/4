
# CapIntel AI (GPT-5 • OFFLINE V4)

- **Готовые CSV** в `data/` (QQQ, AMD, AAPL, NVDA, SNOW, SPY).
- **Загрузка своих CSV** прямо в приложении (сайдбар).
- Приоритет источников: **Local CSV → Yahoo → Synthetic**.
- Нормализация тикера (RU→EN, UPPERCASE), диагностика окружения.

Запуск:
1) `pip install -r requirements.txt`
2) (опционально) ключ в `.streamlit/secrets.toml`
3) `streamlit run app.py`
