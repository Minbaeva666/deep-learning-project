# Предсказание цен на недвижимость (№27)

Проект для задачи: **создание ансамблей моделей и агрегированных признаков**.

## Что реализовано

- Формирование агрегированных признаков:
  - row-wise статистики числовых признаков (`mean`, `std`, `sum`, `nonzero`);
  - group-by агрегаты по категориальным полям (`mean`/`median` по числовым полям);
  - клиппинг выбросов по IQR.
- Обучение нескольких ансамблей:
  - `RandomForestRegressor`
  - `ExtraTreesRegressor`
  - `GradientBoostingRegressor`
  - `StackingRegressor` (мета-модель `RidgeCV`)
- Автовыбор лучшей модели по MAE на валидации.
- Сохранение артефактов:
  - `artifacts/best_model.joblib`
  - `artifacts/metrics.json`
- `artifacts/validation_predictions.csv` (с оригинальными признаками и индексом строки)

```
deepLearning/
├── main.py
├── requirements.txt
├── scripts/
│   └── generate_demo_data.py
└── src/
    ├── data.py
    ├── features.py
    └── train.py
```

## Запуск

1. Создать окружение и установить зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Собрать реальные данные по Бишкеку (опционально):

```bash
pip install beautifulsoup4 requests
python scripts/scrape_bishkek.py
```

Это соберёт данные с сайта lalafo.kg и сохранит в `data/raw/bishkek_real_estate.csv`.

3. Сгенерировать демо-данные (или использовать свой CSV с колонкой `price`):

```bash
python scripts/generate_demo_data.py
```

3. Обучить модели и выбрать лучший ансамбль:

```bash
python3 main.py --artifacts artifacts
```

По умолчанию обучение будет выполняться на данных `Kyrgyzstan/Bishkek`.

Если `python` не установлен, используйте `python3`:

```bash
python3 main.py --data your_data.csv --artifacts artifacts --country Kyrgyzstan --city Bishkek
```

4. Если в вашем CSV есть данные по разным странам/городам, можно обучаться только на Бишкеке:

```bash
python main.py --data your_data.csv --artifacts artifacts --country Kyrgyzstan --city Bishkek
```

Если названия колонок отличаются от стандартных (`country`, `city`), укажите их явно:

```bash
python main.py --data your_data.csv --country Kyrgyzstan --city Bishkek --country-col country_name --city-col city_name
```

## Формат входных данных

- Файл CSV;
- целевая колонка: `price`;
- остальные колонки используются как признаки (числовые/категориальные).
- для фильтрации по Бишкеку желательно иметь колонки страны и города.
