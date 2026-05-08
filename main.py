#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.train import train_and_select_best

DEFAULT_DATA_PATH = Path("data/raw/real_estate.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Предсказание цен на недвижимость: ансамбли моделей и агрегированные признаки"
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Путь к CSV с колонкой price (по умолчанию data/raw/real_estate.csv)",
    )
    parser.add_argument("--artifacts", default="artifacts", help="Папка для сохранения модели и метрик")
    parser.add_argument("--country", default="Kyrgyzstan", help="Фильтр по стране (по умолчанию Kyrgyzstan)")
    parser.add_argument("--city", default="Bishkek", help="Фильтр по городу (по умолчанию Bishkek)")
    parser.add_argument("--country-col", default=None, help="Имя колонки страны в CSV")
    parser.add_argument("--city-col", default=None, help="Имя колонки города в CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {args.data}. "
            "Создайте data/raw/real_estate.csv или передайте --data с правильным путем."
        )
    result = train_and_select_best(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        country=args.country,
        city=args.city,
        country_col=args.country_col,
        city_col=args.city_col,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
