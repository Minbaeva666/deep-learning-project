from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def _find_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    lower_to_original = {col.lower(): col for col in df.columns}
    for alias in aliases:
        if alias.lower() in lower_to_original:
            return lower_to_original[alias.lower()]
    return None


def load_dataframe(
    csv_path: str | Path,
    country: str | None = None,
    city: str | None = None,
    country_col: str | None = None,
    city_col: str | None = None,
) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = pd.read_csv(path)
    if "price" not in df.columns:
        raise ValueError("Ожидается колонка целевой переменной 'price'.")

    resolved_country_col = country_col or _find_column(df, ["country", "country_name", "state_country"])
    resolved_city_col = city_col or _find_column(df, ["city", "town", "locality"])

    if country:
        if not resolved_country_col:
            raise ValueError("Фильтр country задан, но колонка страны не найдена.")
        df = df[df[resolved_country_col].astype(str).str.lower() == country.lower()]

    if city:
        if not resolved_city_col:
            raise ValueError("Фильтр city задан, но колонка города не найдена.")
        df = df[df[resolved_city_col].astype(str).str.lower() == city.lower()]

    if len(df) == 0:
        raise ValueError("После фильтрации по локации не осталось строк. Проверьте значения city/country.")

    return df


def split_data(df: pd.DataFrame, target_col: str = "price", test_size: float = 0.2, random_state: int = 42):
    x = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)
