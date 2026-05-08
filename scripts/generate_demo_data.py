from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(n_rows: int = 1500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    districts = np.array(["center", "north", "south", "west", "east"])
    material = np.array(["brick", "panel", "monolith"])

    area = rng.normal(65, 18, n_rows).clip(20, 220)
    rooms = rng.integers(1, 6, n_rows)
    floor = rng.integers(1, 28, n_rows)
    total_floors = np.maximum(floor, rng.integers(5, 35, n_rows))
    year_built = rng.integers(1960, 2025, n_rows)
    distance_to_center = rng.normal(8, 4, n_rows).clip(0.2, 30)
    district = rng.choice(districts, n_rows)
    house_material = rng.choice(material, n_rows)
    country = np.array(["Kyrgyzstan"] * n_rows)
    city = rng.choice(["Bishkek", "Osh", "Karakol"], n_rows, p=[0.72, 0.2, 0.08])

    district_coef = pd.Series(district).map(
        {"center": 1.45, "north": 1.08, "south": 0.95, "west": 1.1, "east": 1.0}
    )
    material_coef = pd.Series(house_material).map({"brick": 1.08, "panel": 0.96, "monolith": 1.15})
    city_coef = pd.Series(city).map({"Bishkek": 1.08, "Osh": 0.9, "Karakol": 0.82})
    age = 2026 - year_built

    price = (
        42000
        + area * 2100
        + rooms * 19000
        - distance_to_center * 6200
        - age * 800
        + floor * 950
    )
    price = price * district_coef.values * material_coef.values * city_coef.values
    price += rng.normal(0, 22000, n_rows)

    df = pd.DataFrame(
        {
            "area": area.round(2),
            "rooms": rooms,
            "floor": floor,
            "total_floors": total_floors,
            "year_built": year_built,
            "distance_to_center": distance_to_center.round(2),
            "country": country,
            "city": city,
            "district": district,
            "house_material": house_material,
            "price": price.round(2),
        }
    )
    return df


def main() -> None:
    out_path = Path("data/raw/real_estate.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
