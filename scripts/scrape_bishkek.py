#!/usr/bin/env python3
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


def scrape_lalafo_bishkek(max_pages: int = 5) -> pd.DataFrame:

    base_url = "https://lalafo.kg/bishkek/kvartiry/prodazha-kvartir"
    data = []

    for page in range(1, max_pages + 1):
        url = f"{base_url}?page={page}"
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(response.content, "html.parser")

        # Пример селекторов (нужно проверить на сайте)
        listings = soup.find_all("div", class_="listing-item")

        for listing in listings:
            try:
                price_text = listing.find("span", class_="price").text.strip()
                price = float(price_text.replace("сом", "").replace(" ", ""))

                title = listing.find("h3").text.strip()
                # Парсим из заголовка: площадь, комнаты
                # Пример: "3-комнатная квартира, 75 м²"
                rooms = int(title.split("-")[0]) if "-" in title else None
                area = float(title.split("м²")[0].split(",")[-1].strip()) if "м²" in title else None

                district = listing.find("span", class_="location").text.strip()

                data.append({
                    "area": area,
                    "rooms": rooms,
                    "price": price,
                    "district": district,
                    "city": "Bishkek",
                    "country": "Kyrgyzstan",
                })
            except (AttributeError, ValueError):
                continue

        time.sleep(1)  # Задержка, чтобы не забанили

    return pd.DataFrame(data)


def main() -> None:
    df = scrape_lalafo_bishkek(max_pages=3)
    out_path = Path("data/raw/bishkek_real_estate.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Собрано {len(df)} записей, сохранено в {out_path}")


if __name__ == "__main__":
    main()</content>
<parameter name="filePath">/Users/kminbaevaicloud.com/projects/deepLearning/scripts/scrape_bishkek.py