"""
Script crawl gia nha bang Selenium.

Luu y:
- Can sua URL + CSS selector theo website bat dong san ban muon crawl.
- Script nay la khung co ban de chay dinh ky.
"""

from pathlib import Path
import time

import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options


OUTPUT_PATH = Path("data/latest_market_data.csv")
TARGET_URL = "https://example.com/real-estate"


def main():
    options = Options()
    options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)
    driver.get(TARGET_URL)
    time.sleep(3)

    cards = driver.find_elements(By.CSS_SELECTOR, ".listing-card")
    rows = []
    for card in cards:
        try:
            price = card.find_element(By.CSS_SELECTOR, ".price").text
            area = card.find_element(By.CSS_SELECTOR, ".area").text
            location = card.find_element(By.CSS_SELECTOR, ".location").text
            rows.append({"price_text": price, "area_text": area, "location": location})
        except Exception:
            continue

    driver.quit()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(rows)} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
