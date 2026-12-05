"""
Tahap 0 — Pengambilan Data
Ambil jumlah unduhan harian paket PyPI dari pypistats.org API
(mirror resmi data Google BigQuery PyPI).
"""
import os
import json
from pathlib import Path
import requests
import pandas as pd

PACKAGE = "langchain"              # ganti kalau bentrok dengan kelompok lain
OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)

API_URL = f"https://pypistats.org/api/packages/{PACKAGE}/overall"


def fetch():
    params = {"mirrors": "false"}  # hanya hitung unduhan non-mirror
    r = requests.get(API_URL, params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()

    rows = payload["data"]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["category"] == "without_mirrors"].copy()
    df = df[["date", "downloads"]].sort_values("date").reset_index(drop=True)

    return df, payload


def main():
    df, raw = fetch()

    csv_path = OUT_DIR / f"{PACKAGE}_daily_downloads.csv"
    raw_path = OUT_DIR / f"{PACKAGE}_api_raw.json"

    df.to_csv(csv_path, index=False)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)

    print(f"Paket            : {PACKAGE}")
    print(f"Jumlah observasi : {len(df)} hari")
    print(f"Rentang tanggal  : {df['date'].min().date()}  s.d.  {df['date'].max().date()}")
    print(f"Total unduhan    : {df['downloads'].sum():,}")
    print(f"Rata-rata harian : {df['downloads'].mean():,.0f}")
    print(f"CSV disimpan ke  : {csv_path}")


if __name__ == "__main__":
    main()
