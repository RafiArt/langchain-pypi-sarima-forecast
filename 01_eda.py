"""
Tahap 1 — Exploratory Data Analysis (EDA)
Statistik deskriptif, plot deret waktu, dekomposisi tren/musiman.
Mengisi subbab 4.1 Deskripsi data pada laporan.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

PACKAGE = "langchain"
DATA_DIR = Path(__file__).parent / "data"
CSV = DATA_DIR / f"{PACKAGE}_daily_downloads.csv"


def load():
    df = pd.read_csv(CSV, parse_dates=["date"])
    df = df.set_index("date").asfreq("D")
    # imputasi sederhana jika ada tanggal kosong
    df["downloads"] = df["downloads"].interpolate(method="time")
    return df


def descriptive(df: pd.DataFrame):
    desc = df["downloads"].describe()
    print("=== Statistik Deskriptif ===")
    print(desc.round(2).to_string())
    print()
    print(f"Skewness : {df['downloads'].skew():.3f}")
    print(f"Kurtosis : {df['downloads'].kurt():.3f}")
    desc.to_csv(DATA_DIR / "01_descriptive_stats.csv")


def plot_series(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df.index, df["downloads"], color="#1f77b4")
    ax.set_title(f"Unduhan Harian Paket PyPI '{PACKAGE}'")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah unduhan")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "01_timeseries_plot.png", dpi=150)
    plt.close(fig)


def plot_weekly_boxplot(df: pd.DataFrame):
    tmp = df.copy()
    # tmp["dow"] = tmp.index.day_name()
    # order = ["Monday", "Tuesday", "Wednesday", "Thursday",
    #          "Friday", "Saturday", "Sunday"]
    # tmp["dow"] = pd.Categorical(tmp.index.day_name(), categories=order, ordered=True)
    order = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    hari = dict(enumerate(order))
    tmp["dow"] = pd.Categorical(
        tmp.index.dayofweek.map(hari),
        categories=order,
        ordered=True,
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    tmp.boxplot(column="downloads", by="dow", ax=ax, grid=False,
                positions=range(7), rot=30)
    ax.set_xticklabels(order)
    ax.set_title("Distribusi Unduhan per Hari dalam Minggu")
    ax.set_xlabel("")
    ax.set_ylabel("Jumlah unduhan")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(DATA_DIR / "01_weekly_boxplot.png", dpi=150)
    plt.close(fig)


def decomposition(df: pd.DataFrame):
    # periode 7 untuk musiman mingguan
    result = seasonal_decompose(df["downloads"], model="additive", period=7)
    fig = result.plot()
    fig.set_size_inches(11, 7)
    fig.suptitle("Dekomposisi Musiman (periode 7 hari)", y=1.02)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "01_decomposition.png", dpi=150)
    plt.close(fig)


def main():
    df = load()
    descriptive(df)
    plot_series(df)
    plot_weekly_boxplot(df)
    decomposition(df)
    print(f"\nGrafik disimpan ke folder: {DATA_DIR}")


if __name__ == "__main__":
    main()
