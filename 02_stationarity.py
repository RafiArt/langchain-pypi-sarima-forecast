"""
Tahap 2 — Uji Prasyarat Deret Waktu
Uji stasioneritas (ADF & KPSS), plot ACF & PACF.
Mengisi subbab 4.2 Hasil uji prasyarat pada laporan.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings("ignore")

PACKAGE = "langchain"
DATA_DIR = Path(__file__).parent / "data"
CSV = DATA_DIR / f"{PACKAGE}_daily_downloads.csv"


def load():
    df = pd.read_csv(CSV, parse_dates=["date"])
    df = df.set_index("date").asfreq("D")
    df["downloads"] = df["downloads"].interpolate(method="time")
    return df["downloads"]


def adf_test(series: pd.Series, label: str):
    stat, pval, _, _, crit, _ = adfuller(series.dropna(), autolag="AIC")
    print(f"ADF [{label}] : stat={stat:.4f}  p-value={pval:.4f}  "
          f"critical 5%={crit['5%']:.4f}  => "
          f"{'STASIONER' if pval < 0.05 else 'TIDAK stasioner'}")
    return {"test": "ADF", "series": label, "stat": stat, "pvalue": pval}


def kpss_test(series: pd.Series, label: str):
    stat, pval, _, crit = kpss(series.dropna(), regression="c", nlags="auto")
    print(f"KPSS[{label}] : stat={stat:.4f}  p-value={pval:.4f}  "
          f"critical 5%={crit['5%']:.4f}  => "
          f"{'STASIONER' if pval > 0.05 else 'TIDAK stasioner'}")
    return {"test": "KPSS", "series": label, "stat": stat, "pvalue": pval}


def plot_correlograms(series: pd.Series, suffix: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    plot_acf(series.dropna(), lags=40, ax=axes[0])
    plot_pacf(series.dropna(), lags=40, ax=axes[1], method="ywm")
    axes[0].set_title(f"ACF — {suffix}")
    axes[1].set_title(f"PACF — {suffix}")
    fig.tight_layout()
    fig.savefig(DATA_DIR / f"02_acf_pacf_{suffix}.png", dpi=150)
    plt.close(fig)


def main():
    y = load()
    results = []

    print("=== Uji Stasioneritas pada Data Asli ===")
    results.append(adf_test(y, "asli"))
    results.append(kpss_test(y, "asli"))
    plot_correlograms(y, "asli")

    print("\n=== Differencing orde 1 (d=1) ===")
    d1 = y.diff()
    results.append(adf_test(d1, "d=1"))
    results.append(kpss_test(d1, "d=1"))
    plot_correlograms(d1, "d1")

    print("\n=== Seasonal Differencing (D=1, s=7) + d=1 ===")
    d1_s7 = y.diff().diff(7)
    results.append(adf_test(d1_s7, "d=1 & D=1, s=7"))
    results.append(kpss_test(d1_s7, "d=1 & D=1, s=7"))
    plot_correlograms(d1_s7, "d1_s7")

    pd.DataFrame(results).to_csv(DATA_DIR / "02_stationarity_tests.csv",
                                 index=False)
    print("\nRingkasan uji disimpan: 02_stationarity_tests.csv")
    print("Grafik ACF/PACF disimpan di folder data/")


if __name__ == "__main__":
    main()
