"""
Tahap 3 — Identifikasi & Estimasi Model
Split train/test, auto_arima (pmdarima) untuk mencari (p,d,q)(P,D,Q,s=7),
estimasi ulang dengan statsmodels SARIMAX, uji residual Ljung-Box,
dan simpan model terpilih.
"""
from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings("ignore")

PACKAGE = "langchain"
DATA_DIR = Path(__file__).parent / "data"
CSV = DATA_DIR / f"{PACKAGE}_daily_downloads.csv"
TEST_DAYS = 21                     # 3 minggu terakhir untuk uji
SEASONAL_PERIOD = 7                # musiman mingguan


def load_split():
    df = pd.read_csv(CSV, parse_dates=["date"])
    df = df.set_index("date").asfreq("D")
    df["downloads"] = df["downloads"].interpolate(method="time")
    y = df["downloads"]
    train = y.iloc[:-TEST_DAYS]
    test = y.iloc[-TEST_DAYS:]
    return y, train, test


def auto_select(train: pd.Series):
    print("Mencari model terbaik via auto_arima ...")
    model = pm.auto_arima(
        train,
        start_p=0, start_q=0, max_p=4, max_q=4,
        d=None, max_d=2,
        seasonal=True, m=SEASONAL_PERIOD,
        start_P=0, start_Q=0, max_P=2, max_Q=2,
        D=None, max_D=1,
        information_criterion="aic",
        stepwise=True, suppress_warnings=True,
        trace=False, error_action="ignore",
    )
    print(f"Model terpilih: {model.order} x {model.seasonal_order}")
    print(f"AIC = {model.aic():.2f}")
    return model.order, model.seasonal_order


def fit_sarimax(train, order, seasonal_order):
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    return fit


def ljung_box(fit, lags=(10, 15, 20)):
    print("\n=== Uji Ljung-Box pada residual ===")
    lb = acorr_ljungbox(fit.resid, lags=list(lags), return_df=True)
    print(lb.round(4).to_string())
    verdict = "WHITE NOISE" if (lb["lb_pvalue"] > 0.05).all() \
              else "BELUM white noise"
    print(f"Kesimpulan: residual {verdict}")
    lb.to_csv(DATA_DIR / "03_ljungbox.csv")
    return lb


def plot_residuals(fit):
    fig = fit.plot_diagnostics(figsize=(11, 7))
    fig.tight_layout()
    fig.savefig(DATA_DIR / "03_residual_diagnostics.png", dpi=150)
    plt.close(fig)


def main():
    y, train, test = load_split()
    print(f"Train: {len(train)} hari, Test: {len(test)} hari")

    order, s_order = auto_select(train)
    fit = fit_sarimax(train, order, s_order)

    print("\n=== Ringkasan Model ===")
    print(fit.summary())

    ljung_box(fit)
    plot_residuals(fit)

    # simpan model dan konfigurasi
    with open(DATA_DIR / "03_sarimax_model.pkl", "wb") as f:
        pickle.dump({"fit": fit, "order": order,
                     "seasonal_order": s_order,
                     "train_end": train.index[-1]}, f)

    with open(DATA_DIR / "03_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(str(fit.summary()))

    print("\nModel & ringkasan disimpan di folder data/")


if __name__ == "__main__":
    main()
