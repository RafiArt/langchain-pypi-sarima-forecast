"""
Tahap 4 — Peramalan & Evaluasi
Prediksi pada periode uji, hitung MAPE/RMSE/MAE/MASE,
plot hasil peramalan, lalu refit full-sample dan ramalkan 14 hari ke depan.
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

PACKAGE = "langchain"
DATA_DIR = Path(__file__).parent / "data"
CSV = DATA_DIR / f"{PACKAGE}_daily_downloads.csv"
MODEL_PKL = DATA_DIR / "03_sarimax_model.pkl"
HORIZON = 14          # hari ke depan setelah data terakhir
TEST_DAYS = 21


def load():
    df = pd.read_csv(CSV, parse_dates=["date"])
    df = df.set_index("date").asfreq("D")
    df["downloads"] = df["downloads"].interpolate(method="time")
    y = df["downloads"]
    return y, y.iloc[:-TEST_DAYS], y.iloc[-TEST_DAYS:]


def metrics(actual: pd.Series, pred: pd.Series, train: pd.Series):
    err = actual - pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err / actual)) * 100
    # MASE: skala terhadap naive-1 forecast pada training
    naive = np.mean(np.abs(train.diff().dropna()))
    mase = mae / naive if naive > 0 else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "MASE": mase}


def main():
    y, train, test = load()

    with open(MODEL_PKL, "rb") as f:
        bundle = pickle.load(f)
    fit = bundle["fit"]
    order = bundle["order"]
    s_order = bundle["seasonal_order"]

    # ---- forecast periode uji ----
    fc = fit.get_forecast(steps=len(test))
    pred = fc.predicted_mean
    pred.index = test.index
    ci = fc.conf_int(alpha=0.05)
    ci.index = test.index

    m = metrics(test, pred, train)
    print("=== Akurasi pada Data Uji ===")
    for k, v in m.items():
        print(f"{k:>7} : {v:,.3f}")

    pd.DataFrame([m]).to_csv(DATA_DIR / "04_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(train.index[-60:], train.iloc[-60:], color="#1f77b4", label="Train (60 hari terakhir)")
    ax.plot(test.index, test, color="black", label="Aktual (uji)", linewidth=1.3)
    ax.plot(pred.index, pred, color="#d62728", label="Prediksi", linewidth=1.3)
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1],
                    color="#d62728", alpha=0.15, label="95% CI")
    ax.set_title(f"Peramalan {PACKAGE} — Model SARIMA{order}x{s_order[:3]}_{s_order[3]}")
    ax.set_xlabel("Tanggal"); ax.set_ylabel("Unduhan harian")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "04_forecast_test.png", dpi=150)
    plt.close(fig)

    # tabel actual vs prediksi
    cmp = pd.DataFrame({"actual": test, "predicted": pred.round(1),
                        "ci_lower": ci.iloc[:, 0].round(1),
                        "ci_upper": ci.iloc[:, 1].round(1)})
    cmp.to_csv(DATA_DIR / "04_actual_vs_pred.csv")

    # ---- refit pada seluruh data, lalu ramalkan HORIZON hari ke depan ----
    print(f"\nRefit menggunakan seluruh {len(y)} observasi "
          f"lalu meramalkan {HORIZON} hari ke depan ...")
    model_full = SARIMAX(y, order=order, seasonal_order=s_order,
                         enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
    fc_future = model_full.get_forecast(steps=HORIZON)
    pred_future = fc_future.predicted_mean
    ci_future = fc_future.conf_int(alpha=0.05)

    future_df = pd.DataFrame({
        "date": pred_future.index.date,
        "forecast": pred_future.round(1).values,
        "ci_lower": ci_future.iloc[:, 0].round(1).values,
        "ci_upper": ci_future.iloc[:, 1].round(1).values,
    })
    print("\n=== Peramalan ke Depan ===")
    print(future_df.to_string(index=False))
    future_df.to_csv(DATA_DIR / "04_future_forecast.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y.index[-90:], y.iloc[-90:], color="#1f77b4", label="Historis")
    ax.plot(pred_future.index, pred_future, color="#2ca02c",
            label=f"Peramalan {HORIZON} hari", linewidth=1.3)
    ax.fill_between(ci_future.index, ci_future.iloc[:, 0], ci_future.iloc[:, 1],
                    color="#2ca02c", alpha=0.15, label="95% CI")
    ax.set_title(f"Peramalan Unduhan Harian {PACKAGE} — {HORIZON} Hari ke Depan")
    ax.set_xlabel("Tanggal"); ax.set_ylabel("Unduhan harian")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "04_forecast_future.png", dpi=150)
    plt.close(fig)

    print(f"\nSemua output disimpan di {DATA_DIR}")


if __name__ == "__main__":
    main()
