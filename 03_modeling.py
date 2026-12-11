"""
Tahap 3 — Identifikasi & Estimasi Model
Split train/test, grid search SARIMA(p,1,q)(P,1,Q)_7 (d dan D dari uji ADF/KPSS),
estimasi ulang dengan statsmodels SARIMAX, uji residual Ljung-Box,
dan simpan model terpilih.
"""
from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import itertools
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


def auto_select(train: pd.Series, d: int = 1, D: int = 1, max_order: int = 2):
    """Grid search SARIMA(p,d,q)(P,D,Q)_7 dengan d dan D tetap.

    d = 1 dan D = 1 ditetapkan dari hasil uji ADF/KPSS (02_stationarity.py).
    Kandidat harus konvergen dan residualnya (setelah membuang residual
    burn-in) lolos Ljung-Box pada lag 10, 15, dan 20. Dari kandidat yang
    lolos, dipilih AIC terendah. AIC hanya dibandingkan antar-model dengan
    d dan D yang sama.
    """
    print(f"Grid search SARIMA(p,{d},q)(P,{D},Q)_{SEASONAL_PERIOD}, "
          f"p,q,P,Q <= {max_order} ...")
    rng = range(max_order + 1)
    eligible, n_total = [], 0
    for p, q, P, Q in itertools.product(rng, rng, rng, rng):
        order, seasonal_order = (p, d, q), (P, D, Q, SEASONAL_PERIOD)
        n_total += 1
        try:
            fit = fit_sarimax(train, order, seasonal_order)
        except Exception:
            continue
        if not fit.mle_retvals.get("converged", False):
            continue
        lb = residual_ljung_box(fit, order, seasonal_order)
        pvalues = lb["lb_pvalue"]
        if pvalues.isna().any() or not (pvalues > 0.05).all():
            continue
        eligible.append((fit, order, seasonal_order))

    if not eligible:
        raise RuntimeError(
            "Tidak ada kandidat SARIMA yang konvergen dengan residual "
            "white noise pada lag Ljung-Box 10, 15, dan 20."
        )

    fit, order, seasonal_order = min(eligible, key=lambda item: item[0].aic)
    print(f"Kandidat lolos diagnostik: {len(eligible)} dari {n_total}")
    print(f"Model terpilih: {order} x {seasonal_order}")
    print(f"AIC = {fit.aic:.2f}")
    return fit, order, seasonal_order


def fit_sarimax(train, order, seasonal_order):
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    return fit


def residual_ljung_box(fit, order, seasonal_order, lags=(10, 15, 20)):
    """Ljung-Box pada residual setelah periode burn-in.

    Residual awal model ber-differencing (sebanyak fit.loglikelihood_burn,
    = d + D*s + ...) berasal dari inisialisasi difus dan nilainya kira-kira
    sama dengan level data (jutaan). Jika ikut dihitung, satu nilai ekstrem
    itu mendominasi varians sehingga autokorelasi tampak ~0 dan uji
    Ljung-Box lolos secara semu. Karena itu residual burn-in dibuang.
    """
    model_df = order[0] + order[2] + seasonal_order[0] + seasonal_order[2]
    resid = fit.resid.iloc[fit.loglikelihood_burn:]
    return acorr_ljungbox(resid, lags=list(lags), model_df=model_df,
                          return_df=True)


def ljung_box(fit, order, seasonal_order, lags=(10, 15, 20)):
    print("\n=== Uji Ljung-Box pada residual ===")
    lb = residual_ljung_box(fit, order, seasonal_order, lags)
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

    fit, order, s_order = auto_select(train)

    print("\n=== Ringkasan Model ===")
    print(fit.summary())

    ljung_box(fit, order, s_order)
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
