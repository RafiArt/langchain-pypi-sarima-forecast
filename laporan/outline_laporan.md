# Outline Laporan UAS — Analisis Deret Waktu
**Judul:** Peramalan Jumlah Unduhan Harian Paket Python `langchain` di PyPI
Menggunakan Model SARIMA sebagai Indikator Adopsi Pustaka LLM

---

## BAB 1 — PENDAHULUAN

### 1.1 Latar Belakang
- Pertumbuhan pesat ekosistem AI & LLM sejak 2023 (ChatGPT, GPT-4, dst.).
- `langchain` menjadi pustaka Python de-facto untuk orkestrasi LLM
  (agent, retrieval, chain).
- Jumlah unduhan harian paket di PyPI ≈ indikator adopsi pustaka oleh
  komunitas developer. Peramalan tren unduhan bermanfaat untuk
  pengelola paket (kapasitas CDN), vendor LLM (perkiraan integrasi),
  dan riset akademis difusi teknologi.
- Data tersedia terbuka melalui `pypistats.org` (mirror Google BigQuery
  publik `bigquery-public-data.pypi`).

### 1.2 Rumusan Masalah
1. Apakah data unduhan harian `langchain` bersifat stasioner, dan
   bagaimana pola musimannya?
2. Model SARIMA (p,d,q)(P,D,Q,s) manakah yang paling sesuai berdasarkan
   kriteria AIC dan diagnostik residual?
3. Seberapa akurat model tersebut memprediksi unduhan 3 minggu ke depan,
   diukur dengan MAE, RMSE, dan MAPE?

### 1.3 Tujuan Penelitian
1. Menguji stasioneritas deret unduhan `langchain` melalui uji ADF &
   KPSS, serta mengidentifikasi komponen tren dan musiman.
2. Membangun model SARIMA terbaik untuk data unduhan harian `langchain`.
3. Mengevaluasi akurasi peramalan model pada data uji serta menghasilkan
   peramalan 14 hari ke depan.

### 1.4 Hipotesis Penelitian
- **H₁:** Data unduhan harian `langchain` tidak stasioner pada level
  dan memiliki komponen musiman mingguan (s = 7).
- **H₂:** Model SARIMA dengan differencing musiman (D = 1, s = 7)
  menghasilkan residual yang berupa white noise (Ljung-Box p > 0.05).
- **H₃:** Model menghasilkan MAPE < 15% pada data uji, tergolong
  akurasi peramalan yang baik (Lewis, 1982).

---

## BAB 2 — LANDASAN TEORI

### 2.1 Konsep Dasar Deret Waktu
- Definisi deret waktu, komponen (tren, musiman, siklus, residual).
- Stasioneritas (weak/strong), differencing, white noise.
- Autocorrelation Function (ACF) dan Partial ACF (PACF).
- Model AR(p), MA(q), ARMA, ARIMA(p,d,q), SARIMA(p,d,q)(P,D,Q,s).
- Information criteria: AIC, BIC.

### 2.2 Teori Terkait Studi Kasus
- Ekosistem PyPI & distribusi paket Python.
- Difusi inovasi dalam adopsi perangkat lunak open source.
- Peran indikator unduhan untuk mengukur adopsi pustaka.

### 2.3 Penelitian Terdahulu (minimal 5 jurnal, 5 tahun terakhir)
Isi dengan minimal 5 referensi, contoh kata kunci pencarian:
- "ARIMA forecasting software downloads"
- "Time series analysis open source adoption"
- "SARIMA network traffic forecasting"
- "PyPI ecosystem analysis"
- "LLM adoption diffusion"
Gunakan Google Scholar + filter 2021–2026, gaya sitasi APA/IEEE
konsisten, kelola via Mendeley/Zotero.

---

## BAB 3 — METODE PENELITIAN

### 3.1 Desain Penelitian
Penelitian kuantitatif deskriptif-prediktif dengan pendekatan analisis
deret waktu univariat.

### 3.2 Teknik Pengumpulan Data
- **Sumber:** API `pypistats.org/api/packages/langchain/overall` yang
  merujuk data `bigquery-public-data.pypi.file_downloads`.
- **Periode:** 180 hari terakhir (rentang aktual lihat output
  `fetch_data.py`).
- **Granularitas:** harian; kategori `without_mirrors` untuk
  menghindari double-count dari mirror.
- **Populasi vs sampel:** populasi = seluruh request unduhan file
  paket `langchain`; data dianggap populasi karena mencakup seluruh
  hari dalam periode.

### 3.3 Definisi Operasional Variabel
| Variabel | Satuan | Keterangan |
|---|---|---|
| `date` | tanggal (YYYY-MM-DD) | indeks waktu, interval harian |
| `downloads` | hitungan unduhan | jumlah request unduhan file paket
`langchain` pada tanggal tsb, tidak termasuk mirror |

### 3.4 Prosedur Analisis Data
1. **Eksplorasi plot** — plot deret waktu, boxplot per hari-dalam-minggu,
   dekomposisi musiman.
2. **Uji stasioneritas** — ADF (H₀: non-stasioner) & KPSS (H₀: stasioner)
   pada data asli, setelah differencing orde 1, dan setelah differencing
   musiman (s = 7).
3. **Identifikasi model** — inspeksi ACF/PACF + `pmdarima.auto_arima`
   dengan kriteria AIC, batas `max_p = max_q = 4`, `max_P = max_Q = 2`.
4. **Estimasi parameter** — `statsmodels.SARIMAX`, estimasi MLE.
5. **Diagnostik residual** — Ljung-Box (lag 10, 15, 20), plot QQ,
   histogram, ACF residual.
6. **Peramalan & evaluasi** — split hold-out 21 hari terakhir sebagai
   data uji, hitung MAE, RMSE, MAPE, MASE; refit pada seluruh data
   untuk peramalan 14 hari ke depan.

---

## BAB 4 — HASIL DAN PEMBAHASAN

### 4.1 Deskripsi Data
- Jumlah observasi, rentang tanggal, min/median/max, mean, std,
  skewness, kurtosis — ambil dari `data/01_descriptive_stats.csv`.
- Grafik: `01_timeseries_plot.png`, `01_weekly_boxplot.png`,
  `01_decomposition.png`. Bahas: tren, siklus mingguan
  (weekend turun), outlier.

### 4.2 Hasil Uji Prasyarat
- Tabel hasil uji ADF & KPSS (data asli, d = 1, d = 1 & D = 1 s = 7)
  dari `02_stationarity_tests.csv`.
- Interpretasi ACF/PACF dari `02_acf_pacf_asli.png`,
  `02_acf_pacf_d1.png`, `02_acf_pacf_d1_s7.png`.
- Kesimpulan: order differencing non-musiman (d) dan musiman (D) yang
  dibutuhkan.

### 4.3 Hasil Analisis
- Model terpilih (p,d,q)(P,D,Q,s=7) dan nilai AIC dari
  `03_model_summary.txt`.
- Tabel koefisien dengan standar error, p-value.
- Hasil Ljung-Box (`03_ljungbox.csv`), plot diagnostik
  (`03_residual_diagnostics.png`).
- Tabel akurasi (`04_metrics.csv`): MAE, RMSE, MAPE, MASE.
- Plot peramalan pada data uji (`04_forecast_test.png`) dan peramalan
  14 hari ke depan (`04_forecast_future.png`).
- Tabel actual vs predicted (`04_actual_vs_pred.csv`) &
  future forecast (`04_future_forecast.csv`).

### 4.4 Interpretasi Hasil
- Kaitkan pola musiman mingguan dengan perilaku developer
  (unduhan lebih rendah Sabtu–Minggu).
- Diskusikan apakah MAPE tergolong baik (< 10%), wajar (10–20%),
  atau kurang (> 20%) per klasifikasi Lewis (1982).
- Bahas keterbatasan: event eksogen (rilis besar, outage) tidak
  dimodelkan, periode data terbatas 180 hari.

---

## BAB 5 — KESIMPULAN DAN SARAN

### 5.1 Ringkasan Temuan
- Jawab tiga rumusan masalah secara ringkas.
- Status tiap hipotesis (diterima/ditolak) berdasarkan hasil uji.

### 5.2 Model yang Layak
- Spesifikasi SARIMA final beserta justifikasi: AIC terkecil,
  residual white noise, akurasi MAPE pada uji.

### 5.3 Rekomendasi
- **Praktis:** dukung kapasitas infrastruktur mirror PyPI mengikuti
  tren mingguan; vendor LLM dapat memakai sinyal ini untuk peramalan
  kapasitas API.
- **Penelitian lanjutan:**
  - Perluas periode (BigQuery penuh > 1 tahun) untuk menangkap
    musiman tahunan.
  - Bandingkan dengan model lain: Exponential Smoothing (ETS),
    Prophet, LSTM.
  - Multivariat dengan regresor eksogen (rilis versi, jumlah bintang
    repo GitHub).

---

## Referensi
Gunakan Mendeley/Zotero. Pilih **satu** gaya (APA 7 atau IEEE) dan
pakai konsisten. Minimal 5 artikel jurnal 5 tahun terakhir.

## Lampiran
- **A. Kode Program:** semua script `.py` di root (`fetch_data.py`,
  `01_eda.py`, `02_stationarity.py`, `03_modeling.py`, `04_forecast.py`).
- **B. Dataset:** `data/langchain_daily_downloads.csv` serta
  `data/langchain_api_raw.json`.
- **C. Deskripsi Sumber, Periode, dan Interval Pengamatan:**
  Lihat bagian "Deskripsi Sumber, Periode, dan Interval Pengamatan Dataset"
  pada [`../README.md`](../README.md) — memuat identitas dataset, sumber
  (pypistats.org / BigQuery PyPI), periode (2026-06-07 s.d. 2026-12-04,
  181 hari), interval harian, struktur kolom, statistik awal,
  pertimbangan etis, dan prosedur reproduksi.
