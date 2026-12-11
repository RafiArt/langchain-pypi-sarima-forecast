# UAS Statistika & Probabilitas — Analisis Deret Waktu

**Author:**

<u>**MUHAMMAD AINURROFIQ ANWAR BUHANG**</u>  
NIM: 26051905007

<u>**MEAKHEL GUNAWAN**</u>  
NIM: 26051905019

---

## Judul Proyek

**Peramalan Jumlah Unduhan Harian Paket Python `langchain` di PyPI Menggunakan Model SARIMA sebagai Indikator Adopsi Pustaka LLM**


## Ringkasan
Proyek ini menganalisis dan meramalkan jumlah unduhan harian paket Python `langchain`
pada repositori Python Package Index (PyPI). `langchain` adalah pustaka orkestrasi
aplikasi berbasis Large Language Model (LLM) yang sangat populer di rumpun AI/Data
Science. Jumlah unduhan harian paket ini dapat dipandang sebagai *leading indicator*
adopsi teknologi LLM di komunitas developer Python.

## Pemenuhan Ketentuan UAS
| Aspek | Ketentuan | Pemenuhan |
|---|---|---|
| Rumpun | Informatika (AI/Data Science) | Pustaka LLM, developer analytics |
| Jumlah titik waktu | min. 100 | 181 observasi harian via pypistats API |
| Variabel | 1 variabel utama, interval konsisten | `downloads` harian |
| Sumber data | Dataset sekunder / log sistem | API publik pypistats.org (sumber: BigQuery PyPI) |
| Uji prasyarat | Plot, ADF/KPSS, ACF/PACF | Lihat `02_stationarity.py` |
| Analisis inti | ARIMA/SARIMA, diagnostik, peramalan | `03_modeling.py`, `04_forecast.py` |
| Kriteria valid | Residual white noise (Ljung-Box), MAPE/RMSE/MAE | Diagnostik di tahap 3; akurasi di tahap 4 |
| Software | Python (statsmodels) | Lihat `requirements.txt` |

## Hasil Pemodelan Terbaru
Hasil berikut menggunakan 181 observasi dari **2026-06-11 sampai 2026-12-08**,
dengan 160 observasi untuk pelatihan dan 21 hari terakhir untuk pengujian.

| Ukuran | Hasil |
|---|---:|
| Model terpilih | SARIMA(2,1,2)(0,1,2)₇ |
| AIC | 3780.428 |
| Ljung–Box lag 10 (p-value) | 0.4237 |
| Ljung–Box lag 15 (p-value) | 0.2690 |
| Ljung–Box lag 20 (p-value) | 0.3957 |
| MAPE data uji | 4.94% |
| RMSE data uji | 322,137 |
| MAE data uji | 256,467 |
| MASE data uji | 0.669 |

Semua p-value Ljung–Box pada lag 10, 15, dan 20 lebih besar dari 0.05, sehingga
residual lolos kriteria *white noise*. Orde differencing ditetapkan d = 1 dan
D = 1 berdasarkan uji ADF/KPSS, lalu dilakukan grid search
p, q, P, Q ∈ {0, 1, 2} (81 kandidat). Kandidat yang tidak konvergen atau gagal
Ljung–Box dikeluarkan (7 lolos), lalu dipilih AIC terendah.

**Catatan perbaikan:** uji Ljung–Box kini dihitung pada residual setelah periode
*burn-in* (`fit.loglikelihood_burn`). Residual pertama model ber-differencing
berasal dari inisialisasi difus dan bernilai kira-kira sama dengan level data
(±11 juta). Pada versi sebelumnya residual itu ikut dihitung, sehingga
autokorelasi tampak mendekati nol dan model SARIMA(0,1,0)(2,0,2)₇ lolos secara
semu; tanpa residual burn-in, model tersebut gagal Ljung–Box (p < 0.01 di
semua lag). Rincian ada di `data/03_ljungbox.csv`,
`data/03_model_summary.txt`, dan `data/04_metrics.csv`.

## Struktur Direktori
```
uas/
├── README.md               # dokumen ini
├── requirements.txt        # dependensi Python
├── fetch_data.py           # Tahap 0 — ambil data dari pypistats API
├── 01_eda.py               # Tahap 1 — statistik deskriptif & visualisasi
├── 02_stationarity.py      # Tahap 2 — uji stasioneritas + ACF/PACF
├── 03_modeling.py          # Tahap 3 — grid search & fitting SARIMA
├── 04_forecast.py          # Tahap 4 — peramalan + metrik MAPE/RMSE/MAE
├── data/                   # output CSV & grafik
└── laporan/
    └── outline_laporan.md  # kerangka laporan 5 bab
```

## Cara Menjalankan
### Windows (venv)

Buka PowerShell di folder proyek, lalu jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika ingin mengambil data terbaru dari API, jalankan `fetch_data.py` (perlu
koneksi internet). Data CSV juga sudah tersedia di folder `data/`, jadi langkah
ini bisa dilewati untuk memakai data yang ada. Selanjutnya jalankan analisis
secara berurutan:

```powershell
python fetch_data.py
python 01_eda.py
python 02_stationarity.py
python 03_modeling.py
python 04_forecast.py
```

### macOS / Linux

```bash
# Buat dan aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Instal dependensi
pip install -r requirements.txt

# Ambil data terbaru (opsional; perlu koneksi internet)
python fetch_data.py

# Jalankan tahap analisis berurutan
python 01_eda.py
python 02_stationarity.py
python 03_modeling.py
python 04_forecast.py
```

Setiap script menyimpan tabel/grafik ke folder `data/` sehingga bisa langsung
dicantumkan ke dalam laporan.

## Catatan Topik
Judul & paket harus **unik** antar kelompok. Jika paket `langchain` sudah dipakai
kelompok lain, cukup ubah variabel `PACKAGE` di [fetch_data.py](fetch_data.py#L10).
Rekomendasi alternatif: `openai`, `llama-index`, `fastapi`, `pydantic`,
`polars`, `duckdb`, `transformers`, `huggingface_hub`.

---

# Deskripsi Sumber, Periode, dan Interval Pengamatan Dataset
*(bagian ini memenuhi ketentuan lampiran UAS: deskripsi sumber data, periode,
dan interval pengamatan untuk metode Deret Waktu)*

## 1. Identitas Dataset
| Item | Keterangan |
|---|---|
| Nama dataset | Unduhan Harian Paket PyPI `langchain` |
| Berkas | `data/langchain_daily_downloads.csv` |
| Berkas respons mentah | `data/langchain_api_raw.json` |
| Format | CSV, UTF-8, pemisah koma |
| Jumlah kolom | 2 |
| Jumlah baris (observasi) | 181 |
| Ukuran berkas | ± 3,6 KB |

## 2. Sumber Data
| Item | Keterangan |
|---|---|
| Nama penyedia | PyPI Stats (pypistats.org) |
| Jenis sumber | Dataset sekunder, publik, bebas akses |
| Sumber hulu (upstream) | Google BigQuery public dataset `bigquery-public-data.pypi.file_downloads` |
| Pengelola PyPI | Python Software Foundation (PSF) |
| Endpoint API | `https://pypistats.org/api/packages/langchain/overall?mirrors=false` |
| Metode pengambilan | HTTP GET via pustaka `requests` Python (lihat `fetch_data.py`) |
| Autentikasi | Tidak diperlukan (akses publik) |
| Lisensi data | PyPI download statistics bersifat publik, bebas dipakai untuk riset dan laporan |
| Tanggal pengambilan | 2026-12-09 |

## 3. Periode Pengamatan
| Item | Keterangan |
|---|---|
| Tanggal mulai | 2026-06-11 |
| Tanggal akhir | 2026-12-08 |
| Lama periode | 181 hari (± 6 bulan) |
| Alasan periode | API `pypistats.org` menyediakan data harian rolling sekitar 180 hari terakhir pada setiap permintaan; sudah memenuhi syarat minimum UAS ≥ 100 titik waktu |

## 4. Interval Pengamatan
| Item | Keterangan |
|---|---|
| Granularitas | Harian (daily) |
| Satuan waktu | 1 hari kalender UTC |
| Konsistensi interval | Konsisten — tiap tanggal muncul tepat satu kali, tanpa gap |
| Penanganan tanggal kosong | Diinterpolasi temporal (`pandas.interpolate(method="time")`); pada pengambilan 2026-12-09 tidak ditemukan tanggal kosong |
| Zona waktu | UTC (mengikuti BigQuery PyPI) |

## 5. Struktur Berkas
| Kolom | Tipe data | Satuan | Deskripsi |
|---|---|---|---|
| `date` | tanggal (ISO 8601, `YYYY-MM-DD`) | hari | Tanggal pengamatan (UTC) |
| `downloads` | bilangan bulat (int64) | hitungan | Jumlah unduhan file paket `langchain` pada tanggal tsb; tidak termasuk mirror resmi (`mirrors=false`) untuk menghindari double-count |

Lima baris pertama berkas `langchain_daily_downloads.csv`:
```
date,downloads
2026-06-11,11399019
2026-06-12,11350491
2026-06-13,10235125
2026-06-14,10420972
2026-06-15,12065860
```

## 6. Ringkasan Statistik Awal
| Statistik | Nilai |
|---|---|
| Jumlah observasi | 181 hari |
| Total unduhan sepanjang periode | 1.314.691.431 |
| Rata-rata unduhan harian | 7.263.489 |
| Simpangan baku | 2.328.297 |
| Minimum harian | 4.301.971 |
| Maksimum harian | 12.065.860 |
| Skewness | 0,600 |
| Kurtosis | -1,219 |

## 7. Pertimbangan Etis & Privasi
Dataset hanya memuat jumlah unduhan agregat per hari. Tidak ada
informasi pribadi (IP address, user-agent, identitas pengguna),
sehingga tidak menimbulkan isu privasi pengguna.

## 8. Prosedur Reproduksi
Untuk mengambil data rolling terbaru dan menjalankan ulang seluruh analisis,
aktifkan venv lalu jalankan dari folder proyek:
```bash
python fetch_data.py
python 01_eda.py
python 02_stationarity.py
python 03_modeling.py
python 04_forecast.py
```
Karena endpoint pypistats bersifat *rolling*, apabila script dijalankan
pada tanggal berbeda, rentang tanggal akan ikut bergeser mengikuti
sekitar 180 hari terakhir saat eksekusi. Dataset dan hasil model yang
diringkas di README ini diambil pada **2026-12-09**.
