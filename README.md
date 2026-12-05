# UAS Statistika & Probabilitas — Analisis Deret Waktu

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
| Jumlah titik waktu | min. 100 | ~180 hari harian via pypistats API |
| Variabel | 1 variabel utama, interval konsisten | `downloads` harian |
| Sumber data | Dataset sekunder / log sistem | API publik pypistats.org (sumber: BigQuery PyPI) |
| Uji prasyarat | Plot, ADF/KPSS, ACF/PACF | Lihat `02_stationarity.py` |
| Analisis inti | ARIMA/SARIMA, diagnostik, peramalan | `03_modeling.py`, `04_forecast.py` |
| Kriteria valid | White noise (Ljung-Box), MAPE/RMSE/MAE | Dihitung di tahap 4 |
| Software | Python (statsmodels, pmdarima) | Lihat `requirements.txt` |

## Struktur Direktori
```
uas/
├── README.md               # dokumen ini
├── requirements.txt        # dependensi Python
├── fetch_data.py           # Tahap 0 — ambil data dari pypistats API
├── 01_eda.py               # Tahap 1 — statistik deskriptif & visualisasi
├── 02_stationarity.py      # Tahap 2 — uji stasioneritas + ACF/PACF
├── 03_modeling.py          # Tahap 3 — fitting ARIMA/SARIMA (auto_arima)
├── 04_forecast.py          # Tahap 4 — peramalan + metrik MAPE/RMSE/MAE
├── data/                   # output CSV & grafik
└── laporan/
    └── outline_laporan.md  # kerangka laporan 5 bab
```

## Cara Menjalankan
```bash
# 1. install dependensi
pip install -r requirements.txt

# 2. ambil data (hanya sekali)
python fetch_data.py

# 3. jalankan tahap analisis berurutan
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
| Tanggal pengambilan | 2026-12-05 |

## 3. Periode Pengamatan
| Item | Keterangan |
|---|---|
| Tanggal mulai | 2026-06-07 |
| Tanggal akhir | 2026-12-04 |
| Lama periode | 181 hari (± 6 bulan) |
| Alasan periode | API `pypistats.org` menyediakan data harian rolling ± 180 hari terakhir pada setiap permintaan; sudah memenuhi syarat minimum UAS ≥ 100 titik waktu |

## 4. Interval Pengamatan
| Item | Keterangan |
|---|---|
| Granularitas | Harian (daily) |
| Satuan waktu | 1 hari kalender UTC |
| Konsistensi interval | Konsisten — tiap tanggal muncul tepat satu kali, tanpa gap |
| Penanganan tanggal kosong | Diinterpolasi temporal (`pandas.interpolate(method="time")`); pada pengambilan 2026-12-05 tidak ditemukan tanggal kosong |
| Zona waktu | UTC (mengikuti BigQuery PyPI) |

## 5. Struktur Berkas
| Kolom | Tipe data | Satuan | Deskripsi |
|---|---|---|---|
| `date` | tanggal (ISO 8601, `YYYY-MM-DD`) | hari | Tanggal pengamatan (UTC) |
| `downloads` | bilangan bulat (int64) | hitungan | Jumlah unduhan file paket `langchain` pada tanggal tsb; tidak termasuk mirror resmi (`mirrors=false`) untuk menghindari double-count |

Lima baris pertama berkas `langchain_daily_downloads.csv`:
```
date,downloads
2026-06-07,9792205
2026-06-08,11171424
2026-06-09,11245032
2026-06-10,11197736
2026-06-11,11399019
```

## 6. Ringkasan Statistik Awal
| Statistik | Nilai |
|---|---|
| Jumlah observasi | 181 hari |
| Total unduhan sepanjang periode | 1.335.140.239 |
| Rata-rata unduhan harian | 7.376.465 |
| Simpangan baku | 2.376.575 |
| Minimum harian | 4.301.971 |
| Maksimum harian | 12.065.860 |
| Skewness | 0,511 |
| Kurtosis | -1,344 |

## 7. Pertimbangan Etis & Privasi
Dataset hanya memuat jumlah unduhan agregat per hari. Tidak ada
informasi pribadi (IP address, user-agent, identitas pengguna),
sehingga tidak menimbulkan isu privasi pengguna.

## 8. Prosedur Reproduksi
Untuk menghasilkan ulang berkas dataset:
```bash
cd d:/DATAKU/MATKUL/statprob/uas
python fetch_data.py
```
Karena endpoint pypistats bersifat *rolling*, apabila script dijalankan
pada tanggal berbeda, rentang tanggal akan ikut bergeser mengikuti
180 hari terakhir saat eksekusi. Berkas CSV yang dipakai dalam laporan
ini adalah hasil eksekusi tanggal **2026-12-05**.
