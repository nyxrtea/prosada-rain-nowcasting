# PROSADA — Nowcasting Hujan Jawa Timur

Dashboard web untuk memprakirakan **kelas hujan 10–60 menit ke depan** di 10 stasiun AWS Jawa Timur.
Masukan model adalah data AWS dan citra satelit Himawari-9. Dua algoritma, **CNN-LSTM** dan **ANFIS**
(fuzzy Takagi-Sugeno), dilatih dan dinilai dengan perlakuan yang sama, lalu dibandingkan dengan
baseline persistensi ("ulangi hujan terakhir").

> Proyek Sains Data — Kelompok 11

## Fitur

- **Peta dan linimasa** T−60 hingga T+60 menit, tombol putar, mode Prediksi dan Aktual
- **Dua algoritma** (CNN-LSTM dan ANFIS) yang dapat dipilih dan dibandingkan langsung
- **Tabel, tren, dan ekspor** (CSV dan grafik PNG)
- **Halaman evaluasi** per stasiun: akurasi, CSI, POD, FAR, bias, matriks kebingungan, CSI per horizon, aturan fuzzy, dan perbandingan dengan baseline
- **Cuaca terkini** per kabupaten/kota sebagai pembanding (Open-Meteo)
- Mode terang dan gelap, responsif untuk layar ponsel

## Kelas hujan

| Kelas | Curah hujan per 10 menit |
|---|---|
| Tidak hujan | < 0,2 mm |
| Hujan ringan | 0,2 – < 2,0 mm |
| Hujan lebat | ≥ 2,0 mm |

Kolom `rr` pada data AWS bersifat kumulatif, jadi label dihitung dari **kenaikannya per 10 menit**.

## Ringkasan hasil

Data: 9 Nov – 9 Des 2025, 10 stasiun, 44.518 sekuens. Pembagian kronologis per stasiun, 80% latih dan 20% uji
(jeda 12 langkah). Hasil pada data uji, semua horizon:

| Model | CSI hujan | POD | FAR | ROC-AUC hujan |
|---|---|---|---|---|
| ANFIS | 0,244 | 0,410 | 0,623 | 0,853 |
| CNN-LSTM | 0,127 | 0,221 | 0,770 | 0,795 |
| Baseline persistensi | 0,250 | 0,401 | 0,599 | – |

ANFIS lebih baik daripada CNN-LSTM secara nyata (selisih CSI +0,116; selang 95% +0,073 s.d. +0,159),
tetapi **belum mengungguli baseline** pada CSI hujan total. Keunggulan ANFIS terlihat pada ROC-AUC dan pada
awal hujan. Hujan lebat hanya sekitar 1% data, sehingga skor kelas ini tidak stabil.

> **Peringatan:** PROSADA adalah prototipe penelitian. Prakiraan tidak selalu benar. Untuk keputusan yang
> menyangkut keselamatan, gunakan peringatan dini resmi dari BMKG.

## Teknologi

- **Backend:** Python, FastAPI, Uvicorn, NumPy, pandas, GeoPandas, h5py, scikit-learn
- **Model:** CNN-LSTM (dijalankan dengan NumPy, tanpa TensorFlow saat inferensi) dan ANFIS (NumPy)
- **Frontend:** HTML, CSS, JavaScript murni, Leaflet (peta), Chart.js (grafik)
- **Font:** IBM Plex Sans dan IBM Plex Mono (lisensi SIL OFL, dipasang lokal)

## Struktur proyek

```
.
├── main.py                      # backend FastAPI: model, prediksi, API, serve frontend
├── requirements.txt
├── static/
│   ├── index.html               # beranda
│   ├── dashboard.html           # dashboard
│   ├── style.css, home.css      # tema terang/gelap, responsif
│   ├── app.js                   # logika dashboard (peta, linimasa, tabel, grafik, ekspor)
│   └── vendor/                  # Leaflet, Chart.js, font (tanpa CDN)
├── anfis.py, anfis_sc.py        # model ANFIS (inferensi dan subtractive clustering)
├── train_anfis.py               # utilitas data dan pelatihan ANFIS
├── train_anfis_best.py          # seleksi fitur, pemilihan radius, pelatihan ANFIS terbaik
├── cnn_lstm_numpy.py            # inferensi CNN-LSTM dengan NumPy
├── cnn_eval.py                  # evaluasi CNN-LSTM
├── bandingkan_model.py          # perbandingan ANFIS vs CNN-LSTM vs baseline
├── proses_data.ipynb            # praproses data dan pelatihan CNN-LSTM
├── ANFIS_vs_CNN-LSTM_Jatim.ipynb# perbandingan, selang kepercayaan, uji silang
├── data.csv                     # data gabungan AWS + Himawari-9
├── X_full_seq2seq.npy, metadata_full_seq2seq.csv, scaler_jatim_final.pkl
├── model_cnn_lstm_adil.h5       # bobot CNN-LSTM
├── anfis_best.npz               # parameter ANFIS terbaik
├── evaluasi_anfis.json, evaluasi_cnn_lstm.json
└── jawa-timur-simplified-topo.json   # batas wilayah
```

## Menjalankan

Butuh Python 3.10+.

```bash
git clone https://github.com/<username>/prosada-nowcasting-jatim.git
cd prosada-nowcasting-jatim

python -m venv .venv
source .venv/bin/activate        
pip install -r requirements.txt

python main.py
```

Buka **http://localhost:8000**. Ganti port dengan variabel lingkungan `PORT`
(`PORT=8080 python main.py`; Windows CMD: `set PORT=8080 && python main.py`).
Beranda ada di `/` dan dashboard di `/dashboard.html`.

Peta dan cuaca terkini membutuhkan internet (tile peta dan Open-Meteo). Prediksi dan evaluasi berjalan offline.

## Endpoint API

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | status server |
| `GET /api/algorithms` | daftar algoritma dan ketersediaannya |
| `GET /api/meta` | tanggal tersedia dan daftar kabupaten/kota |
| `GET /api/times?date=YYYY-MM-DD` | jam yang tersedia pada tanggal tersebut |
| `GET /api/predict?date=YYYY-MM-DD&time=HH:MM&algo=anfis` | prediksi, data aktual, dan ringkasan |
| `GET /api/evaluation?algo=anfis` | hasil evaluasi model |
| `GET /api/geojson` | batas wilayah kabupaten/kota |
| `GET /api/weather?kab=Malang` | cuaca terkini (Open-Meteo, cache 5 menit) |

Dokumentasi interaktif tersedia di `/docs` (Swagger bawaan FastAPI).

## Melatih ulang

```bash
python train_anfis_best.py   
python cnn_eval.py           
```

Pelatihan CNN-LSTM dan praproses data ada di `proses_data.ipynb`; perbandingan lengkap beserta uji statistik
(bootstrap per blok stasiun-hari dan uji silang per blok hari) ada di `ANFIS_vs_CNN-LSTM_Jatim.ipynb`.

## Keterbatasan

- Data hanya satu bulan dan 10 stasiun yang saling berkorelasi, jadi hasil belum dapat digeneralisasi ke musim lain.
- Hujan lebat sangat jarang (~1% target), sehingga skornya tidak stabil.
- Kartu "Akurasi" di dasbor hanya menilai satu waktu (60 titik) dan dipengaruhi proporsi "tidak hujan"; gunakan
  tab **Evaluasi** (data uji) untuk menilai kualitas model.
- *Scaler* terindikasi dilatih pada seluruh data, bukan hanya data latih.
- `scaler_jatim_final.pkl` dibuat dengan scikit-learn 1.2.2; versi lain dapat menampilkan `InconsistentVersionWarning`.

## Sumber data

- Stasiun AWS: [isi sumber dan pemilik data]
- Citra satelit: Himawari-9 (JMA/BMKG) — [cantumkan sumber akses]
- Batas wilayah: [isi sumber]
- Cuaca pembanding: [Open-Meteo](https://open-meteo.com/)

## Tim

Kelompok 11 :
- Thea Bayu Revalina 
- Gatiari Dwi Panefi
- Anisa Khaynun Najwa
- Danisa Ariatna Putri
- Al Zahra Mayluna

## Lisensi

[Pilih lisensi, mis. MIT untuk kode. Periksa ketentuan penggunaan data AWS dan Himawari-9 sebelum membagikan data.]
