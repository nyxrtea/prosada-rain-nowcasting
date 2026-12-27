"""Hitung semua hasil PROSADA di muka dan simpan sebagai JSON statis di static/data/.

Jalankan SEKALI setiap data atau model berubah:
    python build_static.py
Setelah itu situs cukup berupa berkas statis (tanpa server Python) dan bisa dihosting di Vercel,
GitHub Pages, atau Netlify. Fungsi prediksi yang dipakai sama persis dengan main.py.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import main as M  # noqa: E402  (memuat data dan model; tidak menjalankan server)

OUT = BASE / "static" / "data"


def dump(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    t0, total = time.time(), 0
    R = M.R

    meta = M.api_meta()
    algos = M.api_algorithms()
    total += dump(OUT / "meta.json", meta)
    total += dump(OUT / "algorithms.json", algos)
    total += dump(OUT / "geojson.json", R.geojson)
    total += dump(OUT / "times.json", R.times_by_date)

    # evaluasi: ANFIS dari berkas, CNN-LSTM dari cache (dihitung ulang bila tanda tangannya berbeda)
    anfis_eval = json.loads((BASE / "evaluasi_anfis.json").read_text(encoding="utf-8"))
    total += dump(OUT / "evaluation_anfis.json", anfis_eval)
    cnn_eval = M._read_cnn_eval_cache() if R.status["cnn_lstm"]["available"] else None
    if R.status["cnn_lstm"]["available"] and cnn_eval is None:
        print("[build] cache evaluasi CNN-LSTM tidak cocok, menghitung ulang ...")
        cnn_eval = M._compute_cnn_eval()
    if cnn_eval is not None:
        total += dump(OUT / "evaluation_cnn_lstm.json", {k: v for k, v in cnn_eval.items() if not k.startswith("_")})

    # prediksi: satu berkas per algoritma per tanggal -> {"HH:MM": hasil}
    n_pred = 0
    for algo in M.ALGO_INFO:
        if not R.status[algo]["available"]:
            continue
        for date, times in sorted(R.times_by_date.items()):
            day = {}
            for hhmm in times:
                res = M.run_prediction(algo, M.pd.Timestamp(f"{date} {hhmm}"))
                if res is not None:
                    day[hhmm] = res
                    n_pred += 1
            total += dump(OUT / "predict" / algo / f"{date}.json", day)
        M._cache.clear()
        print(f"[build] {algo}: selesai")
    print(f"[build] {n_pred} prediksi, total {total / 1e6:.1f} MB (belum dikompres), {time.time() - t0:.0f} detik")


if __name__ == "__main__":
    main()
