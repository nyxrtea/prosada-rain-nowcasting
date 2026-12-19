from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import anfis as A
import anfis_sc as SC
import cnn_eval as CE
from cnn_lstm_numpy import CNNLSTMNumpy

# =============================================================================
# 1. KONFIGURASI
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIRS = [BASE_DIR, BASE_DIR / "data"]

TIMES_HIST = [-60, -50, -40, -30, -20, -10]
TIMES_FUTURE = [10, 20, 30, 40, 50, 60]
TIMES_ALL = TIMES_HIST + TIMES_FUTURE

# CNN-LSTM (model_cnn_lstm_adil.h5): label, baris latih/uji, dan ambang SAMA dengan ANFIS
# (kenaikan hujan per 10 menit; 80% awal latih, 20% akhir uji).
CNN_LIGHT_MM, CNN_HEAVY_MM = A.LIGHT_RAIN_MM, A.HEAVY_RAIN_MM
P_RAIN, P_HEAVY = CE.CNN_THRESHOLDS
CNN_MODEL_FILE = "model_cnn_lstm_adil.h5"

NAME_COLS = ["kabkot", "NAME_2", "KAB_KOTA", "kabupaten", "Name", "KABUPATEN"]

STATION_TO_KAB = {
    "Juanda": "Sidoarjo", "Banyuwangi": "Banyuwangi", "Batu": "Batu",
    "Bromo": "Lumajang", "Kalianget": "Sumenep", "Karangkates": "Malang",
    "Kediri": "Kediri", "Pasuruan": "Pasuruan", "Probolinggo": "Probolinggo",
    "Tuban": "Tuban",
}
KAB_COORDS = {
    "Sidoarjo": (-7.45, 112.72), "Banyuwangi": (-8.22, 114.37), "Batu": (-7.87, 112.52),
    "Probolinggo": (-7.75, 113.22), "Sumenep": (-7.02, 113.87), "Malang": (-7.98, 112.63),
    "Kediri": (-7.82, 112.02), "Pasuruan": (-7.65, 112.90), "Tuban": (-6.90, 112.05),
    "Lumajang": (-7.92, 112.96),
}
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

ALGO_INFO = {
    "cnn_lstm": {
        "id": "cnn_lstm", "name": "CNN-LSTM", "kind": "Deep learning",
        "desc": "Konvolusi 1D + LSTM + attention. Keluaran ordinal 3 kelas untuk 6 langkah.",
        "unit": "mm/10 mnt", "unit_note": "Kenaikan hujan per 10 menit (dari data akumulatif), sama dengan ANFIS.",
        "label_def": CE.LABEL_DEF,
    },
    "anfis": {
        "id": "anfis", "name": "ANFIS", "kind": "Neuro-fuzzy",
        "desc": "Aturan fuzzy JIKA-MAKA (Takagi-Sugeno) dari subtractive clustering, dengan variabel hasil "
                "seleksi fitur dan fungsi keanggotaan yang dilatih. Setiap prediksi bisa ditelusuri ke aturannya.",
        "unit": "mm/10 mnt", "unit_note": "Kenaikan hujan per 10 menit (dari data akumulatif).",
        "label_def": f"Kelas dari kenaikan hujan per 10 menit: tidak hujan < {A.LIGHT_RAIN_MM} mm, "
                     f"ringan {A.LIGHT_RAIN_MM}-{A.HEAVY_RAIN_MM} mm, lebat >= {A.HEAVY_RAIN_MM} mm.",
    },
}

# =============================================================================
# 2. LOAD RESOURCES
# =============================================================================
def find_file(*names: str):
    for name in names:
        for folder in DATA_DIRS:
            candidate = folder / name
            if candidate.exists():
                return candidate
    return None


def load_geo():
    candidates = [find_file("jawa-timur-simplified-topo.json"), find_file("kabupaten_jatim.geojson")]
    last_error = None
    try:
        import geopandas as gpd
    except Exception as exc:  # noqa: BLE001
        gpd = None
        last_error = exc

    out_geojson = None
    for path in candidates:
        if path is None:
            continue
        try:
            if gpd is not None:
                gdf = gpd.read_file(path)
                gdf = gdf.set_crs("EPSG:4326", allow_override=True) if gdf.crs is None else gdf.to_crs("EPSG:4326")
                geom_col = gdf.geometry.name
                name_col = next((c for c in NAME_COLS if c in gdf.columns), None) \
                    or next(c for c in gdf.columns if c != geom_col)
                out = gdf[[name_col, geom_col]].rename(columns={name_col: "name"})
                out["name"] = out["name"].astype(str)
                out_geojson = json.loads(out.to_json())
            elif path.suffix == ".geojson":                       # tanpa geopandas: GeoJSON biasa saja
                raw = json.loads(path.read_text(encoding="utf-8"))
                feats = []
                for f in raw["features"]:
                    props = f.get("properties", {})
                    key = next((c for c in NAME_COLS if c in props), None) or next(iter(props))
                    feats.append({"type": "Feature", "properties": {"name": str(props[key])}, "geometry": f["geometry"]})
                out_geojson = {"type": "FeatureCollection", "features": feats}
            else:
                last_error = "File TopoJSON membutuhkan geopandas (pip install geopandas)."
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if out_geojson is None:
        raise FileNotFoundError("File peta tidak ditemukan/terbaca (jawa-timur-simplified-topo.json "
                                f"atau kabupaten_jatim.geojson). Error terakhir: {last_error}")
    return out_geojson, {f["properties"]["name"] for f in out_geojson["features"]}


def load_resources() -> SimpleNamespace:
    x_path, meta_path = find_file("X_full_seq2seq.npy"), find_file("metadata_full_seq2seq.csv")
    missing = [n for n, p in [("X_full_seq2seq.npy", x_path), ("metadata_full_seq2seq.csv", meta_path)] if p is None]
    if missing:
        raise FileNotFoundError("File berikut tidak ditemukan: " + ", ".join(missing)
                                + ". Letakkan di folder yang sama dengan main.py atau di subfolder data/.")

    print("[PROSADA] Memuat data ...")
    X_full = np.load(x_path)
    df_meta = pd.read_csv(meta_path)
    df_meta["Tanggal"] = pd.to_datetime(df_meta["Tanggal"])
    if len(X_full) != len(df_meta):
        raise ValueError(f"Jumlah baris X ({len(X_full)}) tidak sama dengan metadata ({len(df_meta)}).")

    scaler = None
    sp = find_file("scaler_jatim_final.pkl")
    if sp is not None:
        try:
            scaler = joblib.load(sp)
        except Exception as exc:  # noqa: BLE001
            print(f"[PROSADA] Scaler tidak bisa dimuat ({exc}); memakai nilai mentah.")

    geojson, kab_names = load_geo()
    for kab in sorted(set(STATION_TO_KAB.values()) - kab_names):
        print(f"[PROSADA] PERINGATAN: '{kab}' tidak ada di file peta, stasiunnya tidak akan tampil.")

    lookup = dict(zip(zip(df_meta["Station_ID"], df_meta["Tanggal"]), df_meta.index))
    times_by_date: dict[str, list[str]] = {}
    for ts in df_meta["Tanggal"].drop_duplicates().sort_values():
        times_by_date.setdefault(ts.strftime("%Y-%m-%d"), []).append(ts.strftime("%H:%M"))

    R = SimpleNamespace(X_full=X_full, df_meta=df_meta, scaler=scaler, geojson=geojson, kab_names=kab_names,
                        lookup=lookup, times_by_date=times_by_date, cnn=None, anfis=None,
                        status={}, P=None, Z=None, inc=None, cnn_path=None)

    # ---- satuan fisik dan kenaikan hujan per 10 menit (dipakai kedua algoritma) ----
    try:
        R.P = A.to_physical(X_full, scaler)
        R.inc = A.build_station_increments(R.P, df_meta)
    except Exception as exc:  # noqa: BLE001
        print(f"[PROSADA] Gagal menyiapkan kenaikan hujan: {exc}")

    # ---- CNN-LSTM (NumPy, tanpa TensorFlow) ----
    mp = find_file(CNN_MODEL_FILE)
    if mp is None:
        R.status["cnn_lstm"] = {"available": False, "reason": f"File {CNN_MODEL_FILE} tidak ditemukan."}
    else:
        try:
            R.cnn = CNNLSTMNumpy(mp)
            R.cnn_path = mp
            R.status["cnn_lstm"] = {"available": True, "reason": None}
        except Exception as exc:  # noqa: BLE001
            R.status["cnn_lstm"] = {"available": False, "reason": f"Gagal memuat model: {exc}"}

    # ---- ANFIS ----
    ap = None
    for name in ("anfis_best.npz", "anfis_jatim.npz"):          # model terbaik didahulukan
        for folder in DATA_DIRS:
            if (folder / name).exists():
                ap = folder / name
                break
        if ap is not None:
            break
    if ap is None:
        R.status["anfis"] = {"available": False, "reason": "Model belum dilatih. Jalankan: python train_anfis_best.py"}
    else:
        try:
            if SC.is_sc_file(ap):
                R.anfis = SC.ANFISSC.load(ap)               # ANFIS subtractive clustering + seleksi fitur
                R.Z = R.anfis.transform(R.P)
            else:
                R.anfis = A.ANFIS.load(ap)                  # ANFIS grid lama
                R.Z = A.premise_features(R.P)
            print(f"[PROSADA] ANFIS dimuat dari {ap.name}")
            R.status["anfis"] = {"available": True, "reason": None}
        except Exception as exc:  # noqa: BLE001
            R.anfis = None
            R.status["anfis"] = {"available": False, "reason": f"Gagal memuat ANFIS: {exc}"}

    for k, v in R.status.items():
        print(f"[PROSADA] {ALGO_INFO[k]['name']:<9}: {'siap' if v['available'] else 'nonaktif - ' + v['reason']}")
    if not any(v["available"] for v in R.status.values()):
        raise RuntimeError("Tidak ada algoritma yang bisa dipakai. Sediakan model_cnn_lstm_adil.h5 "
                           "dan/atau jalankan `python train_anfis_best.py`.")
    print(f"[PROSADA] Siap. {len(df_meta)} baris metadata, {len(times_by_date)} tanggal.")
    return R


R = load_resources()


# =============================================================================
# 3. LOGIKA PREDIKSI
# =============================================================================
_predict_lock = threading.Lock()
_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()      # endpoint sinkron berjalan di threadpool; tanpa kunci, pop() saat iterasi bisa error


def num(value):
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else round(value, 3)


def skeys(d: dict) -> dict:
    return {str(k): v for k, v in d.items()}


def _assemble(batch, lv, h_inc, f_inc):
    """Susun prediksi/aktual per stasiun. lv: kelas prediksi (n, 6); h_inc/f_inc: kenaikan hujan teramati (n, 6)."""
    st = batch["Station_ID"].astype(str).values
    out = {}
    for i, st_id in enumerate(st):
        pred, actual, mm_pred, mm_actual = {}, {}, {}, {}
        for j, t in enumerate(TIMES_HIST):
            v = h_inc[i][j]
            lvl = -1 if np.isnan(v) else int(A.level_from_mm(v))
            pred[t] = actual[t] = lvl
            mm_pred[t] = mm_actual[t] = None if np.isnan(v) else float(v)
        for j, t in enumerate(TIMES_FUTURE):
            lvl = int(lv[i][j])
            pred[t], mm_pred[t] = lvl, A.APPROX_MM[lvl]
            v = f_inc[i][j]
            if np.isnan(v):
                actual[t], mm_actual[t] = -1, None
            else:
                actual[t], mm_actual[t] = int(A.level_from_mm(v)), float(v)
        out[st_id] = (pred, actual, mm_pred, mm_actual)
    return out


def _predict_cnn(batch):
    X_batch = R.X_full[batch.index.tolist()]
    with _predict_lock:
        probs = R.cnn.predict(X_batch)
    lv = CE.decode(probs, (P_RAIN, P_HEAVY))
    st, tm = batch["Station_ID"].astype(str).values, batch["Tanggal"].values
    return _assemble(batch, lv, A.lookup_increments(R.inc, st, tm, TIMES_HIST), A.lookup_increments(R.inc, st, tm, TIMES_FUTURE))


def _predict_anfis(batch):
    Z = R.Z[batch.index.values]
    lv = R.anfis.decode(R.anfis.predict_proba(Z))
    st, tm = batch["Station_ID"].astype(str).values, batch["Tanggal"].values
    return _assemble(batch, lv, A.lookup_increments(R.inc, st, tm, TIMES_HIST), A.lookup_increments(R.inc, st, tm, TIMES_FUTURE))


def run_prediction(algo: str, target: pd.Timestamp):
    key = f"{algo}|{target:%Y-%m-%d %H:%M}"
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    batch = R.df_meta[R.df_meta["Tanggal"] == target]
    if batch.empty:
        return None
    rows = _predict_cnn(batch) if algo == "cnn_lstm" else _predict_anfis(batch)

    stations, y_true, y_pred = {}, [], []
    for st_id, (pred, actual, mm_pred, mm_actual) in rows.items():
        kab = STATION_TO_KAB.get(st_id)
        if not kab or kab not in R.kab_names:
            continue
        for t in TIMES_FUTURE:
            if actual[t] >= 0:
                y_true.append(actual[t])
                y_pred.append(pred[t])
        stations[kab] = {"station": st_id, "pred": skeys(pred), "actual": skeys(actual),
                         "mm_pred": skeys({t: num(v) for t, v in mm_pred.items()}),
                         "mm_actual": skeys({t: num(v) for t, v in mm_actual.items()})}

    info = ALGO_INFO[algo]
    result = {
        "algo": algo, "algo_name": info["name"], "unit": info["unit"],
        "target": f"{target:%Y-%m-%d %H:%M}", "date": f"{target:%Y-%m-%d}", "time": f"{target:%H:%M}",
        "times": TIMES_ALL,
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else None,
        "evaluated": len(y_true), "stations": stations,
    }
    with _cache_lock:
        if len(_cache) >= 300:
            _cache.pop(next(iter(_cache)))
        _cache[key] = result
    return result


# =============================================================================
# 4. EVALUASI 10 STASIUN
# =============================================================================
_eval_state = {"cnn_lstm": {"status": "idle", "error": None}}
_eval_lock = threading.Lock()


def _compute_cnn_eval() -> dict:
    """Evaluasi CNN-LSTM dengan perlakuan sama seperti ANFIS (label kenaikan 10 menit, uji 20% terakhir + seluruh data)."""
    return CE.compute(R.X_full, R.df_meta, R.scaler, R.cnn.predict)


def _read_cnn_eval_cache():
    """Kembalikan evaluasi CNN-LSTM dari berkas cache bila tanda tangannya masih cocok, selain itu None."""
    cache = BASE_DIR / "evaluasi_cnn_lstm.json"
    if not cache.exists():
        return None
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        return data if data.get("_sig") == CE.model_signature(R.X_full, R.cnn_path) else None
    except Exception:  # noqa: BLE001
        return None


def _eval_worker():
    try:
        cache = BASE_DIR / "evaluasi_cnn_lstm.json"
        sig = CE.model_signature(R.X_full, R.cnn_path)      # berubah bila model diganti -> cache dihitung ulang
        if cache.exists():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                if data.get("_sig") == sig:
                    _eval_state["cnn_lstm"] = {"status": "done", "error": None, "data": data}
                    return
            except Exception:  # noqa: BLE001
                pass
        data = _compute_cnn_eval()
        data["_sig"] = sig
        try:
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        _eval_state["cnn_lstm"] = {"status": "done", "error": None, "data": data}
    except Exception as exc:  # noqa: BLE001
        _eval_state["cnn_lstm"] = {"status": "error", "error": str(exc)}


# =============================================================================
# 5. API
# =============================================================================
app = FastAPI(title="PROSADA - Prediksi Curah Hujan Jawa Timur")


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    """Berkas tampilan (html/css/js buatan sendiri) selalu diambil ulang agar perubahan langsung terlihat."""
    response = await call_next(request)
    p = request.url.path
    if not p.startswith("/api/") and not p.startswith("/vendor/") and (p == "/" or p.endswith((".html", ".css", ".js"))):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def api_health():
    return {"status": "ok"}


@app.get("/api/algorithms")
def api_algorithms():
    items = []
    for k, info in ALGO_INFO.items():
        items.append({**info, **R.status[k]})
    default = next((i["id"] for i in items if i["available"]), None)
    return {"algorithms": items, "default": default}


@app.get("/api/meta")
def api_meta():
    dates = sorted(R.times_by_date.keys())
    kabs = sorted({kab for kab in STATION_TO_KAB.values() if kab in R.kab_names})
    return {"dates": dates, "min_date": dates[0] if dates else None, "max_date": dates[-1] if dates else None,
            "kabs": kabs, "times": TIMES_ALL}


@app.get("/api/times")
def api_times(date: str = Query(...)):
    return {"date": date, "times": R.times_by_date.get(date, [])}


@app.get("/api/geojson")
def api_geojson():
    return JSONResponse(R.geojson)


def _check_algo(algo: str):
    if algo not in ALGO_INFO:
        raise HTTPException(status_code=400, detail=f"Algoritma '{algo}' tidak dikenal.")
    st = R.status[algo]
    if not st["available"]:
        raise HTTPException(status_code=503, detail=f"{ALGO_INFO[algo]['name']} belum tersedia: {st['reason']}")


@app.get("/api/predict")
def api_predict(date: str = Query(...), time: str = Query(...), algo: str = Query("anfis")):
    _check_algo(algo)
    try:
        target = pd.Timestamp(f"{date} {time}")
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Format tanggal/jam tidak valid.")
    result = run_prediction(algo, target)
    if result is None:
        raise HTTPException(status_code=404, detail="Tidak ada data untuk waktu yang dipilih.")
    return result


@app.get("/api/evaluation")
def api_evaluation(algo: str = Query("anfis")):
    _check_algo(algo)
    if algo == "anfis":
        p = find_file("evaluasi_anfis.json")
        if p is None:
            raise HTTPException(status_code=404, detail="evaluasi_anfis.json belum ada. Jalankan: python train_anfis_best.py")
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
    with _eval_lock:
        state = _eval_state["cnn_lstm"]
        if state["status"] == "idle":
            cached = _read_cnn_eval_cache()
            if cached is not None:
                _eval_state["cnn_lstm"] = state = {"status": "done", "error": None, "data": cached}
            else:
                _eval_state["cnn_lstm"] = state = {"status": "computing", "error": None}
                threading.Thread(target=_eval_worker, daemon=True).start()
    if state["status"] == "error":
        _eval_state["cnn_lstm"] = {"status": "idle", "error": None}
        raise HTTPException(status_code=500, detail=f"Evaluasi CNN-LSTM gagal: {state['error']}")
    if state["status"] == "computing":
        return JSONResponse({"status": "computing"}, status_code=202)
    data = {k: v for k, v in state["data"].items() if not k.startswith("_")}
    return JSONResponse(data)


_weather_cache: dict[str, tuple[float, dict]] = {}
WEATHER_TTL_S = 300


@app.get("/api/weather")
def api_weather(kab: str = Query(...)):
    if kab not in KAB_COORDS:
        raise HTTPException(status_code=404, detail=f"Koordinat untuk '{kab}' tidak tersedia.")
    hit = _weather_cache.get(kab)
    if hit and time.time() - hit[0] < WEATHER_TTL_S:
        return hit[1]
    lat, lon = KAB_COORDS[kab]
    params = {"latitude": lat, "longitude": lon,
              "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
              "hourly": "precipitation,temperature_2m,relative_humidity_2m", "forecast_hours": 12,
              "timezone": "Asia/Jakarta", "wind_speed_unit": "kmh"}
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Gagal mengambil data dari Open-Meteo. Coba lagi nanti.")
    cur, hourly = data.get("current") or {}, data.get("hourly") or {}
    payload = {"kab": kab, "updated": cur.get("time"),
            "current": {"temperature": cur.get("temperature_2m"), "humidity": cur.get("relative_humidity_2m"),
                        "precipitation": cur.get("precipitation"), "wind": cur.get("wind_speed_10m"),
                        "code": cur.get("weather_code")},
            "hourly": {"time": hourly.get("time", []), "precipitation": hourly.get("precipitation", []),
                       "temperature": hourly.get("temperature_2m", []),
                       "humidity": hourly.get("relative_humidity_2m", [])}}
    _weather_cache[kab] = (time.time(), payload)
    return payload


# Frontend statis (dipasang paling akhir agar tidak menimpa rute /api)
if not STATIC_DIR.exists():
    raise FileNotFoundError(f"Folder frontend tidak ditemukan: {STATIC_DIR}")
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"[PROSADA] Buka http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)