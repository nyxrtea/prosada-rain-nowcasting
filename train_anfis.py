from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # agar anfis.py dll. ditemukan walau dijalankan lewat %run

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import anfis as A

BASE = Path(__file__).resolve().parent
DIRS = [BASE, BASE / "data", Path.cwd()]
GAP = 12                     # langkah jeda antar bagian (6 input + 6 target)
FRAC_TRAIN, FRAC_VAL = 0.64, 0.16
HEAVY_WEIGHT = 10.0          # bobot sampel yang mengandung hujan lebat (sama dengan CNN-LSTM)
LABEL_DEF = (f"Kelas dari kenaikan hujan per 10 menit: tidak hujan < {A.LIGHT_RAIN_MM} mm, "
             f"ringan {A.LIGHT_RAIN_MM}-{A.HEAVY_RAIN_MM} mm, lebat >= {A.HEAVY_RAIN_MM} mm.")


def find(name):
    for d in DIRS:
        if (d / name).exists():
            return d / name
    return None


def load_data():
    xp, mp, sp = find("X_full_seq2seq.npy"), find("metadata_full_seq2seq.csv"), find("scaler_jatim_final.pkl")
    miss = [n for n, p in [("X_full_seq2seq.npy", xp), ("metadata_full_seq2seq.csv", mp)] if p is None]
    if miss:
        raise FileNotFoundError("File tidak ditemukan: " + ", ".join(miss) + f" (dicari di {[str(d) for d in DIRS]})")
    X = np.load(xp)
    meta = pd.read_csv(mp)
    meta["Tanggal"] = pd.to_datetime(meta["Tanggal"])
    if len(X) != len(meta):
        raise ValueError(f"Baris X ({len(X)}) tidak sama dengan metadata ({len(meta)}).")
    scaler = joblib.load(sp) if sp is not None else None
    if scaler is None:
        print("PERINGATAN: scaler tidak ada; X dianggap sudah dalam satuan fisik.")
    return X, meta, scaler


def prepare(X, meta, scaler):
    P = A.to_physical(X, scaler)
    Z = A.premise_features(P)
    inc = A.build_station_increments(P, meta)
    mm = A.lookup_increments(inc, meta["Station_ID"], meta["Tanggal"], A.TIMES_FUTURE)
    last_inc = A.rain_increments(P[:, :, A.IDX["rain_10min"]])[:, -1]
    bad_in = ~np.isfinite(Z).all(axis=1) | (P[:, :, A.IDX["rain_10min"]] > A.MAX_CUM_MM).any(axis=1) \
        | (P[:, :, A.IDX["rain_10min"]] < 0).any(axis=1)
    valid = ~bad_in & np.isfinite(mm).all(axis=1)
    y_cls = np.full(mm.shape, -1, dtype=int)
    y_cls[valid] = A.level_from_mm(mm[valid])
    Y = np.stack([(mm >= A.LIGHT_RAIN_MM), (mm >= A.HEAVY_RAIN_MM)], axis=-1).reshape(len(mm), -1).astype(float)
    persist = np.repeat(A.level_from_mm(last_inc)[:, None], A.N_HORIZON, axis=1)   # baseline: hujan terakhir diulang
    return Z, Y, y_cls, valid, persist


def temporal_split(meta, valid):
    """Kembalikan array 'bagian' per baris: 0=latih 1=validasi 2=uji -1=dibuang (jeda/tidak valid)."""
    part = np.full(len(meta), -1, dtype=int)
    for st, g in meta.groupby(meta["Station_ID"].astype(str)):
        idx = g.sort_values("Tanggal").index.values
        n = len(idx)
        a, b = int(n * FRAC_TRAIN), int(n * (FRAC_TRAIN + FRAC_VAL))
        part[idx[:max(a - GAP, 0)]] = 0
        part[idx[a:max(b - GAP, a)]] = 1
        part[idx[b:]] = 2
    part[~valid] = -1
    return part


def weights(y_cls):
    return np.where((y_cls >= 2).any(axis=1), HEAVY_WEIGHT, 1.0)


def fit_model(Z, Y, y_cls, part, epochs, ridge, verbose=True):
    tr, va = part == 0, part == 1
    m = A.ANFIS(ridge=ridge)
    m.fit(Z[tr], Y[tr], weights(y_cls[tr]), Z_val=Z[va], Y_val=Y[va], w_val=weights(y_cls[va]),
          epochs=epochs, verbose=verbose)
    m.tune_thresholds(Z[va], y_cls[va])
    return m


def block(model, Z, y_cls, persist, rows):
    if rows.sum() == 0:
        return {"model": {"n": 0}, "persistence": {"n": 0}}
    pred = model.predict_class(Z[rows])
    return {"model": A.metrics_block(y_cls[rows], pred),
            "persistence": A.metrics_block(y_cls[rows], persist[rows]),
            "horizon": A.horizon_metrics(y_cls[rows], pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--loso", action="store_true", help="uji leave-one-station-out")
    args = ap.parse_args()

    t0 = time.time()
    print("=== PELATIHAN ANFIS - PROSADA ===")
    X, meta, scaler = load_data()
    Z, Y, y_cls, valid, persist = prepare(X, meta, scaler)
    part = temporal_split(meta, valid)
    stations = sorted(meta["Station_ID"].astype(str).unique())
    sid = meta["Station_ID"].astype(str).values
    print(f"Sekuens: {len(X)} | valid: {int(valid.sum())} | stasiun: {len(stations)}")
    print(f"Latih: {int((part == 0).sum())} | validasi: {int((part == 1).sum())} | uji: {int((part == 2).sum())}")
    if (part == 0).sum() < 500:
        raise ValueError("Data latih kurang dari 500 baris; periksa metadata/label.")

    model = fit_model(Z, Y, y_cls, part, args.epochs, args.ridge)
    model.meta.update({"n_train": int((part == 0).sum()), "ridge": args.ridge, "features": A.FEATURES,
                       "label_def": LABEL_DEF, "light_mm": A.LIGHT_RAIN_MM, "heavy_mm": A.HEAVY_RAIN_MM})
    model.save(BASE / "anfis_jatim.npz")
    print(f"Ambang probabilitas (hujan, lebat) hasil validasi: {np.round(model.thresholds, 2)}")

    ev = {
        "algo": "anfis", "label_def": LABEL_DEF,
        "split": "Kronologis per stasiun: 64% latih, 16% validasi, 20% uji (jeda 12 langkah).",
        "thresholds": [float(t) for t in model.thresholds],
        "overall": {"test": block(model, Z, y_cls, persist, part == 2),
                    "all": block(model, Z, y_cls, persist, valid)},
        "stations": {},
        "history": model.history,
        "rules": model.rule_text(10),
        "membership": model.membership_curves(),
        "n_rules": A.N_RULES,
    }
    print("\nStasiun       n_uji   Akurasi  CSI-hujan  POD    FAR    CSI-lebat | CSI-hujan baseline")
    for st in stations:
        rows_t = (sid == st) & (part == 2)
        rows_a = (sid == st) & valid
        b = {"test": block(model, Z, y_cls, persist, rows_t), "all": block(model, Z, y_cls, persist, rows_a)}
        ev["stations"][st] = b
        m = b["test"]["model"]
        if m.get("n"):
            f = lambda v: "  -  " if v is None else f"{v:5.2f}"  # noqa: E731
            print(f"{st:<12} {m['n'] // 6:6d}   {m['accuracy']:6.3f}   {f(m['wet']['csi'])}     "
                  f"{f(m['wet']['pod'])}  {f(m['wet']['far'])}  {f(m['heavy']['csi'])}     | "
                  f"{f(b['test']['persistence']['wet']['csi'])}")

    if args.loso:
        print("\n=== Leave-one-station-out (uji generalisasi ke stasiun yang belum pernah dilihat) ===")
        ev["loso"] = {}
        for st in stations:
            hold = (sid == st) & valid
            p2 = part.copy()
            p2[sid == st] = -1                      # buang stasiun ini dari latih/validasi
            m = fit_model(Z, Y, y_cls, p2, max(args.epochs // 2, 8), args.ridge, verbose=False)
            r = block(m, Z, y_cls, persist, hold)
            ev["loso"][st] = r
            mm = r["model"]
            if mm.get("n"):
                c = mm["wet"]["csi"]
                print(f"  {st:<12} akurasi={mm['accuracy']:.3f}  CSI-hujan={'-' if c is None else f'{c:.2f}'}")

    (BASE / "evaluasi_anfis.json").write_text(json.dumps(ev, ensure_ascii=False))
    print(f"\nModel : {BASE / 'anfis_jatim.npz'}\nEvaluasi: {BASE / 'evaluasi_anfis.json'}")
    print(f"Selesai dalam {time.time() - t0:.0f} detik.")


if __name__ == "__main__":
    main()
