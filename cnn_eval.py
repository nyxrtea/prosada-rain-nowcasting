
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import anfis as A            # noqa: E402
import anfis_sc as SC        # noqa: E402
import train_anfis as T      # noqa: E402

# Ambang peluang CNN-LSTM (hujan, lebat): dipilih pada data validasi dengan cara yang sama seperti ANFIS
# (memaksimalkan CSI). Nilai berasal dari notebook ANFIS_vs_CNN-LSTM_Jatim.ipynb.
CNN_THRESHOLDS = (0.35, 0.45)
LABEL_DEF = (f"Kelas dari kenaikan hujan per 10 menit: tidak hujan < {A.LIGHT_RAIN_MM} mm, "
             f"ringan {A.LIGHT_RAIN_MM}-{A.HEAVY_RAIN_MM} mm, lebat >= {A.HEAVY_RAIN_MM} mm.")


def decode(proba, thr=CNN_THRESHOLDS):
    return (proba[:, :, 0] > thr[0]).astype(int) + (proba[:, :, 1] > thr[1]).astype(int)


def compute(X_full, df_meta, scaler, predict_fn, thr=CNN_THRESHOLDS) -> dict:
    """predict_fn: X (N,6,9) -> peluang (N,6,2)."""
    Z0, Y, y_cls, valid, persist = T.prepare(X_full, df_meta, scaler)
    P = A.to_physical(X_full, scaler)
    valid = valid & np.isfinite(SC.candidate_matrix(P)).all(axis=1)       # baris valid sama dengan ANFIS
    y_cls = np.where(valid[:, None], y_cls, -1)
    part = T.temporal_split(df_meta, valid)
    te = part == 2
    sid = df_meta["Station_ID"].astype(str).values

    probs = np.concatenate([predict_fn(X_full[s:s + 4096]) for s in range(0, len(X_full), 4096)])
    pred = decode(probs, thr)

    def blk(rows):
        if rows.sum() == 0:
            return {"model": {"n": 0}, "persistence": {"n": 0}}
        return {"model": A.metrics_block(y_cls[rows], pred[rows]),
                "persistence": A.metrics_block(y_cls[rows], persist[rows]),
                "horizon": A.horizon_metrics(y_cls[rows], pred[rows])}

    return {
        "algo": "cnn_lstm", "label_def": LABEL_DEF,
        "split": "Kronologis per stasiun: 80% awal untuk latih (termasuk validasi), 20% terakhir untuk uji (jeda 12 langkah), "
                 "sama dengan ANFIS. 'Data uji' = penilaian jujur; 'Seluruh data' memuat data yang sudah dilihat saat latihan.",
        "thresholds": [float(thr[0]), float(thr[1])],
        "overall": {"test": blk(te), "all": blk(valid)},
        "stations": {s: {"test": blk((sid == s) & te), "all": blk((sid == s) & valid)} for s in sorted(set(sid))},
    }


def model_signature(X_full, model_path) -> list:
    p = Path(model_path)
    return [int(len(X_full)), int(X_full.shape[-1]), int(p.stat().st_size) if p.exists() else 0]


if __name__ == "__main__":
    import joblib
    import pandas as pd
    from cnn_lstm_numpy import CNNLSTMNumpy
    X, meta, scaler = T.load_data()
    mp = BASE / "model_cnn_lstm_adil.h5"
    net = CNNLSTMNumpy(mp)
    ev = compute(X, meta, scaler, net.predict)
    ev["_sig"] = model_signature(X, mp)
    (BASE / "evaluasi_cnn_lstm.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    m = ev["overall"]["test"]["model"]
    print(f"evaluasi_cnn_lstm.json ditulis | uji n={m['n']} akurasi={m['accuracy']:.4f} CSI hujan={m['wet']['hits'] / (m['wet']['hits'] + m['wet']['misses'] + m['wet']['false_alarms']):.4f}")
