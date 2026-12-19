from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # agar anfis.py dll. ditemukan walau dijalankan lewat %run

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import anfis as A
import anfis_sc as S
import bandingkan_model as BM
import train_anfis as T

BASE = Path(__file__).resolve().parent
RADII = [0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5]
MIN_VARS, MAX_VARS, MIN_SAT = 5, 6, 2
GAIN_TOL = 0.002


# =============================================================================
# 1. SKOR UJI SILANG UNTUK SELEKSI (ROC-AUC, tidak bergantung ambang)
# =============================================================================
def blocked_folds(day, rows, k):
    days = np.array(sorted(set(day[rows])))
    blocks = np.array_split(days, k)
    return [rows & np.isin(day, b) for b in blocks]


def cv_score(C, Y, y_cls, rows, day, cols, ra, k=3):
    """Rata-rata (AUC hujan, AUC lebat) pada lipatan blok-hari; model = klastering + Least Squares."""
    names = [S.CAND_NAMES[i] for i in cols]
    scores, n_rules = [], []
    for te in blocked_folds(day, rows, k):
        tr = rows & ~te
        m = S.ANFISSC(names, ra=ra)
        try:
            m.fit(C[tr][:, cols], Y[tr], T.weights(y_cls[tr]), epochs=1, verbose=False, cluster_points=1500)
        except ValueError:
            return -1.0, 0
        p = m.predict_proba(C[te][:, cols])
        a = [BM.auc_of(y_cls[te] >= 1, p[:, :, 0]), BM.auc_of(y_cls[te] >= 2, p[:, :, 1])]
        a = [v for v in a if v is not None]
        scores.append(float(np.mean(a)) if a else 0.5)
        n_rules.append(m.n_rules)
    return float(np.mean(scores)), float(np.mean(n_rules))


def forward_selection(C, Y, y_cls, rows, day, ra=0.25, verbose=True):
    groups = [c["group"] for c in S.CANDIDATES]
    chosen, trace = [], []
    best_score = 0.0
    while len(chosen) < MAX_VARS:
        k = len(chosen)
        n_sat = sum(groups[i] == "satelit" for i in chosen)
        slots_left = MIN_VARS - k
        pool = [i for i in range(C.shape[1]) if i not in chosen]
        if MIN_SAT - n_sat >= slots_left > 0:
            pool = [i for i in pool if groups[i] == "satelit"]          # jamin minimal 2 variabel satelit
        results = [(cv_score(C, Y, y_cls, rows, day, chosen + [i], ra)[0], i) for i in pool]
        score, pick = max(results)
        if k >= MIN_VARS and score < best_score + GAIN_TOL:
            break
        chosen.append(pick)
        best_score = max(best_score, score)
        trace.append({"langkah": k + 1, "tambah": S.CAND_NAMES[pick], "grup": groups[pick], "auc": round(score, 4)})
        if verbose:
            print(f"   +{S.CAND_NAMES[pick]:<12} ({groups[pick]:<7}) AUC uji silang = {score:.4f}")
    return chosen, trace


def choose_radius(C, Y, y_cls, rows, day, cols, verbose=True):
    res = []
    for ra in RADII:
        sc, nr = cv_score(C, Y, y_cls, rows, day, cols, ra)
        res.append({"radius": ra, "aturan": round(nr, 1), "auc": round(sc, 4)})
        if verbose:
            print(f"   radius {ra:<5} aturan ~{nr:5.1f}  AUC uji silang = {sc:.4f}")
    top = max(r["auc"] for r in res)
    ok = [r for r in res if r["auc"] >= top - 0.003 and r["aturan"] >= 3]      # setara -> pilih paling sederhana
    pick = min(ok or res, key=lambda r: (r["aturan"], -r["auc"]))
    return pick["radius"], res


# =============================================================================
# 2. PROGRAM UTAMA
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epochs-cnn", type=int, default=30)
    ap.add_argument("--compare-cnn", action="store_true", help="latih CNN-LSTM pada sampel yang sama & bandingkan")
    ap.add_argument("--no-cv", action="store_true", help="lewati uji silang akhir")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    line = "=" * 78

    print("=== ANFIS TERBAIK - PROSADA ===")
    X, meta, scaler = T.load_data()
    Z0, Y, y_cls, valid, persist = T.prepare(X, meta, scaler)
    P = A.to_physical(X, scaler)
    C = S.candidate_matrix(P)
    valid &= np.isfinite(C).all(axis=1)
    y_cls = np.where(valid[:, None], y_cls, -1)
    part = T.temporal_split(meta, valid)
    tr, va, te = part == 0, part == 1, part == 2
    pool = tr | va
    day = pd.to_datetime(meta["Tanggal"]).dt.normalize().values
    sid = meta["Station_ID"].astype(str).values
    print(f"Sekuens valid {int(valid.sum())} | latih {int(tr.sum())} | validasi {int(va.sum())} | uji {int(te.sum())}")
    print(f"Sampel akhir untuk melatih (latih+validasi) = {int(pool.sum())} baris "
          f"({pool.sum() / valid.sum() * 100:.0f}% data, sama dengan CNN-LSTM)")

    # ---- 1. seleksi fitur ----
    print(f"\n{line}\n1. SELEKSI FITUR (forward selection, AUC uji silang per blok hari, {len(S.CAND_NAMES)} kandidat)\n{line}")
    chosen, trace = forward_selection(C, Y, y_cls, pool, day)
    names = [S.CAND_NAMES[i] for i in chosen]
    print("Variabel terpilih: " + ", ".join(names))

    # ---- 2. radius ----
    print(f"\n{line}\n2. RADIUS SUBTRACTIVE CLUSTERING (menentukan jumlah aturan)\n{line}")
    ra, rad_res = choose_radius(C, Y, y_cls, pool, day, chosen)
    print(f"Radius terpilih: {ra}")

    Zs = C[:, chosen]

    # ---- 3. fase 1: epoch & ambang ----
    print(f"\n{line}\n3. FASE 1 - latih 64%, validasi 16% (menentukan epoch dan ambang)\n{line}")
    m1 = S.ANFISSC(names, ra=ra)
    m1.fit(Zs[tr], Y[tr], T.weights(y_cls[tr]), Zs[va], Y[va], T.weights(y_cls[va]), epochs=args.epochs)
    best_ep = m1.meta["best_epoch"]
    a_pva = m1.predict_proba(Zs[va])
    thr = BM.tune_thresholds(a_pva, y_cls[va])
    print(f"Aturan: {m1.n_rules} | epoch terbaik: {best_ep} | ambang (hujan, lebat): {np.round(thr, 2)}")

    # ---- 4. fase 2: refit pada 80% ----
    print(f"\n{line}\n4. FASE 2 - REFIT pada {int(pool.sum())} baris (latih+validasi)\n{line}")
    model = copy.deepcopy(m1)                       # struktur aturan & fungsi keanggotaan dari fase 1
    model.refit_consequents(Zs[pool], Y[pool], T.weights(y_cls[pool]))
    model.thresholds = thr
    model.meta.update({"n_train": int(pool.sum()), "ra": ra, "features": names, "best_epoch": best_ep,
                       "label_def": T.LABEL_DEF, "light_mm": A.LIGHT_RAIN_MM, "heavy_mm": A.HEAVY_RAIN_MM})
    model.save(BASE / "anfis_best.npz")
    print(f"Aturan: {model.n_rules}. Model: {BASE / 'anfis_best.npz'}")

    # ---- 5. evaluasi ----
    a_pte = model.predict_proba(Zs[te])
    a_pred = BM.decode(a_pte, thr)
    preds = {"ANFIS terbaik": a_pred, "Baseline (ulangi hujan terakhir)": persist[te]}
    probs_te = {"ANFIS terbaik": a_pte}
    probs_va = {"ANFIS terbaik": a_pva}

    if args.compare_cnn:
        print(f"\n{line}\nCNN-LSTM pada sampel yang sama: fase 1 (64%/16%) lalu refit 80%\n{line}")
        c1 = BM.train_cnn_lstm(X, Y, y_cls, part, args.epochs_cnn, save=False, verbose=0)
        c_pva = c1.predict(X[va], verbose=0)
        c_thr = BM.tune_thresholds(c_pva, y_cls[va])
        cnn = BM.train_cnn_lstm(X, Y, y_cls, part, c1._best_epoch, save=True, verbose=0, refit=True)
        c_pte = cnn.predict(X[te], verbose=0)
        preds = {"ANFIS terbaik": a_pred, "CNN-LSTM": BM.decode(c_pte, c_thr),
                 "Baseline (ulangi hujan terakhir)": persist[te]}
        probs_te["CNN-LSTM"], probs_va["CNN-LSTM"] = c_pte, c_pva
        print(f"CNN-LSTM: epoch terbaik {c1._best_epoch}, ambang {np.round(c_thr, 2)}")

    yt = y_cls[te]
    print(f"\n{line}\nA. METRIK METEOROLOGI - DATA UJI, 10 STASIUN\n{line}")
    dfa = pd.concat([BM.meteo_table(yt.ravel(), p.ravel(), n) for n, p in preds.items()], ignore_index=True)
    print(dfa.to_string(index=False))
    print("\nAkurasi 3 kelas: " + " | ".join(f"{n}: {np.mean(p == yt) * 100:.1f}%" for n, p in preds.items()))
    dfa.to_csv(BASE / "anfis_best_metrik.csv", index=False)

    ht = BM.horizon_table(yt, preds)
    print(f"\n{line}\nB. PER JARAK WAKTU\n{line}")
    for col in ("CSI hujan", "CSI lebat"):
        print(f"\n{col}:")
        print(ht.pivot(index="Model", columns="Jarak", values=col)[BM.H_NAMES].to_string())
    ht.to_csv(BASE / "anfis_best_per_jarak.csv", index=False)

    print("\nROC-AUC:")
    print(pd.DataFrame([{"Model": n, "AUC hujan": BM.auc_of(yt.ravel() >= 1, p[:, :, 0]),
                         "AUC lebat": BM.auc_of(yt.ravel() >= 2, p[:, :, 1])} for n, p in probs_te.items()]).to_string(index=False))

    s60 = {n: (p[:, :, 0].max(axis=1), p[:, :, 1].max(axis=1)) for n, p in probs_te.items()}
    v60 = {n: (p[:, :, 0].max(axis=1), p[:, :, 1].max(axis=1)) for n, p in probs_va.items()}
    print(f"\n{line}\nC. 'AKAN ADA HUJAN DALAM 60 MENIT?'\n{line}")
    print(BM.report_60(yt, s60, persist[te][:, 0], v60, y_cls[va]).to_string(index=False))
    print(f"\n{line}\nC2. AWAL HUJAN (saat ini kering)\n{line}")
    print(BM.report_onset(yt, persist[te], {n: v[0] for n, v in s60.items()},
                          y_cls[va], persist[va], {n: v[0] for n, v in v60.items()}).to_string(index=False))

    rows = []
    for st in sorted(set(sid)):
        m = sid[te] == st
        if m.sum() == 0:
            continue
        r = {"Stasiun": st, "Sampel": int(m.sum())}
        for n, p in preds.items():
            short = "Baseline" if n.startswith("Baseline") else n
            r[f"CSI hujan {short}"] = BM.csi_of(yt[m] >= 1, p[m] >= 1)
            r[f"CSI lebat {short}"] = BM.csi_of(yt[m] >= 2, p[m] >= 2)
        rows.append(r)
    print(f"\n{line}\nD. CSI PER STASIUN (data uji)\n{line}")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- 6. uji silang akhir ----
    cv_info = None
    if not args.no_cv:
        print(f"\n{line}\nE. UJI SILANG {args.folds} BLOK HARI (variabel & radius tetap; semua baris out-of-fold)\n{line}")
        folds = blocked_folds(day, valid, args.folds)
        oof = np.full(y_cls.shape, -1)
        per = []
        rng = np.random.default_rng(0)
        for f, tef in enumerate(folds):
            trn = valid & ~tef
            days = np.array(sorted(set(day[trn])))
            vdays = rng.choice(days, size=max(int(len(days) * 0.2), 1), replace=False)
            isv = np.isin(day, vdays)
            trf, vaf = trn & ~isv, trn & isv
            mf = S.ANFISSC(names, ra=ra)
            mf.fit(Zs[trf], Y[trf], T.weights(y_cls[trf]), Zs[vaf], Y[vaf], T.weights(y_cls[vaf]),
                   epochs=args.epochs, verbose=False)
            th = BM.tune_thresholds(mf.predict_proba(Zs[vaf]), y_cls[vaf])
            oof[tef] = BM.decode(mf.predict_proba(Zs[tef]), th)
            per.append({"Lipatan": f + 1, "Sampel": int(tef.sum()),
                        "CSI hujan ANFIS": BM.csi_of(y_cls[tef] >= 1, oof[tef] >= 1),
                        "CSI hujan Baseline": BM.csi_of(y_cls[tef] >= 1, persist[tef] >= 1),
                        "CSI lebat ANFIS": BM.csi_of(y_cls[tef] >= 2, oof[tef] >= 2),
                        "CSI lebat Baseline": BM.csi_of(y_cls[tef] >= 2, persist[tef] >= 2)})
        ok = valid
        dcv = pd.concat([BM.meteo_table(y_cls[ok].ravel(), oof[ok].ravel(), "ANFIS terbaik"),
                         BM.meteo_table(y_cls[ok].ravel(), persist[ok].ravel(), "Baseline (ulangi hujan terakhir)")],
                        ignore_index=True)
        print(dcv.to_string(index=False))
        dp = pd.DataFrame(per)
        print("\nPer lipatan:")
        print(dp.to_string(index=False))
        for c in [c for c in dp.columns if c.startswith("CSI")]:
            print(f"  {c}: rata-rata {dp[c].mean():.3f}  simpangan baku {dp[c].std():.3f}")
        print(f"  Lipatan di mana ANFIS > baseline (CSI hujan): {int((dp['CSI hujan ANFIS'] > dp['CSI hujan Baseline']).sum())} dari {len(dp)}")
        dcv.to_csv(BASE / "anfis_best_cv.csv", index=False)
        cv_info = dp.to_dict("records")

    # ---- 7. JSON untuk website ----
    def block(rows_mask):
        if rows_mask.sum() == 0:
            return {"model": {"n": 0}, "persistence": {"n": 0}}
        pred = BM.decode(model.predict_proba(Zs[rows_mask]), thr)
        return {"model": A.metrics_block(y_cls[rows_mask], pred),
                "persistence": A.metrics_block(y_cls[rows_mask], persist[rows_mask]),
                "horizon": A.horizon_metrics(y_cls[rows_mask], pred)}

    ev = {"algo": "anfis", "label_def": T.LABEL_DEF,
          "split": f"Kronologis per stasiun: model dilatih pada 80% awal ({int(pool.sum())} sampel, sama dengan "
                   "CNN-LSTM), diuji pada 20% terakhir (jeda 12 langkah).",
          "thresholds": [float(v) for v in thr],
          "overall": {"test": block(te), "all": block(valid)},
          "stations": {st: {"test": block((sid == st) & te), "all": block((sid == st) & valid)} for st in sorted(set(sid))},
          "history": m1.history, "rules": model.rule_text(10), "membership": model.membership_curves(),
          "n_rules": model.n_rules, "features": model.feature_info(), "selection": trace,
          "radius_search": rad_res, "radius": ra, "cv": cv_info}
    (BASE / "evaluasi_anfis.json").write_text(json.dumps(ev, ensure_ascii=False))

    print(f"\n{line}\nRINGKASAN MODEL\n{line}")
    for f in model.feature_info():
        print(f"  - {f['title']} ({f['unit']}) [{f['group']}]")
    print(f"Aturan fuzzy: {model.n_rules} | radius: {ra} | epoch: {best_ep} | sampel latih: {int(pool.sum())}")
    print(f"Model     : {BASE / 'anfis_best.npz'}\nEvaluasi  : {BASE / 'evaluasi_anfis.json'}")
    print(f"Selesai dalam {time.time() - t0:.0f} detik.")


if __name__ == "__main__":
    main()
