from __future__ import annotations

import json

import numpy as np

import anfis as A
from anfis import IDX, N_HORIZON, N_TASK

# =============================================================================
# 1. KANDIDAT VARIABEL (diturunkan dari jendela 6 langkah x 9 fitur, satuan fisik)
# =============================================================================
def _inc(P):
    return A.rain_increments(P[:, :, IDX["rain_10min"]])      # (N, 5) kenaikan hujan per 10 menit


CANDIDATES = [
    dict(name="b13_last", title="Suhu puncak awan B13", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["B13_mean"]]),
    dict(name="b13_min", title="B13 terdingin 60 mnt", unit="K", group="satelit",
         fn=lambda P: P[:, :, IDX["B13_mean"]].min(axis=1)),
    dict(name="b13_trend", title="Perubahan B13 60 mnt", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["B13_mean"]] - P[:, 0, IDX["B13_mean"]]),
    dict(name="b08_last", title="Uap air B08", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["B08_mean"]]),
    dict(name="b07_last", title="Inframerah B07", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["B07_mean"]]),
    dict(name="wv_ir", title="Selisih B08 - B13", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["WV_IR_Diff"]]),
    dict(name="b07_b13", title="Selisih B07 - B13", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["B07_B13_Diff"]]),
    dict(name="cooling", title="Laju pendinginan 30 mnt", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["Cooling_Rate"]]),
    dict(name="cooling_min", title="Pendinginan terkuat 60 mnt", unit="K", group="satelit",
         fn=lambda P: P[:, :, IDX["Cooling_Rate"]].min(axis=1)),
    dict(name="rough", title="Kekasaran puncak awan", unit="K", group="satelit",
         fn=lambda P: P[:, -1, IDX["Cloud_Roughness"]]),
    dict(name="rough_mean", title="Kekasaran awan rata-rata 60 mnt", unit="K", group="satelit",
         fn=lambda P: P[:, :, IDX["Cloud_Roughness"]].mean(axis=1)),
    dict(name="rh_last", title="Kelembapan", unit="%", group="AWS",
         fn=lambda P: P[:, -1, IDX["rh_avg"]]),
    dict(name="rh_trend", title="Perubahan kelembapan 60 mnt", unit="%", group="AWS",
         fn=lambda P: P[:, -1, IDX["rh_avg"]] - P[:, 0, IDX["rh_avg"]]),
    dict(name="rain_last", title="Hujan 10 mnt terakhir", unit="mm", group="hujan", log=True,
         fn=lambda P: _inc(P)[:, -1]),
    dict(name="rain_mean", title="Rata-rata hujan 50 mnt", unit="mm/10 mnt", group="hujan", log=True,
         fn=lambda P: _inc(P).mean(axis=1)),
    dict(name="rain_sum30", title="Hujan 30 mnt terakhir", unit="mm", group="hujan", log=True,
         fn=lambda P: _inc(P)[:, -3:].sum(axis=1)),
]
CAND = {c["name"]: c for c in CANDIDATES}
CAND_NAMES = [c["name"] for c in CANDIDATES]


def candidate_matrix(P: np.ndarray, names=None) -> np.ndarray:
    """Sekuens fisik (N, 6, 9) -> matriks variabel (N, len(names)). Variabel hujan memakai log(1+x)."""
    A.check_features(P)
    names = CAND_NAMES if names is None else list(names)
    cols = []
    for n in names:
        c = CAND[n]
        v = np.asarray(c["fn"](P), dtype=np.float64)
        if c.get("log"):
            v = np.log1p(np.maximum(v, 0.0))
        cols.append(v)
    return np.stack(cols, axis=1)


def show_value(name: str, v):
    """Nilai variabel (setelah transformasi) -> satuan asli untuk tampilan."""
    return np.expm1(v) if CAND[name].get("log") else v


# =============================================================================
# 2. SUBTRACTIVE CLUSTERING (Chiu 1994)
# =============================================================================
def subtractive_clustering(U: np.ndarray, ra: float, max_rules: int = 25,
                           accept: float = 0.4, reject: float = 0.04) -> np.ndarray:
    """U: titik data ternormalisasi (n, d). Mengembalikan pusat klaster (R, d)."""
    n = len(U)
    alpha, beta = 4.0 / ra ** 2, 4.0 / (1.5 * ra) ** 2
    sq = (U ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (U @ U.T), 0.0)
    pot = np.exp(-alpha * d2).sum(axis=1)
    p1 = pot.max()
    centers = []
    for _ in range(max_rules):
        k = int(np.argmax(pot))
        pk = pot[k]
        if pk <= 0:
            break
        ratio = pk / p1
        if centers:
            if ratio < reject:
                break
            if ratio < accept:
                dmin = np.sqrt(((np.array(centers) - U[k]) ** 2).sum(axis=1)).min()
                if dmin / ra + ratio < 1.0:
                    pot[k] = 0.0
                    continue
        centers.append(U[k].copy())
        pot = np.maximum(pot - pk * np.exp(-beta * d2[k]), 0.0)
    return np.array(centers)


# =============================================================================
# 3. MODEL
# =============================================================================
class ANFISSC(A.ANFIS):
    def __init__(self, features, ra: float = 0.5, ridge: float = 1.0):
        super().__init__(ridge=ridge)
        self.features = list(features)
        self.ra = float(ra)
        self.lo = self.hi = None
        self.c = self.s = self.c0 = self.s0 = None       # (R, I) dalam ruang ternormalisasi

    @property
    def n_rules(self) -> int:
        return 0 if self.c is None else len(self.c)

    @property
    def n_in(self) -> int:
        return len(self.features)

    # ---------- masukan ----------
    def transform(self, P: np.ndarray) -> np.ndarray:
        return candidate_matrix(P, self.features)

    def _fit_norm(self, Z):
        lo = np.nanpercentile(Z, 1, axis=0)
        hi = np.nanpercentile(Z, 99, axis=0)
        bad = hi - lo < 1e-9
        lo = np.where(bad, np.nanmin(Z, axis=0), lo)
        hi = np.where(bad, np.nanmax(Z, axis=0), hi)
        hi = np.where(hi - lo < 1e-9, lo + 1.0, hi)
        self.lo, self.hi = lo, hi

    def _norm(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        mid = (self.lo + self.hi) / 2.0
        Z = np.where(np.isfinite(Z), Z, mid[None, :])
        return np.clip((Z - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    # ---------- inferensi ----------
    def _forward(self, U):
        d = (U[:, None, :] - self.c[None]) / self.s[None]            # (n, R, I)
        logw = -0.5 * (d * d).sum(axis=2)
        logw -= logw.max(axis=1, keepdims=True)
        W = np.exp(logw)
        return W / W.sum(axis=1, keepdims=True), d

    def _phi(self, U):
        Wn, _ = self._forward(U)
        Am = np.concatenate([U, np.ones((len(U), 1))], axis=1)
        return (Wn[:, :, None] * Am[:, None, :]).reshape(len(U), -1), Wn

    # ---------- LSE ----------
    def _lse(self, U, Y, w, chunk):
        dim = self.n_rules * (self.n_in + 1)
        AtA = np.zeros((dim, dim)); AtY = np.zeros((dim, Y.shape[1])); sup = np.zeros(self.n_rules)
        for s0 in range(0, len(U), chunk):
            e = min(s0 + chunk, len(U))
            Phi, Wn = self._phi(U[s0:e])
            sw = np.sqrt(w[s0:e])[:, None]
            Pw = Phi * sw
            AtA += Pw.T @ Pw; AtY += Pw.T @ (Y[s0:e] * sw); sup += Wn.sum(axis=0)
        self.theta = np.linalg.solve(AtA + self.ridge * np.eye(dim), AtY)
        self.rule_support = sup / max(len(U), 1)

    def _loss(self, U, Y, w, chunk=4096):
        tot = 0.0
        for s0 in range(0, len(U), chunk):
            e = min(s0 + chunk, len(U))
            Phi, _ = self._phi(U[s0:e])
            err = np.clip(Phi @ self.theta, 0, 1) - Y[s0:e]
            tot += float((w[s0:e, None] * err ** 2).sum())
        return tot / max(float(w.sum()) * Y.shape[1], 1e-12)

    # ---------- gradien premis ----------
    def _grad(self, U, Y, w):
        Wn, d = self._forward(U)
        Am = np.concatenate([U, np.ones((len(U), 1))], axis=1)
        th = self.theta.reshape(self.n_rules, self.n_in + 1, -1)
        q = np.einsum("nd,rdo->nro", Am, th)
        e = np.einsum("nr,nro->no", Wn, q) - Y
        g = np.einsum("no,nro->nr", 2.0 * w[:, None] * e, q)
        H = Wn * (g - (Wn * g).sum(axis=1, keepdims=True))             # dL/d(log w)
        dc = np.einsum("nr,nri->ri", H, d / self.s[None])
        dls = np.einsum("nr,nri->ri", H, d * d)                        # dL/d(log sigma)
        return dc, dls

    # ---------- pelatihan ----------
    @staticmethod
    def _cluster_subset(Y, n_points, rng):
        """Sampel untuk klastering: separuh baris yang ada hujan, sisanya acak (agar kondisi hujan terwakili)."""
        wet = np.flatnonzero(Y[:, 0::2].any(axis=1))
        rest = np.flatnonzero(~Y[:, 0::2].any(axis=1))
        k = n_points // 2
        a = rng.choice(wet, size=min(k, len(wet)), replace=False) if len(wet) else np.array([], int)
        b = rng.choice(rest, size=min(n_points - len(a), len(rest)), replace=False) if len(rest) else np.array([], int)
        return np.concatenate([a, b])

    def fit(self, Z, Y, sample_weight=None, Z_val=None, Y_val=None, w_val=None, epochs: int = 15,
            batch: int = 4096, lr: float = 0.01, patience: int = 4, seed: int = 0, verbose: bool = True,
            cluster_points: int = 2500, max_rules: int = 25):
        """epochs=1 -> hanya klastering + Least Squares (cepat, dipakai saat seleksi fitur)."""
        Z = np.asarray(Z, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
        if Z.shape[1] != self.n_in:
            raise ValueError(f"Z punya {Z.shape[1]} kolom, model {self.n_in} variabel.")
        if not np.isfinite(Y).all():
            raise ValueError("Y mengandung NaN/inf.")
        w = np.ones(len(Z)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        has_val = Z_val is not None and len(Z_val) > 0
        rng = np.random.default_rng(seed)

        self._fit_norm(Z)
        U = self._norm(Z)
        if has_val:
            Uv = self._norm(Z_val); Y_val = np.asarray(Y_val, dtype=np.float64)
            w_val = np.ones(len(Uv)) if w_val is None else np.asarray(w_val, dtype=np.float64)

        idx = self._cluster_subset(Y, cluster_points, rng)
        centers = subtractive_clustering(U[idx], self.ra, max_rules=max_rules)
        if len(centers) == 0:
            raise ValueError("Subtractive clustering tidak menghasilkan aturan; kecilkan radius.")
        self.c = centers
        self.s = np.full_like(centers, self.ra / np.sqrt(8.0))
        self.c0, self.s0 = self.c.copy(), self.s.copy()

        log_s = np.log(self.s)
        mc = np.zeros_like(self.c); vc = np.zeros_like(self.c)
        ms = np.zeros_like(log_s); vs = np.zeros_like(log_s)
        best = None; bad = 0; step = 0
        self.history = []
        for ep in range(1, epochs + 1):
            self._lse(U, Y, w, batch)
            tr = self._loss(U, Y, w)
            va = self._loss(Uv, Y_val, w_val) if has_val else tr
            self.history.append({"epoch": ep, "train_rmse": float(np.sqrt(tr)), "val_rmse": float(np.sqrt(va))})
            if verbose:
                print(f"   epoch {ep:02d}/{epochs}  RMSE latih={np.sqrt(tr):.4f}  RMSE validasi={np.sqrt(va):.4f}")
            if best is None or va < best["va"] - 1e-6:
                best = {"va": va, "ep": ep, "c": self.c.copy(), "s": self.s.copy(),
                        "theta": self.theta.copy(), "sup": self.rule_support.copy()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    if verbose:
                        print(f"   early stopping (terbaik: epoch {best['ep']})")
                    break
            if ep == epochs:
                break
            order = rng.permutation(len(U))
            for s0 in range(0, len(U), batch):
                b = order[s0:s0 + batch]
                dc, dls = self._grad(U[b], Y[b], w[b])
                norm = max(float(w[b].sum()) * Y.shape[1], 1e-12)
                dc, dls = dc / norm, dls / norm
                step += 1
                for p, g, m, v, rate in ((self.c, dc, mc, vc, lr), (log_s, dls, ms, vs, 2 * lr)):
                    m *= 0.9; m += 0.1 * g
                    v *= 0.999; v += 0.001 * g * g
                    p -= rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
                np.clip(self.c, -0.1, 1.1, out=self.c)
                log_s[:] = np.clip(log_s, np.log(self.s0 * 0.4), np.log(self.s0 * 2.5))
                self.s = np.exp(log_s)
        self.c, self.s = best["c"], best["s"]
        self.theta, self.rule_support = best["theta"], best["sup"]
        self.meta["best_epoch"] = int(best["ep"])
        return self

    def refit_consequents(self, Z, Y, sample_weight=None, chunk: int = 4096):
        """Pertahankan aturan & fungsi keanggotaan (hasil fase 1), hitung ulang konsekuen (LSE) pada data baru.
        Dipakai untuk melatih ulang pada 80% data tanpa mengubah struktur, sehingga ambang tetap berlaku."""
        U = self._norm(Z)
        w = np.ones(len(U)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        self._lse(U, np.asarray(Y, dtype=np.float64), w, chunk)
        return self

    # ---------- prediksi ----------
    def predict_proba(self, Z, chunk: int = 4096) -> np.ndarray:
        U = self._norm(Z)
        out = np.zeros((len(U), self.theta.shape[1]))
        for s0 in range(0, len(U), chunk):
            e = min(s0 + chunk, len(U))
            Phi, _ = self._phi(U[s0:e])
            out[s0:e] = Phi @ self.theta
        return np.clip(out, 0.0, 1.0).reshape(len(U), N_HORIZON, N_TASK)

    # ---------- penjelasan ----------
    def _to_orig(self, name_idx, u):
        v = self.lo[name_idx] + u * (self.hi[name_idx] - self.lo[name_idx])
        return float(show_value(self.features[name_idx], v))

    def rule_text(self, top_k: int = 10) -> list[dict]:
        out = []; d1 = self.n_in + 1
        for r in np.argsort(-self.rule_support)[:top_k]:
            cond = []
            for i, name in enumerate(self.features):
                c = CAND[name]
                cond.append({"var": f"{c['title']} ({c['unit']})", "set": f"sekitar {self._to_orig(i, self.c[r, i]):.2f}"})
            a = np.concatenate([self.c[r], [1.0]])
            o = np.clip(a @ self.theta[r * d1:(r + 1) * d1], 0, 1).reshape(N_HORIZON, N_TASK)
            out.append({"support": float(self.rule_support[r]), "if": cond,
                        "p_wet": [float(v) for v in o[:, 0]], "p_heavy": [float(v) for v in o[:, 1]]})
        return out

    def membership_curves(self, n: int = 70, top_rules: int = 8) -> list[dict]:
        order = np.argsort(-self.rule_support)[:top_rules]
        out = []
        for i, name in enumerate(self.features):
            u = np.linspace(-0.1, 1.1, n)
            f = lambda c, s: np.exp(-0.5 * ((u[:, None] - c[None, order, i]) / s[None, order, i]) ** 2)  # noqa: E731
            xs = [self._to_orig(i, v) for v in u]
            c = CAND[name]
            out.append({"name": name, "title": f"{c['title']} ({c['unit']})", "tuned": True,
                        "labels": [f"Aturan {int(r) + 1}" for r in order],
                        "x": [round(v, 4) for v in xs],
                        "before": f(self.c0, self.s0).round(4).T.tolist(),
                        "after": f(self.c, self.s).round(4).T.tolist()})
        return out

    def feature_info(self) -> list[dict]:
        return [{"name": n, "title": CAND[n]["title"], "unit": CAND[n]["unit"], "group": CAND[n]["group"]}
                for n in self.features]

    # ---------- simpan / muat ----------
    def save(self, path) -> None:
        np.savez(str(path), kind=np.array("anfis_sc"), features=np.array(json.dumps(self.features)),
                 ra=np.array(self.ra), ridge=np.array(self.ridge), lo=self.lo, hi=self.hi, c=self.c, s=self.s,
                 c0=self.c0, s0=self.s0, theta=self.theta, thresholds=self.thresholds,
                 rule_support=self.rule_support, history=np.array(json.dumps(self.history)),
                 meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path):
        with np.load(str(path), allow_pickle=False) as d:
            if str(d["kind"]) != "anfis_sc":
                raise ValueError("Bukan file ANFIS subtractive clustering.")
            m = cls(json.loads(str(d["features"])), ra=float(d["ra"]), ridge=float(d["ridge"]))
            for k in ("lo", "hi", "c", "s", "c0", "s0", "theta", "rule_support"):
                setattr(m, k, d[k].copy())
            m.thresholds = d["thresholds"].astype(float)
            m.history = json.loads(str(d["history"]))
            m.meta = json.loads(str(d["meta"]))
        return m


def is_sc_file(path) -> bool:
    try:
        with np.load(str(path), allow_pickle=False) as d:
            return "kind" in d.files and str(d["kind"]) == "anfis_sc"
    except Exception:  # noqa: BLE001
        return False
