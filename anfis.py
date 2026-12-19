from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 1. KONFIGURASI
# =============================================================================
FEATURES = [
    "B13_mean", "B08_mean", "B07_mean", "Cooling_Rate", "Cloud_Roughness",
    "WV_IR_Diff", "B07_B13_Diff", "rh_avg", "rain_10min",
]
IDX = {name: i for i, name in enumerate(FEATURES)}

N_HORIZON = 6
N_TASK = 2
TIMES_FUTURE = [10, 20, 30, 40, 50, 60]

LIGHT_RAIN_MM = 0.2      # mm / 10 menit  -> hujan ringan
HEAVY_RAIN_MM = 2.0      # mm / 10 menit  -> hujan lebat
MAX_INC_MM = 30.0
RESET_TOL = 0.05
MAX_CUM_MM = 150.0
DEFAULT_THRESHOLDS = (0.5, 0.35)
APPROX_MM = {0: 0.0, 1: 0.6, 2: 3.0}   # perkiraan mm/10 menit per kelas (untuk tampilan)

# Variabel premis. "fixed" = (pusat, sigma) berdasar ambang meteorologi, None = persentil 10/50/90 data latih.
# "tune" = apakah parameternya ikut dilatih. Himpunan hujan dibiarkan tetap agar maknanya terjaga.
PREMISE = [
    {"name": "b13", "title": "Suhu puncak awan B13 (K)", "labels": ["Dingin", "Sedang", "Hangat"],
     "fixed": None, "tune": True},
    {"name": "cooling", "title": "Laju pendinginan 30 mnt (K)", "labels": ["Mendingin", "Stabil", "Menghangat"],
     "fixed": None, "tune": True},
    {"name": "rh", "title": "Kelembapan (%)", "labels": ["Kering", "Sedang", "Lembap"],
     "fixed": None, "tune": True},
    {"name": "rain_inc", "title": "Hujan 10 mnt terakhir (mm)", "labels": ["Tidak hujan", "Ringan", "Lebat"],
     "fixed": ([0.0, 0.6, 3.0], [0.12, 0.45, 1.6]), "tune": False},
    {"name": "rain_inc_mean", "title": "Rata-rata hujan 50 mnt (mm/10 mnt)", "labels": ["Kering", "Gerimis", "Basah"],
     "fixed": ([0.0, 0.3, 1.5], [0.08, 0.25, 0.9]), "tune": False},
]
N_IN = len(PREMISE)
N_MF = 3
N_RULES = N_MF ** N_IN
RULE_IDS = np.array(np.unravel_index(np.arange(N_RULES), (N_MF,) * N_IN)).T      # (R, N_IN)
ONE_HOT = np.zeros((N_RULES, N_IN, N_MF))
for _i in range(N_IN):
    ONE_HOT[np.arange(N_RULES), _i, RULE_IDS[:, _i]] = 1.0


# =============================================================================
# 2. FUNGSI BANTU DATA
# =============================================================================
def to_physical(X, scaler=None) -> np.ndarray:
    """Sekuens (N, 6, 9) hasil StandardScaler -> satuan fisik."""
    X = np.asarray(X, dtype=np.float64)
    if scaler is None:
        return X
    flat = scaler.inverse_transform(X.reshape(-1, X.shape[-1]))
    return flat.reshape(X.shape)


def check_features(X) -> None:
    if X.ndim != 3 or X.shape[-1] != len(FEATURES):
        raise ValueError(f"Bentuk X {X.shape} tidak sesuai; diharapkan (N, langkah, {len(FEATURES)}).")


def rain_increments(cum, clip: bool = True) -> np.ndarray:
    """Akumulasi (N, L) -> kenaikan per langkah (N, L-1). Reset (turun tajam) -> nilai baru."""
    c = np.asarray(cum, dtype=np.float64)
    d = np.diff(c, axis=1)
    d = np.where(d < -RESET_TOL, c[:, 1:], d)
    d = np.where((d < 0) & (d >= -RESET_TOL), 0.0, d)
    if clip:
        d = np.clip(d, 0.0, MAX_INC_MM)
    return d


def level_from_mm(mm, light: float = LIGHT_RAIN_MM, heavy: float = HEAVY_RAIN_MM) -> np.ndarray:
    mm = np.asarray(mm, dtype=np.float64)
    return (mm >= light).astype(int) + (mm >= heavy).astype(int)


def premise_features(P: np.ndarray) -> np.ndarray:
    """P: sekuens fisik (N, 6, 9) -> variabel premis (N, 5)."""
    check_features(P)
    inc = rain_increments(P[:, :, IDX["rain_10min"]])
    return np.stack([
        P[:, -1, IDX["B13_mean"]],
        P[:, -1, IDX["Cooling_Rate"]],
        P[:, -1, IDX["rh_avg"]],
        inc[:, -1],
        inc.mean(axis=1),
    ], axis=1)


def build_station_increments(P: np.ndarray, meta: pd.DataFrame) -> pd.Series:
    """
    Susun deret kenaikan hujan per (stasiun, waktu) dari semua jendela.
    Elemen jendela ke-j pada baris Tanggal=T berada pada waktu T-60+10j.
    Kenaikan di waktu t = cum[t] - cum[t-10 menit] (dengan aturan reset). NaN bila titik tidak tersedia.
    """
    check_features(P)
    cum = P[:, :, IDX["rain_10min"]]
    st = meta["Station_ID"].astype(str).values
    t0 = pd.to_datetime(meta["Tanggal"]).values
    frames = []
    for j in range(cum.shape[1]):
        frames.append(pd.DataFrame({
            "st": st,
            "t": t0 + np.timedelta64(-60 + 10 * j, "m"),
            "cum": cum[:, j],
        }))
    s = pd.concat(frames, ignore_index=True)
    s = s[np.isfinite(s["cum"]) & (s["cum"] >= 0) & (s["cum"] <= MAX_CUM_MM)]
    s = s.drop_duplicates(["st", "t"]).sort_values(["st", "t"])
    prev = s.groupby("st")["cum"].shift(1)
    gap = s.groupby("st")["t"].diff() == pd.Timedelta(minutes=10)
    d = s["cum"] - prev
    d = np.where(d < -RESET_TOL, s["cum"], d)
    d = np.where((d < 0) & (d >= -RESET_TOL), 0.0, d)
    d = np.clip(d, 0.0, MAX_INC_MM)
    inc = pd.Series(np.where(gap.values & prev.notna().values, d, np.nan),
                    index=pd.MultiIndex.from_arrays([s["st"].values, s["t"].values]))
    return inc[~inc.index.duplicated()]


def lookup_increments(inc: pd.Series, stations, times, offsets_min) -> np.ndarray:
    """Ambil kenaikan hujan pada waktu T+offset untuk tiap baris. Hasil (N, len(offsets))."""
    stations = np.asarray(stations).astype(str)
    times = pd.to_datetime(pd.Series(times)).values
    out = np.full((len(stations), len(offsets_min)), np.nan)
    for h, m in enumerate(offsets_min):
        idx = pd.MultiIndex.from_arrays([stations, times + np.timedelta64(int(m), "m")])
        out[:, h] = inc.reindex(idx).values
    return out


# =============================================================================
# 3. METRIK
# =============================================================================
def _cat(obs, fc) -> dict:
    obs = np.asarray(obs).astype(bool)
    fc = np.asarray(fc).astype(bool)
    h = int(np.sum(obs & fc)); m = int(np.sum(obs & ~fc))
    f = int(np.sum(~obs & fc)); n = int(np.sum(~obs & ~fc))
    div = lambda a, b: float(a / b) if b > 0 else None  # noqa: E731
    return {"hits": h, "misses": m, "false_alarms": f, "correct_neg": n,
            "pod": div(h, h + m), "far": div(f, h + f), "csi": div(h, h + m + f),
            "bias": div(h + f, h + m)}


def metrics_block(y_true, y_pred) -> dict:
    """y_true, y_pred: kelas 0/1/2 (sembarang bentuk)."""
    yt = np.asarray(y_true).ravel(); yp = np.asarray(y_pred).ravel()
    if len(yt) == 0:
        return {"n": 0}
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(yt, yp):
        cm[int(a), int(b)] += 1
    return {
        "n": int(len(yt)),
        "accuracy": float(np.mean(yt == yp)),
        "wet": _cat(yt >= 1, yp >= 1),
        "heavy": _cat(yt >= 2, yp >= 2),
        "confusion": cm.tolist(),
    }


def horizon_metrics(y_true, y_pred) -> list[dict]:
    out = []
    for h, t in enumerate(TIMES_FUTURE):
        b = metrics_block(y_true[:, h], y_pred[:, h])
        out.append({"t": t, "n": b.get("n", 0), "accuracy": b.get("accuracy"),
                    "csi_wet": b.get("wet", {}).get("csi"), "csi_heavy": b.get("heavy", {}).get("csi"),
                    "pod_wet": b.get("wet", {}).get("pod"), "far_wet": b.get("wet", {}).get("far")})
    return out


# =============================================================================
# 4. MODEL ANFIS
# =============================================================================
class ANFIS:
    def __init__(self, ridge: float = 1.0):
        self.ridge = float(ridge)
        self.centers = None; self.sigmas = None
        self.centers0 = None; self.sigmas0 = None       # nilai awal (sebelum dilatih), untuk grafik
        self.z_mean = None; self.z_std = None
        self.theta = None
        self.thresholds = np.array(DEFAULT_THRESHOLDS, dtype=float)
        self.rule_support = None
        self.history: list[dict] = []
        self.meta: dict = {}

    n_rules = N_RULES

    # ---------- fungsi keanggotaan ----------
    def init_membership(self, Z: np.ndarray) -> None:
        centers = np.zeros((N_IN, N_MF)); sigmas = np.zeros((N_IN, N_MF))
        for i, spec in enumerate(PREMISE):
            if spec["fixed"] is not None:
                centers[i], sigmas[i] = spec["fixed"][0], spec["fixed"][1]
                continue
            col = Z[:, i][np.isfinite(Z[:, i])]
            if len(col) == 0:
                raise ValueError(f"Tidak ada nilai valid untuk premis '{spec['name']}'.")
            c = np.percentile(col, [10, 50, 90]).astype(float)
            floor = max(float(np.std(col)) * 0.1, 1e-6)
            for k in (1, 2):
                if c[k] - c[k - 1] < floor:
                    c[k] = c[k - 1] + floor
            gap = np.diff(c)
            centers[i] = c
            sigmas[i] = [gap[0] / 2, (gap[0] + gap[1]) / 4, gap[1] / 2]
        self.centers, self.sigmas = centers, np.maximum(sigmas, 1e-6)
        self.centers0, self.sigmas0 = self.centers.copy(), self.sigmas.copy()

    def _prep(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        Z = np.where(np.isfinite(Z), Z, self.centers[:, 1][None, :])
        lo = self.centers0[:, 0] - 3 * self.sigmas0[:, 0]
        hi = self.centers0[:, -1] + 3 * self.sigmas0[:, -1]
        return np.clip(Z, lo[None, :], hi[None, :])

    def _mu(self, Zp):
        d = (Zp[:, :, None] - self.centers[None]) / self.sigmas[None]
        return np.exp(-0.5 * d * d)                                   # (n, I, K)

    @staticmethod
    def _rule_w(M):
        logm = np.log(np.maximum(M, 1e-300))
        return np.exp(np.einsum("nik,rik->nr", logm, ONE_HOT))        # (n, R) tak ternormalisasi

    def _phi(self, Z):
        Zp = self._prep(Z)
        Wr = self._rule_w(self._mu(Zp))
        W = Wr / (Wr.sum(axis=1, keepdims=True) + 1e-12)
        A = np.concatenate([(Zp - self.z_mean) / self.z_std, np.ones((len(Zp), 1))], axis=1)
        Phi = (W[:, :, None] * A[:, None, :]).reshape(len(Zp), -1)
        return Phi, W

    # ---------- LSE (langkah maju) ----------
    def _lse(self, Z, Y, w, chunk):
        dim = N_RULES * (N_IN + 1)
        AtA = np.zeros((dim, dim)); AtY = np.zeros((dim, Y.shape[1])); sup = np.zeros(N_RULES)
        for s in range(0, len(Z), chunk):
            e = min(s + chunk, len(Z))
            Phi, W = self._phi(Z[s:e])
            sw = np.sqrt(w[s:e])[:, None]
            Pw = Phi * sw
            AtA += Pw.T @ Pw; AtY += Pw.T @ (Y[s:e] * sw); sup += W.sum(axis=0)
        self.theta = np.linalg.solve(AtA + self.ridge * np.eye(dim), AtY)
        self.rule_support = sup / max(len(Z), 1)

    def _loss(self, Z, Y, w, chunk=4096):
        tot = 0.0
        for s in range(0, len(Z), chunk):
            e = min(s + chunk, len(Z))
            Phi, _ = self._phi(Z[s:e])
            err = np.clip(Phi @ self.theta, 0, 1) - Y[s:e]
            tot += float((w[s:e, None] * err ** 2).sum())
        return tot / max(float(w.sum()) * Y.shape[1], 1e-12)

    # ---------- gradien premis (langkah mundur) ----------
    def _premise_grad(self, Z, Y, w):
        Zp = self._prep(Z)
        M = self._mu(Zp)
        Wr = self._rule_w(M)
        s = Wr.sum(axis=1, keepdims=True) + 1e-12
        Wn = Wr / s
        A = np.concatenate([(Zp - self.z_mean) / self.z_std, np.ones((len(Zp), 1))], axis=1)
        th = self.theta.reshape(N_RULES, N_IN + 1, -1)
        q = np.einsum("nd,rdo->nro", A, th)
        e = np.einsum("nr,nro->no", Wn, q) - Y
        dy = 2.0 * w[:, None] * e
        g = np.einsum("no,nro->nr", dy, q)
        gW = (g - (Wn * g).sum(axis=1, keepdims=True)) / s
        S = np.einsum("nr,rik->nik", gW * Wr, ONE_HOT)
        diff = Zp[:, :, None] - self.centers[None]
        dc = (S * diff / self.sigmas[None] ** 2).sum(axis=0)
        ds = (S * diff ** 2 / self.sigmas[None] ** 3).sum(axis=0)
        return dc, ds

    # ---------- pelatihan hybrid ----------
    def fit(self, Z, Y, sample_weight=None, Z_val=None, Y_val=None, w_val=None, epochs: int = 20,
            batch: int = 4096, lr: float = 0.03, patience: int = 4, seed: int = 0, verbose: bool = True):
        Z = np.asarray(Z, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
        if len(Z) != len(Y):
            raise ValueError("Jumlah baris Z dan Y harus sama.")
        if Y.ndim != 2 or Y.shape[1] != N_HORIZON * N_TASK:
            raise ValueError(f"Y harus berbentuk (N, {N_HORIZON * N_TASK}).")
        if not np.isfinite(Z).all() or not np.isfinite(Y).all():
            raise ValueError("Z/Y masih mengandung NaN/inf; buang baris tidak valid dulu.")
        w = np.ones(len(Z)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        has_val = Z_val is not None and len(Z_val) > 0
        if has_val:
            Z_val = np.asarray(Z_val, dtype=np.float64); Y_val = np.asarray(Y_val, dtype=np.float64)
            w_val = np.ones(len(Z_val)) if w_val is None else np.asarray(w_val, dtype=np.float64)

        self.init_membership(Z)
        Zp = self._prep(Z)
        self.z_mean, self.z_std = Zp.mean(axis=0), Zp.std(axis=0) + 1e-9

        tune = np.array([spec["tune"] for spec in PREMISE])[:, None]
        span = (self.centers0[:, -1] - self.centers0[:, 0])[:, None]
        spacing = np.diff(self.centers0, axis=1)
        min_gap = 0.25 * spacing.min(axis=1)
        log_s = np.log(self.sigmas)
        m_c = np.zeros_like(self.centers); v_c = np.zeros_like(self.centers)
        m_s = np.zeros_like(log_s); v_s = np.zeros_like(log_s)
        rng = np.random.default_rng(seed)
        step = 0; best = None; bad = 0
        self.history = []

        for ep in range(1, epochs + 1):
            self._lse(Z, Y, w, batch)                                   # langkah maju
            tr = self._loss(Z, Y, w)
            va = self._loss(Z_val, Y_val, w_val) if has_val else tr
            self.history.append({"epoch": ep, "train_rmse": float(np.sqrt(tr)), "val_rmse": float(np.sqrt(va))})
            if verbose:
                print(f"   epoch {ep:02d}/{epochs}  RMSE latih={np.sqrt(tr):.4f}  RMSE validasi={np.sqrt(va):.4f}")
            if best is None or va < best["va"] - 1e-6:
                best = {"va": va, "ep": ep, "c": self.centers.copy(), "s": self.sigmas.copy(),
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
            order = rng.permutation(len(Z))                              # langkah mundur
            for s0 in range(0, len(Z), batch):
                b = order[s0:s0 + batch]
                dc, ds = self._premise_grad(Z[b], Y[b], w[b])
                norm = max(float(w[b].sum()) * Y.shape[1], 1e-12)
                dc = dc / norm * tune
                ds = ds * self.sigmas / norm * tune                       # d/d(log sigma)
                step += 1
                for p, g, m, v, rate in ((self.centers, dc, m_c, v_c, lr * span),
                                         (log_s, ds, m_s, v_s, lr)):
                    m *= 0.9; m += 0.1 * g
                    v *= 0.999; v += 0.001 * g * g
                    p -= rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
                self.centers.sort(axis=1)
                for k in (1, 2):
                    self.centers[:, k] = np.maximum(self.centers[:, k], self.centers[:, k - 1] + min_gap)
                log_s[:] = np.clip(log_s, np.log(self.sigmas0 * 0.25), np.log(self.sigmas0 * 4.0))
                self.sigmas = np.exp(log_s)

        self.centers, self.sigmas = best["c"], best["s"]                  # pulihkan yang terbaik
        self.theta, self.rule_support = best["theta"], best["sup"]
        self.meta["best_epoch"] = int(best["ep"])
        return self

    # ---------- prediksi ----------
    def predict_proba(self, Z, chunk: int = 4096) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        out = np.zeros((len(Z), self.theta.shape[1]))
        for s in range(0, len(Z), chunk):
            e = min(s + chunk, len(Z))
            Phi, _ = self._phi(Z[s:e])
            out[s:e] = Phi @ self.theta
        return np.clip(out, 0.0, 1.0).reshape(len(Z), N_HORIZON, N_TASK)

    def decode(self, proba, thresholds=None) -> np.ndarray:
        t = self.thresholds if thresholds is None else np.asarray(thresholds, dtype=float)
        return (proba[:, :, 0] > t[0]).astype(int) + (proba[:, :, 1] > t[1]).astype(int)

    def predict_class(self, Z, thresholds=None) -> np.ndarray:
        return self.decode(self.predict_proba(Z), thresholds)

    def tune_thresholds(self, Z, Y_cls) -> np.ndarray:
        """Pilih ambang probabilitas (hujan, lebat) yang memaksimalkan CSI pada data validasi."""
        p = self.predict_proba(Z)
        grid = np.arange(0.05, 0.96, 0.05)
        best = []
        for task, level_min in ((0, 1), (1, 2)):
            obs = (Y_cls >= level_min)
            scores = []
            for th in grid:
                c = _cat(obs, p[:, :, task] > th)
                scores.append(c["csi"] if c["csi"] is not None else -1.0)
            best.append(float(grid[int(np.argmax(scores))]) if max(scores) > 0 else DEFAULT_THRESHOLDS[task])
        self.thresholds = np.array(best)
        return self.thresholds

    # ---------- penjelasan ----------
    def rule_text(self, top_k: int = 10) -> list[dict]:
        out = []; d1 = N_IN + 1
        for r in np.argsort(-self.rule_support)[:top_k]:
            ids = RULE_IDS[int(r)]
            cond = [{"var": PREMISE[i]["title"], "set": PREMISE[i]["labels"][ids[i]]} for i in range(N_IN)]
            zc = np.array([self.centers[i, ids[i]] for i in range(N_IN)])
            a = np.concatenate([(zc - self.z_mean) / self.z_std, [1.0]])
            o = np.clip(a @ self.theta[r * d1:(r + 1) * d1], 0, 1).reshape(N_HORIZON, N_TASK)
            out.append({"support": float(self.rule_support[r]), "if": cond,
                        "p_wet": [float(v) for v in o[:, 0]], "p_heavy": [float(v) for v in o[:, 1]]})
        return out

    def membership_curves(self, n: int = 80) -> list[dict]:
        out = []
        for i, spec in enumerate(PREMISE):
            lo = min(self.centers0[i, 0], self.centers[i, 0]) - 2 * self.sigmas0[i, 0]
            hi = max(self.centers0[i, -1], self.centers[i, -1]) + 2 * self.sigmas0[i, -1]
            x = np.linspace(lo, hi, n)
            f = lambda c, s: np.exp(-0.5 * ((x[:, None] - c[None]) / s[None]) ** 2)  # noqa: E731
            out.append({"name": spec["name"], "title": spec["title"], "labels": spec["labels"],
                        "tuned": bool(spec["tune"]), "x": [round(float(v), 4) for v in x],
                        "before": f(self.centers0[i], self.sigmas0[i]).round(4).T.tolist(),
                        "after": f(self.centers[i], self.sigmas[i]).round(4).T.tolist()})
        return out

    # ---------- simpan / muat ----------
    def save(self, path) -> None:
        np.savez(str(path), centers=self.centers, sigmas=self.sigmas, centers0=self.centers0,
                 sigmas0=self.sigmas0, z_mean=self.z_mean, z_std=self.z_std, theta=self.theta,
                 thresholds=self.thresholds, rule_support=self.rule_support, ridge=np.array(self.ridge),
                 history=np.array(json.dumps(self.history)), meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path):
        with np.load(str(path), allow_pickle=False) as d:
            m = cls(ridge=float(d["ridge"]))
            for k in ("centers", "sigmas", "centers0", "sigmas0", "z_mean", "z_std", "theta", "rule_support"):
                setattr(m, k, d[k].copy())
            m.thresholds = d["thresholds"].astype(float)
            m.history = json.loads(str(d["history"]))
            m.meta = json.loads(str(d["meta"]))
        if m.centers.shape != (N_IN, N_MF):
            raise ValueError("File model ANFIS tidak cocok dengan konfigurasi premis.")
        return m


def find_model(*folders: Path):
    for f in folders:
        p = Path(f) / "anfis_jatim.npz"
        if p.exists():
            return p
    return None
