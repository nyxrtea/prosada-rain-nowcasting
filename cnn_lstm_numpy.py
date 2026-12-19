
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np


# ----------------------------------------------------------------------------- baca bobot
def _read_h5py(path):
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        g = f["model_weights"]

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = np.asarray(obj[()])
        g.visititems(visit)
    return out


def _read_h5dump(path):
    exe = shutil.which("h5dump")
    if exe is None:
        raise RuntimeError("Tidak ada h5py maupun h5dump. Pasang h5py:  pip install h5py")
    listing = subprocess.run([exe, "-n", path], capture_output=True, text=True, check=True).stdout
    names = [ln.split()[1] for ln in listing.splitlines() if ln.strip().startswith("dataset")
             and ln.split()[1].startswith("/model_weights/")]
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for nm in names:
            tmp = os.path.join(td, "w.bin")
            subprocess.run([exe, "-d", nm, "-b", "LE", "-o", tmp, path], capture_output=True, check=True)
            shp = subprocess.run([exe, "-d", nm, "-H", path], capture_output=True, text=True, check=True).stdout
            dims = shp.split("DATASPACE  SIMPLE { ( ")[1].split(" )")[0]
            shape = tuple(int(v) for v in dims.replace(" ", "").split(",") if v)
            out[nm[len("/model_weights/"):]] = np.fromfile(tmp, dtype="<f4").reshape(shape)
    return out


def read_weights(path):
    try:
        return _read_h5py(path)
    except ImportError:
        return _read_h5dump(path)


def _pick(w, *keys):
    for k, v in w.items():
        if all(s in k for s in keys):
            return np.asarray(v, dtype=np.float64)
    raise KeyError(keys)


# ----------------------------------------------------------------------------- model
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class CNNLSTMNumpy:
    def __init__(self, path):
        w = read_weights(path)
        self.ck, self.cb = _pick(w, "conv1d", "kernel"), _pick(w, "conv1d", "bias")
        self.gamma, self.beta = _pick(w, "batch_normalization", "gamma"), _pick(w, "batch_normalization", "beta")
        self.mean, self.var = _pick(w, "batch_normalization", "moving_mean"), _pick(w, "batch_normalization", "moving_variance")
        cell = {k: np.asarray(v, dtype=np.float64) for k, v in w.items() if "lstm_cell" in k}
        self.lk = next(v for k, v in cell.items() if k.endswith("/kernel") and "recurrent" not in k)
        self.lr = next(v for k, v in cell.items() if k.endswith("recurrent_kernel"))
        self.lb = next(v for k, v in cell.items() if k.endswith("/bias"))
        self.aw, self.ab = _pick(w, "att_weight"), _pick(w, "att_bias")
        dense = sorted((k for k in w if k.split("/")[0].startswith("dense") and k.endswith("kernel")),
                       key=lambda s: (len(s), s))
        d_names = sorted({k.split("/")[0] for k in dense}, key=lambda s: (len(s), s))
        if len(d_names) != 2:
            raise ValueError(f"Diharapkan 2 lapisan Dense, ditemukan {d_names}")
        self.d1k, self.d1b = (np.asarray(w[f"{d_names[0]}/{d_names[0]}/kernel"], dtype=np.float64),
                              np.asarray(w[f"{d_names[0]}/{d_names[0]}/bias"], dtype=np.float64))
        self.d2k, self.d2b = (np.asarray(w[f"{d_names[1]}/{d_names[1]}/kernel"], dtype=np.float64),
                              np.asarray(w[f"{d_names[1]}/{d_names[1]}/bias"], dtype=np.float64))
        self.units = self.lr.shape[0]

    def predict(self, X, batch=4096):
        X = np.asarray(X, dtype=np.float64)
        return np.concatenate([self._forward(X[s:s + batch]) for s in range(0, len(X), batch)], axis=0)

    def _forward(self, X):
        n, T, _ = X.shape
        k = self.ck.shape[0]
        pad = (k - 1) // 2                                            # 'same' (k=3 -> 1 kiri, 1 kanan)
        Xp = np.pad(X, ((0, 0), (pad, k - 1 - pad), (0, 0)))
        h = np.stack([np.einsum("nkc,kco->no", Xp[:, t:t + k, :], self.ck) for t in range(T)], axis=1) + self.cb
        h = np.maximum(h, 0.0)
        h = (h - self.mean) / np.sqrt(self.var + 1e-3) * self.gamma + self.beta
        u = self.units
        hs, c, outs = np.zeros((n, u)), np.zeros((n, u)), []
        for t in range(T):                                            # urutan gerbang Keras: i, f, c, o
            z = h[:, t, :] @ self.lk + hs @ self.lr + self.lb
            i, f, g, o = (_sigmoid(z[:, :u]), _sigmoid(z[:, u:2 * u]), np.tanh(z[:, 2 * u:3 * u]), _sigmoid(z[:, 3 * u:]))
            c = f * c + i * g
            hs = o * np.tanh(c)
            outs.append(hs)
        H = np.stack(outs, axis=1)                                    # (n, T, u)
        e = np.tanh(H @ self.aw + self.ab)[:, :, 0]                   # (n, T)
        e = e - e.max(axis=1, keepdims=True)
        a = np.exp(e); a /= a.sum(axis=1, keepdims=True)
        ctx = (H * a[:, :, None]).sum(axis=1)
        d = np.maximum(ctx @ self.d1k + self.d1b, 0.0)
        return _sigmoid(d @ self.d2k + self.d2b).reshape(n, 6, 2)


def optimizer_iterations(path):
    """Jumlah langkah Adam tersimpan di berkas (untuk menelusuri berapa baris/epoch pelatihan)."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return int(np.asarray(f["optimizer_weights/adam/iteration"][()]).ravel()[0])
    except Exception:  # noqa: BLE001
        exe = shutil.which("h5dump")
        if exe is None:
            return None
        txt = subprocess.run([exe, "-d", "/optimizer_weights/adam/iteration", path], capture_output=True, text=True).stdout
        for ln in txt.splitlines():
            if "(0):" in ln:
                return int(float(ln.split(":")[1]))
    return None
