import numpy as np
from scipy import signal as sp_sig
from scipy.stats import entropy


class SignalProcessor:
    def __init__(self, fs: float = 173.61):
        self.fs = fs
        self._bands = {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta":  (13, 30),
            "gamma": (30, 50),
        }

    # ── Feature extraction ───────────────────────────────────────────────────
    def extract_features(self, window: np.ndarray) -> np.ndarray:
        w = np.asarray(window, dtype=float)
        if len(w) < 4:
            return np.zeros(13)

        mean   = float(np.mean(w))
        var    = float(np.var(w))
        bp     = self.get_band_powers(w)
        psd_f, psd_p = sp_sig.welch(w, fs=self.fs, nperseg=min(len(w), 128))
        psd_p_safe = psd_p + 1e-12
        sp_ent = float(entropy(psd_p_safe / psd_p_safe.sum()))
        diffs  = np.diff(w)
        d2     = np.diff(diffs)
        mob    = float(np.std(diffs) / (np.std(w) + 1e-10))
        comp   = float((np.std(d2) / (np.std(diffs) + 1e-10)) / (mob + 1e-10))
        mad    = float(np.mean(np.abs(w - mean)))
        peak   = float(np.max(np.abs(w)))

        return np.array([
            mean, var,
            bp["delta"], bp["theta"], bp["alpha"], bp["beta"], bp["gamma"],
            sp_ent, mob, comp, mad, peak,
            float(np.sqrt(np.mean(w**2))),   # RMS
        ])

    def get_band_powers(self, window: np.ndarray) -> dict:
        w = np.asarray(window, dtype=float)
        n = len(w)
        if n < 4:
            return {b: 0.0 for b in self._bands}

        nperseg = min(n, 128)
        f, pxx = sp_sig.welch(w, fs=self.fs, nperseg=nperseg)
        df = f[1] - f[0] if len(f) > 1 else 1.0
        powers = {}
        for name, (lo, hi) in self._bands.items():
            mask = (f >= lo) & (f <= hi)
            powers[name] = float(np.sum(pxx[mask]) * df) if mask.any() else 0.0
        return powers

    def spectrogram(self, window: np.ndarray):
        w = np.asarray(window, dtype=float)
        f, t, Sxx = sp_sig.spectrogram(w, fs=self.fs, nperseg=64, noverlap=32)
        mask = f <= 50
        return f[mask], t, Sxx[mask]
