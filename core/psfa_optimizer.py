"""
PSFA — Pattern Suppression & Feature Adaptation
Tracks repetition, excitation, and diversity in the feature space.
"""
import numpy as np
from collections import deque


class PSFAOptimizer:
    def __init__(self, memory: int = 30):
        self._history: deque = deque(maxlen=memory)
        self.state = {
            "repetition": 0.0,
            "excitation": 0.0,
            "diversity":  1.0,
            "suppression": False,
            "exploration": False,
        }

    # ── Internal helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-10 or nb < 1e-10:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _repetition_score(self, fv: np.ndarray) -> float:
        if len(self._history) < 2:
            return 0.0
        sims = [self._cosine_sim(fv, h) for h in self._history]
        return float(np.mean(sims))

    def _diversity_score(self) -> float:
        if len(self._history) < 2:
            return 1.0
        mat = np.array(self._history)
        dists = []
        for i in range(len(mat)):
            for j in range(i + 1, min(i + 5, len(mat))):
                dists.append(np.linalg.norm(mat[i] - mat[j]))
        if not dists:
            return 1.0
        div = float(np.mean(dists))
        return min(div / (np.linalg.norm(mat.mean(axis=0)) + 1e-10), 1.0)

    # ── Main update ─────────────────────────────────────────────────────────
    def update(self, fv: np.ndarray, amplitude: float,
               rep_thresh: float = 0.70,
               exp_thresh: float = 0.30) -> dict:
        rep = self._repetition_score(fv)
        div = self._diversity_score()
        exc = min(amplitude / 200.0, 1.0)   # normalise amplitude

        # Smooth with EWMA
        alpha = 0.3
        self.state["repetition"] = alpha * rep + (1 - alpha) * self.state["repetition"]
        self.state["excitation"] = alpha * exc + (1 - alpha) * self.state["excitation"]
        self.state["diversity"]  = alpha * div + (1 - alpha) * self.state["diversity"]

        self.state["suppression"] = bool(self.state["repetition"] > rep_thresh)
        self.state["exploration"] = bool(self.state["diversity"] < exp_thresh)

        self._history.append(fv.copy())
        return dict(self.state)
