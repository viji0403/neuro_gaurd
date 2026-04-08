"""
Seizure Predictor — trains a Random-Forest on the first N windows,
then classifies in real-time.
"""
import numpy as np
from collections import deque

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    _SKLEARN = True
except ImportError:
    _SKLEARN = False


class SeizurePredictor:
    """
    Simple online predictor.
    Phase 1 (warm-up): collects samples, returns rule-based label.
    Phase 2 (trained):  uses Random-Forest.
    """
    WARMUP = 60   # windows before training

    def __init__(self, loader, simulated: bool = True):
        self.simulated = simulated
        self._clf = None
        self._scaler = None
        self._X_buf: list = []
        self._y_buf: list = []
        self._trained = False
        self._prev_fv = None

    # ── Predict ──────────────────────────────────────────────────────────────
    def predict(self, fv: np.ndarray, psfa_state: dict) -> int:
        if not self._trained:
            label = self._rule_based(fv, psfa_state)
            self._X_buf.append(fv.copy())
            self._y_buf.append(label)
            if len(self._X_buf) >= self.WARMUP and _SKLEARN:
                self._train()
            self._prev_fv = fv.copy()
            return label

        x = self._scaler.transform(fv.reshape(1, -1))
        pred = int(self._clf.predict(x)[0])

        # PSFA post-processing: suppress FP
        if psfa_state.get("suppression") and pred == 2:
            pred = 1   # downgrade seizure → warning if repetition is high
        if psfa_state.get("exploration") and pred == 0:
            pred = 1   # upgrade normal → warning if diversity is very low

        self._prev_fv = fv.copy()
        return pred

    # ── Rule-based warm-up ───────────────────────────────────────────────────
    @staticmethod
    def _rule_based(fv: np.ndarray, psfa_state: dict) -> int:
        # fv: [mean, var, delta, theta, alpha, beta, gamma, sp_ent, mob, comp, mad, peak, rms]
        amp       = fv[11] if len(fv) > 11 else 0
        variance  = fv[1]  if len(fv) > 1  else 0
        delta_pow = fv[2]  if len(fv) > 2  else 0
        beta_pow  = fv[5]  if len(fv) > 5  else 0

        score = 0
        if amp      > 80:  score += 2
        if variance > 2000: score += 2
        if delta_pow > 500: score += 1
        if beta_pow  > 300: score += 1
        if psfa_state.get("excitation", 0) > 0.6: score += 1

        if score >= 4: return 2
        if score >= 2: return 1
        return 0

    # ── Training ─────────────────────────────────────────────────────────────
    def _train(self):
        X = np.array(self._X_buf)
        y = np.array(self._y_buf)
        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(X)
        self._clf = RandomForestClassifier(
            n_estimators=80, max_depth=8,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
        self._clf.fit(Xs, y)
        self._trained = True
