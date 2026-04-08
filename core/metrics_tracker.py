"""Lightweight online metrics tracker."""
import numpy as np
from collections import deque


class MetricsTracker:
    def __init__(self):
        self.total        = 0
        self._correct     = 0
        self._fp          = 0          # false positives (pred=2, label≠2)
        self._neg         = 0          # true negatives + FP
        self._div_buf     = deque(maxlen=50)
        self._pred_buf    = deque(maxlen=50)

    def update(self, pred: int, label: int, psfa_state: dict):
        self.total += 1
        if pred == label:
            self._correct += 1
        if pred == 2 and label != 2:
            self._fp += 1
        if label != 2:
            self._neg += 1
        self._div_buf.append(psfa_state.get("diversity", 1.0))
        self._pred_buf.append(pred)

    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return 100.0 * self._correct / self.total

    def false_positive_rate(self) -> float:
        if self._neg == 0:
            return 0.0
        return 100.0 * self._fp / self._neg

    def stability_score(self) -> float:
        if not self._div_buf:
            return 1.0
        return float(np.mean(self._div_buf))

    def prediction_entropy(self) -> float:
        """How varied are predictions? 0 = all same, 1 = uniform."""
        if len(self._pred_buf) < 2:
            return 0.0
        counts = np.bincount(list(self._pred_buf), minlength=3).astype(float)
        counts += 1e-10
        p = counts / counts.sum()
        from scipy.stats import entropy
        return float(entropy(p) / np.log(3))
