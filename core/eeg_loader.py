"""
EEG Data Loaders — Simulated & Real (Bonn University format)
"""
import os
import glob
import numpy as np
from typing import Tuple


class SimulatedEEGLoader:
    """Generates synthetic EEG signals cycling through phases."""

    PHASES = ["normal", "preictal", "ictal"]

    def __init__(self, window: int = 256, fs: float = 173.61):
        self.window = window
        self.fs = fs
        self._t = 0
        self._phase_idx = 0
        self._phase_counter = 0
        self._phase_lengths = {"normal": 200, "preictal": 80, "ictal": 60}
        self._rng = np.random.default_rng(42)

    def _generate(self, phase: str) -> np.ndarray:
        t = np.arange(self.window) / self.fs + self._t
        self._t += self.window / self.fs
        noise = self._rng.normal(0, 1, self.window)

        if phase == "normal":
            sig = (
                30 * np.sin(2 * np.pi * 10 * t)        # alpha
                + 15 * np.sin(2 * np.pi * 20 * t)       # beta
                + 5  * np.sin(2 * np.pi * 2  * t)       # delta
                + noise * 8
            )
        elif phase == "preictal":
            sig = (
                60 * np.sin(2 * np.pi * 7 * t)          # theta burst
                + 20 * np.sin(2 * np.pi * 15 * t)
                + 25 * np.sin(2 * np.pi * 4  * t)       # delta rising
                + noise * 15
            )
        else:  # ictal
            sig = (
                120 * np.sin(2 * np.pi * 3 * t)         # high-amp slow
                + 60  * np.sin(2 * np.pi * 6 * t)
                + self._rng.normal(0, 40, self.window)   # bursts
            )
        return sig.astype(np.float32)

    def next_window(self) -> Tuple[np.ndarray, int, str]:
        phase = self.PHASES[self._phase_idx % 3]
        label_map = {"normal": 0, "preictal": 1, "ictal": 2}

        win = self._generate(phase)
        self._phase_counter += 1

        if self._phase_counter >= self._phase_lengths[phase]:
            self._phase_counter = 0
            self._phase_idx = (self._phase_idx + 1) % 3

        return win, label_map[phase], phase


class RealEEGLoader:
    """
    Loads Bonn University dataset.
    Expected folder structure:
        <root>/
            Z/  or  setA/  — normal eyes-open
            O/  or  setB/  — normal eyes-closed
            N/  or  setC/  — seizure-free interictal
            F/  or  setD/  — pre-ictal
            S/  or  setE/  — ictal (seizure)
    Each folder contains .txt files with one sample per line.
    """

    _FOLDER_MAP = {
        "normal":   ["Z", "setA", "O", "setB"],
        "preictal": ["F", "setD", "N", "setC"],
        "ictal":    ["S", "setE"],
    }
    _LABEL = {"normal": 0, "preictal": 1, "ictal": 2}

    def __init__(self, root: str, window: int = 256):
        self.window = window
        self._segments: list = []
        self._idx = 0
        self._load(root)
        if not self._segments:
            raise FileNotFoundError(
                f"No EEG data found in '{root}'. "
                "Check folder names (Z/O/N/F/S or setA–setE)."
            )
        import random
        random.shuffle(self._segments)

    def _load(self, root: str):
        for phase, folders in self._FOLDER_MAP.items():
            label = self._LABEL[phase]
            for folder in folders:
                path = os.path.join(root, folder)
                if not os.path.isdir(path):
                    continue
                for fpath in glob.glob(os.path.join(path, "*.txt")):
                    try:
                        data = np.loadtxt(fpath, dtype=np.float32)
                        # chunk into windows
                        for start in range(0, len(data) - self.window, self.window // 2):
                            chunk = data[start: start + self.window]
                            if len(chunk) == self.window:
                                self._segments.append((chunk, label, phase))
                    except Exception:
                        continue

    def next_window(self) -> Tuple[np.ndarray, int, str]:
        if not self._segments:
            raise RuntimeError("No segments loaded.")
        seg = self._segments[self._idx % len(self._segments)]
        self._idx += 1
        return seg
