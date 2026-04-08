# 🧠 NeuroGuard — Real-Time EEG Signal Monitoring

> **Adaptive Seizure Risk Prediction · PSFA Optimization Engine · v4.0**

NeuroGuard is a real-time EEG monitoring dashboard built with Streamlit. It processes electroencephalogram signals, predicts seizure risk using a machine learning model, and applies a **PSFA (Pattern Suppression & Feature Adaptation)** optimization engine to reduce false positives and adapt to signal dynamics.

---

## Features

- **Live EEG Waveform** — scrolling signal display with phase-aware coloring
- **Seizure Risk Gauge** — real-time 0–100% risk score with threshold alerting
- **PSFA Optimization Engine** — adaptive suppression and exploration modes that reduce false positive rates
- **Time-Frequency Spectrogram** — short-time Fourier transform visualization of the EEG signal
- **3D PSFA State Space** — interactive 3D scatter of repetition / excitation / diversity
- **Cortical State Network** — node-graph showing transitions between Normal → Warning → Seizure states
- **Feature Vector Radar** — 13-dimensional EEG feature visualization
- **2D Brain Topography Map** — 10-20 electrode system heatmap with per-band power mapping
- **3D Neural Network Simulation** — interactive cortical activity model with neuron firing dynamics
- **Confusion Matrix** — live prediction vs. ground-truth accuracy breakdown
- **False Positive Comparison** — cumulative FP chart with vs. without PSFA
- **Alert Feed** — timestamped event log for seizure events, suppression triggers, and exploration mode

---

## Architecture

```
neuroguard/
├── app.py                    # Main Streamlit dashboard (this file)
├── core/
│   ├── signal_processor.py   # Feature extraction, spectrogram, band power
│   ├── psfa_optimizer.py     # PSFA engine (repetition, excitation, diversity)
│   ├── seizure_predictor.py  # ML model wrapper (predicts Normal / Warning / Seizure)
│   ├── eeg_loader.py         # SimulatedEEGLoader and RealEEGLoader (Bonn University)
│   └── metrics_tracker.py    # Accuracy, false positive rate, stability score
└── requirements.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourname/neuroguard.git
cd neuroguard
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### Required packages

| Package | Purpose |
|---|---|
| `streamlit` | Dashboard framework |
| `streamlit-autorefresh` | Auto-refresh loop |
| `numpy` | Signal processing |
| `plotly` | Interactive charts |
| `scipy` | Spectrogram / filtering |
| `scikit-learn` | ML model inference |

---

## Running the App

```bash
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` by default.

---

## Usage

### Simulated Mode (default)

No dataset required. Click **▶ START** in the sidebar to begin streaming synthetic EEG data with randomized normal, pre-ictal, and ictal phases.

### Real Dataset Mode (Bonn University)

1. Download the [Bonn University EEG dataset](https://www.ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads/)
2. In the sidebar, check **Real Dataset (Bonn University)**
3. Enter the root path to the dataset folder (e.g. `C:\datasets\bonn_eeg`)
4. Click **▶ START**

The dataset should contain text files organized in subdirectories per class (normal, pre-ictal, ictal).

---

## Sidebar Controls

| Control | Description |
|---|---|
| **Real Dataset** | Toggle between simulated and real EEG |
| **Dataset Root Path** | Path to Bonn University dataset files |
| **UI Refresh Interval** | How often the dashboard redraws (0.5–5.0 s) |
| **Window Size** | EEG samples per processing frame (128 / 256 / 512) |
| **Suppression Threshold** | PSFA repetition level that triggers suppression mode |
| **Exploration Threshold** | PSFA diversity level that triggers exploration mode |
| **▶ START / ■ STOP** | Start or pause signal acquisition |
| **↺ RESET ALL** | Clear all state and restart |

---

## PSFA Engine

The **Pattern Suppression & Feature Adaptation** engine monitors three internal signals:

| Signal | Description |
|---|---|
| **Repetition** | How similar consecutive feature vectors are (high = signal stuck in a loop) |
| **Excitation** | Magnitude of recent signal amplitude changes |
| **Diversity** | Variance across the recent feature space |

**Suppression mode** activates when repetition exceeds the suppression threshold — it dampens repeated false alarm patterns.

**Exploration mode** activates when diversity drops below the exploration threshold — it amplifies sensitivity to catch subtle pre-ictal changes.

---

## EEG Band Definitions

| Band | Frequency Range | Association |
|---|---|---|
| Delta (δ) | 0.5 – 4 Hz | Deep sleep, pathological slowing |
| Theta (θ) | 4 – 8 Hz | Drowsiness, pre-ictal activity |
| Alpha (α) | 8 – 13 Hz | Relaxed wakefulness, occipital |
| Beta (β) | 13 – 30 Hz | Active cognition, motor areas |
| Gamma (γ) | 30+ Hz | High cognitive load, seizure onset |

---

## Seizure Risk Labels

| Label | Risk Score | Meaning |
|---|---|---|
| **NORMAL** | 0.00 – 0.40 | Inter-ictal baseline activity |
| **WARNING** | 0.40 – 0.70 | Pre-ictal features rising |
| **SEIZURE RISK** | 0.70 – 1.00 | Ictal pattern detected |

---

## Performance Metrics

- **Accuracy** — frame-level prediction accuracy vs. ground-truth label
- **False Positive Rate** — percentage of normal frames incorrectly flagged as seizure
- **Stability Score** — PSFA diversity index averaged over recent history
- **Confusion Matrix** — 3×3 breakdown of Normal / Warning / Seizure predictions

---

## Anti-Flicker Architecture (v4.0)

All Plotly charts use `uirevision="constant"` and `displayModeBar=False` to prevent toolbar-induced flickering on refresh. The 2D brain map and 3D neural network use pure HTML5 Canvas with `requestAnimationFrame` rendering, completely decoupled from Streamlit's rerun cycle.

---

## License

MIT License. See `LICENSE` for details.

---

## Acknowledgements

- EEG dataset: [Bonn University Epilepsy Group](https://www.ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads/)
- 10-20 electrode placement system: International Federation of Clinical Neurophysiology
- Dashboard framework: [Streamlit](https://streamlit.io)
