"""
NeuroGuard — Real-Time EEG Signal Monitoring
Adaptive Seizure Risk Prediction · PSFA Optimization Engine
Anti-flicker v4.0 — Full rewrite for stable rendering
"""
from streamlit_autorefresh import st_autorefresh
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import time
import os
import warnings
from collections import deque

warnings.filterwarnings("ignore")

# ─── PAGE CONFIG — MUST BE FIRST ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroGuard · EEG Monitor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL CSS — COMPLETE, ALL CLASSES DEFINED ──────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');

/* ─── GLOBAL RESET ─── */
* { box-sizing: border-box; }

.block-container {
    padding-top: 1.8rem !important;   /* increased from 0.5rem */
    padding-bottom: 0rem !important;
    max-width: 100% !important;
}

section.main > div { 
    padding-top: 0.5rem !important;   /* was 0 → causing clipping */
}
div[data-testid="stVerticalBlock"] > div { margin-bottom: 0.25rem !important; }
.stMarkdown p { margin: 0 !important; }
.element-container { margin-bottom: 0.15rem !important; }
div[data-testid="column"] { padding: 0.2rem !important; }
h1, h2, h3 { margin: 0 !important; }
hr { margin: 4px 0 !important; }

/* ─── KPI CARDS ─── */
.ng-card {
    height: 110px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background: #060c1a;
    border: 1px solid #0d1e3a;
    border-top: 2px solid var(--top-accent, #00d4ff);
    border-radius: 4px;
    padding: 10px 14px;
    font-family: 'Share Tech Mono', monospace;
    transition: border-color 0.3s ease;
}
.ng-label {
    font-size: 9px;
    color: #3a5470;
    letter-spacing: 2px;
    margin-bottom: 4px;
    font-family: 'Share Tech Mono', monospace;
}
.ng-value {
    font-size: 26px;
    font-weight: 900;
    font-family: 'Orbitron', monospace;
    letter-spacing: 2px;
    line-height: 1;
    margin-bottom: 4px;
}
.ng-sub {
    font-size: 9px;
    color: #3a5470;
    letter-spacing: 1px;
    font-family: 'Share Tech Mono', monospace;
    display: flex;
    align-items: center;
    gap: 4px;
}

/* Risk level colors */
.c-normal  { color: #00ff88; }
.c-warning { color: #ffaa00; }
.c-high    { color: #ff2d5e; }

/* ─── STATUS DOTS ─── */
.sdot {
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
}
.sdot-green { background: #00ff88; box-shadow: 0 0 6px #00ff88; animation: pulse-g 2s infinite; }
.sdot-amber { background: #ffaa00; box-shadow: 0 0 6px #ffaa00; animation: pulse-a 2s infinite; }
.sdot-red   { background: #ff2d5e; box-shadow: 0 0 6px #ff2d5e; animation: pulse-r 1s infinite; }

@keyframes pulse-g { 0%,100%{opacity:1} 50%{opacity:0.5} }
@keyframes pulse-a { 0%,100%{opacity:1} 50%{opacity:0.6} }
@keyframes pulse-r { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* ─── PSFA ENGINE PANEL ─── */
.psfa-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 0;
    border-bottom: 1px solid #0d1e3a;
    font-family: 'Share Tech Mono', monospace;
}
.psfa-k {
    font-size: 9px;
    color: #3a5470;
    letter-spacing: 1.5px;
}
.psfa-v {
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1px;
}

/* ─── LED STRIP ─── */
.led-strip {
    display: flex;
    gap: 3px;
    flex-wrap: nowrap;
    margin-top: 4px;
}
.led {
    width: 12px; height: 6px;
    border-radius: 1px;
}
.led-on  { background: #00d4ff; box-shadow: 0 0 4px #00d4ff55; }
.led-off { background: #0d1e3a; }

/* ─── ALERT FEED ─── */
.alert-item {
    font-family: 'Share Tech Mono', monospace;
    font-size: 9px;
    padding: 4px 8px;
    border-radius: 2px;
    margin-bottom: 3px;
    letter-spacing: 0.5px;
    border-left: 2px solid transparent;
    background: rgba(13,30,58,0.5);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.al-red   { color: #ff2d5e; border-left-color: #ff2d5e; background: rgba(255,45,94,0.06); }
.al-amber { color: #ffaa00; border-left-color: #ffaa00; background: rgba(255,170,0,0.06); }
.al-cyan  { color: #00d4ff; border-left-color: #00d4ff; background: rgba(0,212,255,0.06); }
.al-green { color: #00ff88; border-left-color: #00ff88; background: rgba(0,255,136,0.06); }

/* ─── DIVIDER SPACING ─── */
.ng-div { height: 6px; }

/* ─── SIDEBAR STYLES ─── */
.css-18e3th9 { padding-top: 0rem !important; }

/* ─── PREVENT LAYOUT JUMPS ─── */
[data-testid="stVerticalBlock"] > div { transition: none !important; }

/* Plotly chart containers — fixed height prevents reflow */
.js-plotly-plot { 
    contain: layout style;
}

/* Remove extra iframe borders */
iframe { border: none !important; }

/* Streamlit button styles */
.stButton > button {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    background: #060c1a !important;
    border: 1px solid #0d1e3a !important;
    color: #3a5470 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    border-color: #00d4ff !important;
    color: #00d4ff !important;
    background: rgba(0,212,255,0.05) !important;
}
</style>
""", unsafe_allow_html=True)

# ─── CORE IMPORTS ─────────────────────────────────────────────────────────────
from core.signal_processor  import SignalProcessor
from core.psfa_optimizer    import PSFAOptimizer
from core.seizure_predictor import SeizurePredictor
from core.eeg_loader        import SimulatedEEGLoader, RealEEGLoader
from core.metrics_tracker   import MetricsTracker

# ─── SESSION STATE ────────────────────────────────────────────────────────────
def _init_state():
    defs = dict(
        running          = False,
        initialized      = False,
        iteration        = 0,
        eeg_history      = deque(maxlen=700),
        risk_history     = deque(maxlen=300),
        psfa_history     = deque(maxlen=300),
        band_history     = {b: deque(maxlen=300) for b in ["delta","theta","alpha","beta","gamma"]},
        alerts           = deque(maxlen=40),
        metrics          = MetricsTracker(),
        loader           = None,
        processor        = SignalProcessor(),
        psfa             = PSFAOptimizer(),
        model            = None,
        phase            = "normal",
        pred_label       = 0,
        current_fv       = np.zeros(13),
        psfa_state       = dict(repetition=0.0, excitation=0.0, diversity=1.0,
                                suppression=False, exploration=False),
        confusion        = np.zeros((3,3), dtype=int),
        fp_normal        = deque(maxlen=200),
        fp_psfa          = deque(maxlen=200),
        dataset_path     = "",
        use_real         = False,
        speed            = 0.06,
        rep_thresh       = 0.70,
        exp_thresh       = 0.30,
        window_size      = 256,
        transition_matrix   = np.zeros((3,3)),
        prev_state          = None,
        transition_history  = [],
        ui_refresh = 3.0,  # seconds
    )
    for k, v in defs.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
ss = st.session_state

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:22px 0 14px;">
      <div style="font-family:'Orbitron',monospace;font-size:20px;color:#00d4ff;
                  letter-spacing:5px;font-weight:900;">
        NEURO<span style="color:#00ff88">GUARD</span>
      </div>
      <div style="font-family:'Share Tech Mono';font-size:9px;color:#3a5470;
                  letter-spacing:3px;margin-top:3px;">
        EEG · PSFA ADAPTIVE MONITOR · v4.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<span style="font-family:Share Tech Mono;font-size:10px;color:#3a5470;letter-spacing:2px;">DATA SOURCE</span>', unsafe_allow_html=True)
    use_real = st.checkbox("Real Dataset (Bonn University)", value=ss.use_real, key="cb_real")
    ss.use_real = use_real

    if use_real:
        dp = st.text_input("Dataset Root Path", value=ss.dataset_path,
                           placeholder=r"C:\datasets\bonn_eeg", key="ti_path")
        ss.dataset_path = dp
    else:
        st.markdown('<div style="font-family:Share Tech Mono;font-size:10px;color:#00ff88;padding:4px 0;">◉ SYNTHETIC EEG SIMULATION</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    st.markdown('<span style="font-family:Share Tech Mono;font-size:10px;color:#3a5470;letter-spacing:2px;">ACQUISITION</span>', unsafe_allow_html=True)
    ss.ui_refresh = st.slider(
    "UI Refresh Interval (s)",
    0.5,
    5.0,
    float(ss.get("ui_refresh", 3.0)),  # ✅ always float
    0.5
)
    ss.window_size = st.selectbox("Window size (samples)", [128, 256, 512], index=1, key="sel_win")

    st.markdown('<span style="font-family:Share Tech Mono;font-size:10px;color:#3a5470;letter-spacing:2px;">PSFA PARAMETERS</span>', unsafe_allow_html=True)
    ss.rep_thresh  = st.slider("Suppression threshold", 0.30, 0.95, ss.rep_thresh, 0.05, key="sl_rep")
    ss.exp_thresh  = st.slider("Exploration threshold", 0.05, 0.60, ss.exp_thresh, 0.05, key="sl_exp")

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    start_btn = c1.button("▶ START", use_container_width=True, disabled=ss.running,     key="btn_start")
    stop_btn  = c2.button("■ STOP",  use_container_width=True, disabled=not ss.running, key="btn_stop")
    reset_btn = st.button("↺ RESET ALL", use_container_width=True, key="btn_reset")

    if start_btn and not ss.running:
        if not ss.initialized:
            with st.spinner("Initializing system..."):
                try:
                    if ss.use_real and ss.dataset_path and os.path.exists(ss.dataset_path):
                        loader = RealEEGLoader(ss.dataset_path, window=ss.window_size)
                        model  = SeizurePredictor(loader=loader, simulated=False)
                    else:
                        loader = SimulatedEEGLoader(window=ss.window_size)
                        model  = SeizurePredictor(loader=loader, simulated=True)
                    ss.loader      = loader
                    ss.model       = model
                    ss.processor   = SignalProcessor()
                    ss.psfa        = PSFAOptimizer()
                    ss.initialized = True
                except Exception as e:
                    st.error(f"Init failed: {e}")
        ss.running = True

    if stop_btn:
        ss.running = False

    if reset_btn:
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    status  = "ACQUIRING" if ss.running else "STANDBY"
    dot_cls = "sdot-green" if ss.running else "sdot-amber"
    st.markdown(f"""
    <div style="text-align:center;padding:4px 0;">
      <div style="font-family:'Share Tech Mono';font-size:11px;color:#3a5470;">
        <span class="sdot {dot_cls}"></span>
        STATUS: <span style="color:#00d4ff">{status}</span>
      </div>
      <div style="font-family:'Share Tech Mono';font-size:10px;color:#1e3450;margin-top:3px;">
        FRAME: <span style="color:#3a5470">{ss.iteration:07d}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="display:flex;align-items:center;gap:16px;padding:10px 20px;
     background:linear-gradient(90deg,rgba(0,212,255,0.06),transparent,rgba(139,92,246,0.04));
     border-bottom:1px solid #0d1e3a;margin-bottom:6px;border-radius:4px;">
  <div>
    <div style="font-family:'Orbitron',monospace;font-size:20px;font-weight:900;
                color:#00d4ff;letter-spacing:4px;">🧠 NEUROGUARD</div>
    <div style="font-family:'Share Tech Mono';font-size:10px;color:#3a5470;
                letter-spacing:2px;margin-top:2px;">
      REAL-TIME EEG · PSFA ADAPTIVE MONITORING · SEIZURE RISK PREDICTION
    </div>
  </div>
  <div style="margin-left:auto;text-align:right;">
    <div style="font-family:'Share Tech Mono';font-size:10px;color:#3a5470;">{time.strftime('%Y-%m-%d  %H:%M:%S')}</div>
    <div style="font-family:'Share Tech Mono';font-size:10px;color:#3a5470;margin-top:2px;">
      FS: 173.61 Hz · CH: 01 · WIN: {ss.window_size}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── PROCESS ONE FRAME ────────────────────────────────────────────────────────
def _run_step():
    win, label, phase = ss.loader.next_window()
    fv    = ss.processor.extract_features(win)
    amp   = float(np.max(np.abs(win)))
    state = ss.psfa.update(fv, amp, rep_thresh=ss.rep_thresh, exp_thresh=ss.exp_thresh)
    pred  = ss.model.predict(fv, state)

    for s in win:
        ss.eeg_history.append(float(s))

    risk_base = {0: 0.08, 1: 0.52, 2: 0.94}[pred]
    risk = risk_base * (1.12 if state["suppression"] else 1.0)
    risk = risk * (0.88 if state["exploration"]  else 1.0)
    risk = float(np.clip(risk, 0.0, 1.0))
    ss.risk_history.append(risk)

    ss.psfa_history.append({"rep": state["repetition"],
                             "exc": state["excitation"],
                             "div": state["diversity"]})

    bands = ss.processor.get_band_powers(win)
    for b, v in bands.items():
        ss.band_history[b].append(v)

    ts = time.strftime("%H:%M:%S")
    if pred == 2:
        ss.alerts.appendleft(f"[{ts}] 🚨 SEIZURE RISK — ictal pattern detected")
    elif pred == 1:
        ss.alerts.appendleft(f"[{ts}] ⚡ WARNING — pre-ictal features rising")
    if state["suppression"]:
        ss.alerts.appendleft(f"[{ts}] ⚠ REPETITION HIGH — suppression ON (rep={state['repetition']:.2f})")
    if state["exploration"]:
        ss.alerts.appendleft(f"[{ts}] 🔄 DIVERSITY LOW — exploration mode (div={state['diversity']:.2f})")

    ss.metrics.update(pred, label, state)
    ss.confusion[label][pred] += 1

    ss.fp_normal.append(1 if (pred == 2 and label != 2) else 0)
    ss.fp_psfa.append(  1 if (pred == 2 and label != 2 and not state["suppression"]) else 0)

    # Transition tracking
    if ss.prev_state is not None:
        ss.transition_matrix[ss.prev_state][pred] += 1
        ss.transition_history.append((ss.prev_state, pred))
    ss.prev_state = pred
    ss.transition_history = ss.transition_history[-60:]

    ss.phase      = phase
    ss.pred_label = pred
    ss.current_fv = fv
    ss.psfa_state = state
    ss.iteration += 1


if ss.running and ss.model is not None:
    try:
        steps_per_refresh = max(1, int(ss.ui_refresh / ss.speed))

        for _ in range(steps_per_refresh):
            _run_step()

    except Exception as e:
        ss.alerts.appendleft(
            f"[{time.strftime('%H:%M:%S')}] ⚠ STEP ERROR: {e}"
        )

# ─── DERIVED VALUES ───────────────────────────────────────────────────────────
pred = ss.pred_label
ps   = ss.psfa_state
m    = ss.metrics

_rl = {
    0: ("NORMAL",      "c-normal",  "sdot-green"),
    1: ("WARNING",     "c-warning", "sdot-amber"),
    2: ("SEIZURE RISK","c-high",    "sdot-red"),
}
rl_text, rl_cls, rl_dot = _rl[pred]
cur_risk = list(ss.risk_history)[-1] if ss.risk_history else 0.0
top_col  = {0:"#00ff88", 1:"#ffaa00", 2:"#ff2d5e"}[pred]

_phase_col = {"normal":"#00ff88","preictal":"#ffaa00","ictal":"#ff2d5e"}
line_col   = _phase_col.get(ss.phase, "#00d4ff")

# ─── PLOTLY HELPERS ───────────────────────────────────────────────────────────
def _base_layout(**kw):
    return dict(
        paper_bgcolor="#060c1a",
        plot_bgcolor ="#03060f",
        font=dict(family="Share Tech Mono", color="#3a5470", size=9),
        **kw,
    )

def _ax(title=""):
    return dict(title=title, gridcolor="#0d1e3a", zerolinecolor="#0d1e3a",
                zerolinewidth=1, tickcolor="#0d1e3a")

def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

# ─── PLOTLY CONFIG (disables toolbar flickering) ──────────────────────────────
CHART_CFG = {
    "staticPlot": False,
    "displayModeBar": False,   # ← hides the hover toolbar that causes flicker
    "responsive": True,
    "scrollZoom": False,
}

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 1 — KPI CARDS
# ═══════════════════════════════════════════════════════════════════════════════
k1, k2, k3, k4, k5, k6 = st.columns([2.2, 1.2, 1.2, 1.2, 1.2, 1.2])

with k1:
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:{top_col};">
      <div class="ng-label">CURRENT RISK LEVEL</div>
      <div class="ng-value {rl_cls}">{rl_text}</div>
      <div class="ng-sub">
        <span class="sdot {rl_dot}"></span>
        Risk Score: {cur_risk:.3f} &nbsp;·&nbsp; Phase: {ss.phase.upper()}
      </div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:#00d4ff;">
      <div class="ng-label">ACCURACY</div>
      <div class="ng-value" style="color:#00d4ff">{m.accuracy():.1f}<span style="font-size:15px">%</span></div>
      <div class="ng-sub">N = {m.total} frames</div>
    </div>""", unsafe_allow_html=True)

with k3:
    fpr_col = "#ff2d5e" if m.false_positive_rate() > 20 else "#ffaa00"
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:{fpr_col};">
      <div class="ng-label">FALSE POS. RATE</div>
      <div class="ng-value" style="color:{fpr_col}">{m.false_positive_rate():.1f}<span style="font-size:15px">%</span></div>
      <div class="ng-sub">PSFA-adjusted</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:#8b5cf6;">
      <div class="ng-label">STABILITY</div>
      <div class="ng-value" style="color:#8b5cf6">{m.stability_score():.3f}</div>
      <div class="ng-sub">PSFA diversity index</div>
    </div>""", unsafe_allow_html=True)

with k5:
    rep_c = "#ff2d5e" if ps["suppression"] else "#00d4ff"
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:{rep_c};">
      <div class="ng-label">REPETITION</div>
      <div class="ng-value" style="color:{rep_c}">{ps['repetition']:.3f}</div>
      <div class="ng-sub">{'⚠ SUPPRESSION ON' if ps['suppression'] else 'nominal'}</div>
    </div>""", unsafe_allow_html=True)

with k6:
    div_c = "#00ff88" if ps["exploration"] else "#00d4ff"
    st.markdown(f"""
    <div class="ng-card" style="--top-accent:{div_c};">
      <div class="ng-label">DIVERSITY</div>
      <div class="ng-value" style="color:{div_c}">{ps['diversity']:.3f}</div>
      <div class="ng-sub">{'🔄 EXPLORATION ON' if ps["exploration"] else 'stable'}</div>
    </div>""", unsafe_allow_html=True)

st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 2 — EEG WAVEFORM + GAUGE
# Key anti-flicker: uirevision="constant" on ALL charts + displayModeBar=False
# ═══════════════════════════════════════════════════════════════════════════════
r2a, r2b = st.columns([3.2, 1])

with r2a:
    eeg = list(ss.eeg_history)
    if eeg:
        t_eeg = np.arange(len(eeg)) / 173.61
        fig_eeg = go.Figure()
        if cur_risk > 0.5:
            fig_eeg.add_shape(
                type="rect", xref="paper", yref="y",
                x0=0, x1=1, y0=float(np.min(eeg)), y1=float(np.max(eeg)),
                fillcolor="rgba(255,45,94,0.03)", line=dict(width=0), layer="below"
            )
        fig_eeg.add_trace(go.Scatter(
            x=t_eeg, y=eeg, mode="lines",
            line=dict(color=line_col, width=1.2),
            fill="tozeroy", fillcolor=_rgba(line_col, 0.06),
        ))
        fig_eeg.update_layout(
            **_base_layout(
                height=230,
                margin=dict(l=50, r=24, t=44, b=40),
                title=dict(text="EEG WAVEFORM — LIVE ACQUISITION",
                           font=dict(family="Orbitron", size=11, color="#3a5470")),
                uirevision="eeg_constant",
            ),
            xaxis=dict(**_ax("Time (s)"), uirevision="eeg_x"),
            yaxis=dict(**_ax("Amplitude (μV)"), uirevision="eeg_y"),
            showlegend=False,
        )
        st.plotly_chart(fig_eeg, use_container_width=True,
                        key="eeg_waveform", config=CHART_CFG)
    else:
        st.markdown("""
        <div style="height:230px;display:flex;align-items:center;justify-content:center;
             background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;">
          <div style="text-align:center;">
            <div style="font-family:'Orbitron';font-size:13px;color:#0d1e3a;letter-spacing:4px;">── AWAITING SIGNAL ──</div>
            <div style="font-family:'Share Tech Mono';font-size:10px;color:#1e3450;margin-top:8px;letter-spacing:2px;">PRESS ▶ START IN SIDEBAR</div>
          </div>
        </div>""", unsafe_allow_html=True)

with r2b:
    fig_g = go.Figure(go.Indicator(
        mode="gauge+number",
        value=cur_risk * 100,
        title=dict(text="SEIZURE RISK", font=dict(family="Orbitron", size=10, color="#3a5470")),
        number=dict(font=dict(family="Orbitron", size=22, color=line_col), suffix="%"),
        gauge=dict(
            axis=dict(range=[0,100], tickcolor="#0d1e3a", tickfont=dict(size=8)),
            bar=dict(color=line_col, thickness=0.28),
            bgcolor="#03060f",
            borderwidth=1, bordercolor="#0d1e3a",
            steps=[
                dict(range=[0,  40], color="rgba(0,255,136,0.06)"),
                dict(range=[40, 70], color="rgba(255,170,0,0.06)"),
                dict(range=[70,100], color="rgba(255,45,94,0.07)"),
            ],
            threshold=dict(line=dict(color="#ff2d5e", width=2), thickness=0.75, value=70),
        ),
    ))
    fig_g.update_layout(
        paper_bgcolor="#060c1a",
        font=dict(color="#3a5470"),
        height=230,
        margin=dict(l=20, r=20, t=44, b=20),
        uirevision="gauge_constant",
    )
    st.plotly_chart(fig_g, use_container_width=True,
                    key="risk_gauge", config=CHART_CFG)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 3 — RISK TIMELINE + 3D PSFA + CORTICAL STATE NETWORK
# ═══════════════════════════════════════════════════════════════════════════════
r3a, r3b, r3c = st.columns([2.1, 2.1, 1.2], gap="small")

with r3a:
    risk_data = list(ss.risk_history)
    if risk_data:
        x = list(range(len(risk_data)))
        fig_tl = go.Figure()
        fig_tl.add_trace(go.Scatter(
            x=x, y=risk_data, mode="lines",
            line=dict(color="#00d4ff", width=1.5),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.1)",
        ))
        fig_tl.update_layout(
            **_base_layout(height=250, margin=dict(l=40, r=20, t=40, b=40)),
            uirevision="timeline_constant",
            xaxis=dict(showgrid=False, range=[max(0, len(x)-100), len(x)],
                       uirevision="tl_x"),
            yaxis=dict(range=[0, 1.1], gridcolor="#0d1e3a", uirevision="tl_y"),
            showlegend=False,
            title=dict(text="RISK TIMELINE",
                       font=dict(family="Orbitron", size=11, color="#3a5470")),
        )
        st.plotly_chart(fig_tl, use_container_width=True,
                        key="risk_timeline", config=CHART_CFG)

with r3b:
    psfa_hist = list(ss.psfa_history)
    if len(psfa_hist) >= 2:
        reps = [p["rep"] for p in psfa_hist]
        excs = [p["exc"] for p in psfa_hist]
        divs = [p["div"] for p in psfa_hist]
        fig_3d = go.Figure(data=[go.Scatter3d(
            x=reps, y=excs, z=divs,
            mode='lines+markers',
            marker=dict(size=2, color=reps, colorscale='Viridis'),
            line=dict(color='#00d4ff', width=2),
        )])
        fig_3d.update_layout(
            **_base_layout(height=250, margin=dict(l=0, r=0, t=30, b=0)),
            uirevision="psfa3d_constant",
            scene=dict(
                xaxis_title='Rep', yaxis_title='Exc', zaxis_title='Div',
                xaxis=dict(backgroundcolor="#03060f", gridcolor="#0d1e3a", showbackground=True),
                yaxis=dict(backgroundcolor="#03060f", gridcolor="#0d1e3a", showbackground=True),
                zaxis=dict(backgroundcolor="#03060f", gridcolor="#0d1e3a", showbackground=True),
            ),
            title=dict(text="PSFA STATE SPACE",
                       font=dict(family="Orbitron", size=11, color="#3a5470")),
        )
        st.plotly_chart(fig_3d, use_container_width=True,
                        key="psfa_3d", config=CHART_CFG)

with r3c:
    labels_map = {0: "Normal", 1: "Warning", 2: "Seizure"}
    colors     = ["#00ff88", "#ffaa00", "#ff2d5e"]
    angle      = np.linspace(0, 2*np.pi, 4)[:-1]
    radius     = 0.38
    node_x     = [0.5 + radius*np.cos(a) for a in angle]
    node_y     = [0.5 + radius*np.sin(a) for a in angle]

    fig_net = go.Figure()

    th_hist = ss.transition_history
    for idx, (i, j) in enumerate(th_hist):
        alpha = (idx + 1) / max(len(th_hist), 1)
        rng = np.random.default_rng(idx)
        mid_x = (node_x[i] + node_x[j]) / 2 + 0.07 * rng.standard_normal()
        mid_y = (node_y[i] + node_y[j]) / 2 + 0.07 * rng.standard_normal()
        fig_net.add_trace(go.Scatter(
            x=[node_x[i], mid_x, node_x[j]],
            y=[node_y[i], mid_y, node_y[j]],
            mode='lines',
            line=dict(width=1.5 + alpha*4, color=f"rgba(0,212,255,{alpha:.2f})"),
            hoverinfo='none', showlegend=False,
        ))

    for i in range(3):
        is_current = (i == pred)
        fig_net.add_trace(go.Scatter(
            x=[node_x[i]], y=[node_y[i]],
            mode='markers+text',
            marker=dict(
                size=38 if is_current else 26,
                color=colors[i],
                line=dict(width=3 if is_current else 1,
                          color="white" if is_current else colors[i]),
            ),
            text=[labels_map[i]],
            textposition="bottom center",
            textfont=dict(color="#3a5470", family="Share Tech Mono", size=8),
            hoverinfo='text', showlegend=False,
        ))

    theta_c = np.linspace(0, 2*np.pi, 100)
    fig_net.add_trace(go.Scatter(
        x=0.5 + radius*np.cos(theta_c),
        y=0.5 + radius*np.sin(theta_c),
        mode='lines',
        line=dict(color="rgba(0,212,255,0.12)", width=1),
        hoverinfo='none', showlegend=False,
    ))

    fig_net.update_layout(
        **_base_layout(height=250, margin=dict(l=10, r=10, t=40, b=10)),
        uirevision="net_constant",
        title=dict(text="🧠 CORTICAL STATE LOOP",
                   font=dict(family="Orbitron", size=11, color="#3a5470")),
        xaxis=dict(visible=False, range=[0,1]),
        yaxis=dict(visible=False, range=[0,1]),
    )
    st.plotly_chart(fig_net, use_container_width=True,
                    key="cortical_net", config=CHART_CFG)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 4 — SPECTROGRAM + FP COMPARISON + CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
r4a, r4b, r4c = st.columns([2.1, 1.8, 1.5])

with r4a:
    eeg_list = list(ss.eeg_history)
    if len(eeg_list) >= 512:
        f2, t2, Sxx = ss.processor.spectrogram(np.array(eeg_list[-512:]))
        Sxx_db = 10 * np.log10(Sxx + 1e-12)
        fig_sp = go.Figure(go.Heatmap(
            z=Sxx_db, x=t2, y=f2,
            colorscale=[[0,"#03060f"],[0.2,"#0d1e3a"],[0.5,"#8b5cf6"],
                        [0.8,"#00d4ff"],[1,"#ff2d5e"]],
            showscale=True,
            colorbar=dict(
                title=dict(text="dB", font=dict(size=8, family="Share Tech Mono", color="#3a5470")),
                tickfont=dict(size=7, family="Share Tech Mono", color="#3a5470"),
                thickness=7,
            ),
        ))
        fig_sp.update_layout(
            **_base_layout(height=230, margin=dict(l=50, r=60, t=44, b=40),
                title=dict(text="SPECTROGRAM — TIME-FREQUENCY",
                           font=dict(family="Orbitron", size=11, color="#3a5470")),
                uirevision="spectrogram_constant",
            ),
            xaxis=dict(title="Time (s)", color="#3a5470", uirevision="spec_x"),
            yaxis=dict(title="Freq (Hz)", color="#3a5470", uirevision="spec_y"),
        )
        st.plotly_chart(fig_sp, use_container_width=True,
                        key="spectrogram", config=CHART_CFG)
    else:
        st.markdown('<div style="height:230px;background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;display:flex;align-items:center;justify-content:center;"><span style="font-family:Share Tech Mono;font-size:10px;color:#1e3450;letter-spacing:2px;">SPECTROGRAM — ACCUMULATING...</span></div>', unsafe_allow_html=True)

with r4b:
    nfp = list(ss.fp_normal)
    pfp = list(ss.fp_psfa)
    if len(nfp) >= 5:
        x_fp = list(range(len(nfp)))
        fig_fp = go.Figure()
        fig_fp.add_trace(go.Scatter(
            x=x_fp, y=np.cumsum(nfp), name="Without PSFA",
            line=dict(color="#ff2d5e", width=1.4, dash="dot"),
            fill="tozeroy", fillcolor="rgba(255,45,94,0.04)",
        ))
        fig_fp.add_trace(go.Scatter(
            x=x_fp, y=np.cumsum(pfp), name="With PSFA",
            line=dict(color="#00ff88", width=1.4),
            fill="tozeroy", fillcolor="rgba(0,255,136,0.04)",
        ))
        fig_fp.update_layout(
            **_base_layout(height=230, margin=dict(l=50, r=24, t=44, b=40),
                title=dict(text="COMPARISON: FALSE POSITIVES",
                           font=dict(family="Orbitron", size=11, color="#3a5470")),
                uirevision="fp_constant",
            ),
            xaxis=dict(**_ax("Frame"), uirevision="fp_x"),
            yaxis=dict(**_ax("Cumulative FP"), uirevision="fp_y"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=9)),
        )
        st.plotly_chart(fig_fp, use_container_width=True,
                        key="fp_comparison", config=CHART_CFG)
    else:
        st.markdown('<div style="height:230px;background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;display:flex;align-items:center;justify-content:center;"><span style="font-family:Share Tech Mono;font-size:10px;color:#1e3450;letter-spacing:2px;">COMPARISON — ACCUMULATING...</span></div>', unsafe_allow_html=True)

with r4c:
    cm = ss.confusion
    if cm.sum() > 0:
        labels_cm = ["Normal", "Warning", "Seizure"]
        row_sums  = cm.sum(axis=1, keepdims=True)
        cm_norm   = cm.astype(float) / (row_sums + 1e-10)
        fig_cm = go.Figure(go.Heatmap(
            z=cm_norm, x=labels_cm, y=labels_cm,
            colorscale=[[0,"#03060f"],[0.5,"#0d1e3a"],[1,"#00d4ff"]],
            showscale=False,
            text=cm, texttemplate="%{text}",
            textfont=dict(family="Share Tech Mono", size=11, color="#ffffff"),
        ))
        fig_cm.update_layout(
            **_base_layout(height=230, margin=dict(l=60, r=24, t=44, b=60),
                title=dict(text="CONFUSION MATRIX",
                           font=dict(family="Orbitron", size=11, color="#3a5470")),
                uirevision="confusion_constant",
            ),
            xaxis=dict(title="Predicted", color="#3a5470"),
            yaxis=dict(title="Actual",    color="#3a5470"),
        )
        st.plotly_chart(fig_cm, use_container_width=True,
                        key="confusion_matrix", config=CHART_CFG)
    else:
        st.markdown('<div style="height:230px;background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;display:flex;align-items:center;justify-content:center;"><span style="font-family:Share Tech Mono;font-size:10px;color:#1e3450;letter-spacing:2px;">CONFUSION MATRIX — NO DATA</span></div>', unsafe_allow_html=True)

st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 5 — PSFA ENGINE STATUS + ALERT FEED + FEATURE RADAR
# ═══════════════════════════════════════════════════════════════════════════════
r5a, r5b, r5c = st.columns([1.1, 1.6, 1.8])

with r5a:
    n_led  = int(ps["diversity"] * 10)
    leds   = "".join(
        f'<div class="led {"led-on" if i < n_led else "led-off"}"></div>'
        for i in range(10)
    )
    rep_c2 = "#ff2d5e" if ps["suppression"] else "#00d4ff"
    div_c2 = "#00ff88" if ps["exploration"] else "#8b5cf6"

    st.markdown(f"""
    <div style="background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;
                padding:16px;height:250px;">
      <div style="font-family:'Orbitron';font-size:10px;color:#3a5470;
                  letter-spacing:2px;margin-bottom:14px;">PSFA ENGINE</div>
      <div class="psfa-row">
        <span class="psfa-k">REPETITION</span>
        <span class="psfa-v" style="color:{rep_c2}">{ps['repetition']:.4f}</span>
      </div>
      <div class="psfa-row">
        <span class="psfa-k">EXCITATION</span>
        <span class="psfa-v" style="color:#ffaa00">{ps['excitation']:.4f}</span>
      </div>
      <div class="psfa-row">
        <span class="psfa-k">DIVERSITY</span>
        <span class="psfa-v" style="color:{div_c2}">{ps['diversity']:.4f}</span>
      </div>
      <div class="psfa-row">
        <span class="psfa-k">SUPPRESS</span>
        <span class="psfa-v" style="color:{'#ff2d5e' if ps['suppression'] else '#1e3450'}">
          {'● ON' if ps['suppression'] else '○ OFF'}
        </span>
      </div>
      <div class="psfa-row" style="border:none;">
        <span class="psfa-k">EXPLORE</span>
        <span class="psfa-v" style="color:{'#00ff88' if ps['exploration'] else '#1e3450'}">
          {'● ON' if ps['exploration'] else '○ OFF'}
        </span>
      </div>
      <div style="margin-top:12px;">
        <div style="font-family:'Share Tech Mono';font-size:9px;color:#3a5470;
                    margin-bottom:5px;letter-spacing:1px;">DIVERSITY BAR</div>
        <div class="led-strip">{leds}</div>
      </div>
    </div>""", unsafe_allow_html=True)

with r5b:
    alerts = list(ss.alerts)
    html_a = """
    <div style="background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;
                padding:14px;height:250px;overflow:hidden;">
      <div style="font-family:'Orbitron';font-size:10px;color:#3a5470;
                  letter-spacing:2px;margin-bottom:10px;">ALERT FEED</div>
    """
    if alerts:
        for a in alerts[:9]:
            if "🚨" in a or "SEIZURE" in a:
                cls = "al-red"
            elif "⚠" in a or "WARNING" in a or "⚡" in a:
                cls = "al-amber"
            elif "🔄" in a:
                cls = "al-cyan"
            else:
                cls = "al-green"
            html_a += f'<div class="alert-item {cls}">{a}</div>'
    else:
        html_a += '<div style="font-family:Share Tech Mono;font-size:10px;color:#1e3450;text-align:center;padding-top:50px;letter-spacing:2px;">── NO ALERTS ──</div>'
    html_a += "</div>"
    st.markdown(html_a, unsafe_allow_html=True)

with r5c:
    fv = ss.current_fv
    if fv is not None and np.any(fv != 0):
        feat_names = ["Mean","Variance","Delta","Theta","Alpha","Beta",
                      "Gamma","SpEntropy","Mobility","Complexity","MAD","Peak","RMS"]
        fv_show = fv[:len(feat_names)]
        fv_min, fv_max = fv_show.min(), fv_show.max()
        fv_norm = (fv_show - fv_min) / (fv_max - fv_min + 1e-10)

        fig_rad = go.Figure(go.Scatterpolar(
            r=list(fv_norm) + [fv_norm[0]],
            theta=feat_names + [feat_names[0]],
            fill="toself",
            line=dict(color="#00d4ff", width=1.4),
            fillcolor="rgba(0,212,255,0.07)",
        ))
        fig_rad.update_layout(
            title=dict(text="FEATURE VECTOR RADAR",
                       font=dict(family="Orbitron", size=11, color="#3a5470")),
            polar=dict(
                bgcolor="#03060f",
                radialaxis=dict(visible=True, range=[0,1], gridcolor="#0d1e3a",
                                color="#3a5470", tickfont=dict(size=7, family="Share Tech Mono")),
                angularaxis=dict(gridcolor="#0d1e3a", color="#3a5470",
                                 tickfont=dict(size=8, family="Share Tech Mono")),
            ),
            paper_bgcolor="#060c1a",
            font=dict(family="Share Tech Mono", color="#3a5470", size=8),
            height=260,
            margin=dict(l=28, r=28, t=44, b=20),
            showlegend=False,
            uirevision="radar_constant",
        )
        st.plotly_chart(fig_rad, use_container_width=True,
                        key="feature_radar", config=CHART_CFG)
    else:
        st.markdown('<div style="height:250px;background:#060c1a;border:1px solid #0d1e3a;border-radius:6px;display:flex;align-items:center;justify-content:center;"><span style="font-family:Share Tech Mono;font-size:10px;color:#1e3450;letter-spacing:2px;">FEATURE RADAR — INITIALIZING</span></div>', unsafe_allow_html=True)

st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 5.5 — 2D BRAIN MAP (EEG TOPOGRAPHY)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="font-family:'Orbitron',monospace;font-size:12px;color:#3a5470;
     letter-spacing:3px;margin-bottom:6px;padding-left:4px;">
  🧠 EEG TOPOGRAPHY — 2D BRAIN MAP
</div>
""", unsafe_allow_html=True)

# Collect latest band power values
_bmap = {}
for _b in ["delta","theta","alpha","beta","gamma"]:
    _h = ss.band_history[_b]
    _bmap[_b] = float(list(_h)[-1]) if _h else 0.0
_btotal = sum(_bmap.values()) or 1.0
_bnorm_map = {b: v / _btotal for b, v in _bmap.items()}

_risk_map  = float(cur_risk)
_phase_map = ss.phase

brain_map_html = f"""<!DOCTYPE html>
<html>
<head>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#03060f; font-family:'Share Tech Mono',monospace; overflow:hidden; }}
#wrap {{ display:flex; gap:12px; padding:10px; align-items:flex-start; }}
.band-row {{ display:flex; align-items:center; gap:8px; margin-bottom:10px; }}
.band-swatch {{ width:12px; height:12px; border-radius:2px; flex-shrink:0; }}
.band-label {{ font-size:9px; color:#3a5470; letter-spacing:1.5px; flex:1; }}
.band-val {{ font-size:11px; color:#00d4ff; font-weight:bold; letter-spacing:1px; min-width:48px; text-align:right; }}
.band-bar-bg {{ height:4px; background:#0d1e3a; border-radius:2px; margin-top:2px; }}
.band-bar-fill {{ height:4px; border-radius:2px; }}
#legend-title {{ font-size:9px; color:#3a5470; letter-spacing:2px; margin-bottom:12px; }}
#risk-indicator {{ margin-top:14px; padding-top:10px; border-top:1px solid #0d1e3a; }}
#risk-label {{ font-size:9px; color:#3a5470; letter-spacing:2px; margin-bottom:4px; }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="brainCanvas" width="340" height="360" style="flex-shrink:0;"></canvas>
  <div id="sidebar" style="flex:1;min-width:160px;">
    <div id="legend-title">BAND POWER MAPPING</div>
    <div class="band-row">
      <div class="band-swatch" style="background:#8b5cf6"></div>
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;">
          <span class="band-label">DELTA 0.5–4 Hz</span>
          <span class="band-val">{_bnorm_map['delta']*100:.1f}%</span>
        </div>
        <div class="band-bar-bg"><div class="band-bar-fill" style="background:#8b5cf6;width:{_bnorm_map['delta']*100:.1f}%"></div></div>
      </div>
    </div>
    <div class="band-row">
      <div class="band-swatch" style="background:#00d4ff"></div>
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;">
          <span class="band-label">THETA 4–8 Hz</span>
          <span class="band-val">{_bnorm_map['theta']*100:.1f}%</span>
        </div>
        <div class="band-bar-bg"><div class="band-bar-fill" style="background:#00d4ff;width:{_bnorm_map['theta']*100:.1f}%"></div></div>
      </div>
    </div>
    <div class="band-row">
      <div class="band-swatch" style="background:#00ff88"></div>
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;">
          <span class="band-label">ALPHA 8–13 Hz</span>
          <span class="band-val">{_bnorm_map['alpha']*100:.1f}%</span>
        </div>
        <div class="band-bar-bg"><div class="band-bar-fill" style="background:#00ff88;width:{_bnorm_map['alpha']*100:.1f}%"></div></div>
      </div>
    </div>
    <div class="band-row">
      <div class="band-swatch" style="background:#ffaa00"></div>
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;">
          <span class="band-label">BETA 13–30 Hz</span>
          <span class="band-val">{_bnorm_map['beta']*100:.1f}%</span>
        </div>
        <div class="band-bar-bg"><div class="band-bar-fill" style="background:#ffaa00;width:{_bnorm_map['beta']*100:.1f}%"></div></div>
      </div>
    </div>
    <div class="band-row">
      <div class="band-swatch" style="background:#ff2d5e"></div>
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;">
          <span class="band-label">GAMMA 30+ Hz</span>
          <span class="band-val">{_bnorm_map['gamma']*100:.1f}%</span>
        </div>
        <div class="band-bar-bg"><div class="band-bar-fill" style="background:#ff2d5e;width:{_bnorm_map['gamma']*100:.1f}%"></div></div>
      </div>
    </div>
    <div style="margin-top:10px;font-size:9px;color:#ffaa00;letter-spacing:1.5px;">
      DOMINANT: <span style="color:#00d4ff;font-weight:bold;">
      {max(_bnorm_map, key=_bnorm_map.get).upper()}
      </span>
    </div>
    <div id="risk-indicator">
      <div id="risk-label">CORTICAL STATE</div>
      <div style="font-size:14px;font-weight:bold;letter-spacing:2px;
           color:{'#ff2d5e' if _risk_map>0.6 else '#ffaa00' if _risk_map>0.35 else '#00ff88'};">
        {'SEIZURE RISK' if _risk_map > 0.6 else 'WARNING' if _risk_map > 0.35 else 'NORMAL'}
      </div>
    </div>
  </div>
</div>

<script>
(function(){{
  const BNORM = {{
    delta:{_bnorm_map['delta']:.4f}, theta:{_bnorm_map['theta']:.4f},
    alpha:{_bnorm_map['alpha']:.4f}, beta:{_bnorm_map['beta']:.4f},
    gamma:{_bnorm_map['gamma']:.4f},
  }};
  const RISK  = {_risk_map:.4f};
  const PHASE = "{_phase_map}";

  const canvas = document.getElementById('brainCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const CX = W/2, CY = H/2 - 10, R = 130;

  const electrodes = [
    {{name:'Fp1',rx:-0.23,ry:-0.87,region:'frontal'}},
    {{name:'Fp2',rx: 0.23,ry:-0.87,region:'frontal'}},
    {{name:'F7', rx:-0.72,ry:-0.50,region:'frontal'}},
    {{name:'F3', rx:-0.40,ry:-0.45,region:'frontal'}},
    {{name:'Fz', rx: 0.00,ry:-0.50,region:'frontal'}},
    {{name:'F4', rx: 0.40,ry:-0.45,region:'frontal'}},
    {{name:'F8', rx: 0.72,ry:-0.50,region:'frontal'}},
    {{name:'T3', rx:-0.95,ry: 0.00,region:'temporal'}},
    {{name:'C3', rx:-0.50,ry: 0.00,region:'central'}},
    {{name:'Cz', rx: 0.00,ry: 0.00,region:'central'}},
    {{name:'C4', rx: 0.50,ry: 0.00,region:'central'}},
    {{name:'T4', rx: 0.95,ry: 0.00,region:'temporal'}},
    {{name:'T5', rx:-0.72,ry: 0.52,region:'temporal'}},
    {{name:'P3', rx:-0.40,ry: 0.45,region:'parietal'}},
    {{name:'Pz', rx: 0.00,ry: 0.50,region:'parietal'}},
    {{name:'P4', rx: 0.40,ry: 0.45,region:'parietal'}},
    {{name:'T6', rx: 0.72,ry: 0.52,region:'temporal'}},
    {{name:'O1', rx:-0.25,ry: 0.88,region:'occipital'}},
    {{name:'O2', rx: 0.25,ry: 0.88,region:'occipital'}},
  ];

  const regionBand = {{
    frontal:  ['delta','theta','beta'],
    central:  ['alpha','beta','gamma'],
    temporal: ['theta','gamma'],
    parietal: ['alpha','beta'],
    occipital:['alpha','gamma'],
  }};

  const bandRGBA = {{
    delta:[139,92,246], theta:[0,212,255],
    alpha:[0,255,136],  beta:[255,170,0], gamma:[255,45,94],
  }};

  const offscreen = document.createElement('canvas');
  offscreen.width = W; offscreen.height = H;
  const off = offscreen.getContext('2d');

  function getElectrodeColor(el){{
    const bands = regionBand[el.region] || Object.keys(BNORM);
    let r=0,g=0,b=0,total=0;
    bands.forEach(bname => {{
      const pow = BNORM[bname] || 0;
      const c = bandRGBA[bname];
      r+=c[0]*pow; g+=c[1]*pow; b+=c[2]*pow; total+=pow;
    }});
    if(total>0){{r/=total;g/=total;b/=total;}}
    return [Math.round(r),Math.round(g),Math.round(b)];
  }}

  function getElectrodeValue(el){{
    const bands = regionBand[el.region] || Object.keys(BNORM);
    let val=0; bands.forEach(b=>val+=BNORM[b]||0);
    return val/bands.length;
  }}

  function toCanvas(rx,ry){{ return {{x:CX+rx*R, y:CY+ry*R}}; }}

  function drawHeatmap(){{
    const imgData = off.createImageData(W,H);
    const data = imgData.data;
    for(let py=0;py<H;py++){{
      for(let px=0;px<W;px++){{
        const dx=(px-CX)/R, dy=(py-CY)/R;
        if(Math.sqrt(dx*dx+dy*dy)>1.02) continue;
        let wSum=0,rc=0,gc=0,bc=0;
        electrodes.forEach(el=>{{
          const ep=toCanvas(el.rx,el.ry);
          const d=Math.sqrt((px-ep.x)**2+(py-ep.y)**2);
          const w=Math.exp(-(d*d)/(2*55*55));
          const col=getElectrodeColor(el);
          const val=getElectrodeValue(el);
          rc+=col[0]*w*val; gc+=col[1]*w*val; bc+=col[2]*w*val; wSum+=w*val;
        }});
        if(wSum>0){{rc/=wSum;gc/=wSum;bc/=wSum;}}
        const dist=Math.sqrt(dx*dx+dy*dy);
        const alpha=Math.round(Math.max(0,Math.min(1,(1.0-dist)*8))*180);
        const i=(py*W+px)*4;
        data[i]=Math.min(255,Math.round(rc));
        data[i+1]=Math.min(255,Math.round(gc));
        data[i+2]=Math.min(255,Math.round(bc));
        data[i+3]=alpha;
      }}
    }}
    off.putImageData(imgData,0,0);
  }}

  let t=0;
  function draw(){{
    t+=0.025;
    ctx.clearRect(0,0,W,H);
    ctx.beginPath(); ctx.ellipse(CX,CY,R+4,R+4,0,0,Math.PI*2);
    ctx.fillStyle='#060c1a'; ctx.fill();
    ctx.save();
    ctx.beginPath(); ctx.ellipse(CX,CY,R+2,R+2,0,0,Math.PI*2); ctx.clip();
    ctx.drawImage(offscreen,0,0);
    ctx.restore();
    ctx.beginPath(); ctx.ellipse(CX,CY,R+4,R+4,0,0,Math.PI*2);
    ctx.strokeStyle='#1e3450'; ctx.lineWidth=1.5; ctx.stroke();
    ctx.fillStyle='#0d1e3a';
    ctx.beginPath(); ctx.ellipse(CX-R-8,CY,7,12,0,0,Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(CX+R+8,CY,7,12,0,0,Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.moveTo(CX-12,CY-R+2);
    ctx.quadraticCurveTo(CX,CY-R-18,CX+12,CY-R+2);
    ctx.strokeStyle='#0d1e3a'; ctx.lineWidth=1.5; ctx.stroke();
    ctx.save(); ctx.setLineDash([3,5]);
    ctx.strokeStyle='rgba(13,30,58,0.5)'; ctx.lineWidth=0.5;
    ctx.beginPath(); ctx.moveTo(CX,CY-R); ctx.lineTo(CX,CY+R); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(CX-R,CY); ctx.lineTo(CX+R,CY); ctx.stroke();
    ctx.restore();
    const keyElec=['Fz','Cz','Pz','O1','O2','T3','T4'];
    electrodes.forEach(el=>{{
      const ep=toCanvas(el.rx,el.ry);
      const col=getElectrodeColor(el);
      const val=getElectrodeValue(el);
      const pulse=0.5+0.5*Math.sin(t*2+el.rx*3+el.ry*2);
      const r2=4+val*5+(RISK>0.5?pulse*3:0);
      if(val>0.3||RISK>0.5){{
        ctx.beginPath(); ctx.arc(ep.x,ep.y,r2+5,0,Math.PI*2);
        ctx.fillStyle=`rgba(${{col[0]}},${{col[1]}},${{col[2]}},0.12)`; ctx.fill();
      }}
      ctx.beginPath(); ctx.arc(ep.x,ep.y,r2,0,Math.PI*2);
      ctx.fillStyle=`rgba(${{col[0]}},${{col[1]}},${{col[2]}},0.9)`; ctx.fill();
      ctx.strokeStyle='rgba(255,255,255,0.25)'; ctx.lineWidth=0.5; ctx.stroke();
      if(keyElec.includes(el.name)){{
        ctx.fillStyle='#3a5470'; ctx.font='8px Share Tech Mono'; ctx.textAlign='center';
        const lx=ep.x+(el.rx<0?-14:el.rx>0?14:0);
        const ly=ep.y+(el.ry<0?-9:12);
        ctx.fillText(el.name,lx,ly);
      }}
    }});
    ['FRONTAL','CENTRAL','PARIETAL','OCCIPITAL'].forEach((txt,i)=>{{
      const yOff=[CY-R*0.72,CY+6,CY+R*0.55,CY+R*0.90][i];
      ctx.fillStyle='rgba(58,84,112,0.45)'; ctx.font='7px Share Tech Mono';
      ctx.textAlign='center'; ctx.fillText(txt,CX,yOff);
    }});
    ctx.fillStyle='#3a5470'; ctx.font='9px Share Tech Mono';
    ctx.textAlign='center';
    ctx.fillText('2D BRAIN MAP · EEG TOPOGRAPHY · 10-20 SYSTEM', CX, H-8);
    requestAnimationFrame(draw);
  }}

  drawHeatmap();
  draw();
}})();
</script>
</body>
</html>"""

st.components.v1.html(brain_map_html, height=380, scrolling=False)

st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 6 — 3D NEURON NETWORK (pure JS canvas — no flicker from Streamlit)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="font-family:'Orbitron',monospace;font-size:12px;color:#3a5470;
     letter-spacing:3px;margin-bottom:6px;padding-left:4px;">
  🧬 NEURAL NETWORK — 3D CORTICAL ACTIVITY MODEL
</div>
""", unsafe_allow_html=True)

_risk_js  = float(cur_risk)
_phase_js = ss.phase
_rep_js   = float(ps["repetition"])
_div_js   = float(ps["diversity"])
_supp_js  = str(ps["suppression"]).lower()
_expl_js  = str(ps["exploration"]).lower()

_bvals_js = {}
for _b in ["delta","theta","alpha","beta","gamma"]:
    _h = ss.band_history[_b]
    _bvals_js[_b] = float(list(_h)[-1]) if _h else 0.0
_bmax_js  = max(_bvals_js.values()) if max(_bvals_js.values()) > 0 else 1.0
_bnorm_js = {b: v / _bmax_js for b, v in _bvals_js.items()}

neuron_html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:#03060f; font-family:'Share Tech Mono',monospace; overflow:hidden; }}
  #c {{ display:block; width:100%; height:420px; }}
  #overlay {{
    position:absolute; top:12px; left:12px;
    display:flex; flex-direction:column; gap:5px;
    pointer-events:none;
  }}
  .stat {{
    background:rgba(6,12,26,0.85); border:1px solid #0d1e3a;
    border-left:3px solid #00d4ff; padding:4px 10px;
    font-size:9px; color:#3a5470; letter-spacing:1.5px;
    border-radius:2px; min-width:160px;
  }}
  .stat span {{ color:#00d4ff; font-weight:bold; }}
  #phase-badge {{
    position:absolute; top:12px; right:12px;
    font-size:10px; letter-spacing:3px; padding:5px 12px;
    border-radius:2px; font-family:'Share Tech Mono';
    border:1px solid; pointer-events:none;
  }}
  #legend {{
    position:absolute; bottom:30px; left:12px;
    display:flex; gap:12px; pointer-events:none;
  }}
  .leg-item {{ display:flex; align-items:center; gap:5px; font-size:9px; color:#3a5470; letter-spacing:1px; }}
  .leg-dot  {{ width:8px; height:8px; border-radius:50%; }}
  #activity-bar {{
    position:absolute; bottom:30px; right:12px;
    display:flex; flex-direction:column; gap:3px;
    align-items:flex-end; pointer-events:none;
  }}
  .ab-row {{ display:flex; align-items:center; gap:6px; font-size:8px; color:#3a5470; }}
  .ab-fill {{ height:4px; border-radius:2px; }}
  #title-bar {{
    position:absolute; bottom:0; left:0; right:0;
    background:rgba(3,6,15,0.7); border-top:1px solid #0d1e3a;
    padding:4px 14px; font-size:9px; color:#1e3450;
    letter-spacing:2px; text-align:center;
  }}
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="overlay">
  <div class="stat">NEURONS: <span id="n-count">0</span></div>
  <div class="stat">SYNAPSES: <span id="s-count">0</span></div>
  <div class="stat">FIRING RATE: <span id="f-rate">0</span> Hz</div>
  <div class="stat">SYNC INDEX: <span id="sync-idx">0.000</span></div>
  <div class="stat">PROP SPEED: <span id="prop-s">0.0</span> m/s</div>
</div>
<div id="phase-badge">NORMAL</div>
<div id="legend">
  <div class="leg-item"><div class="leg-dot" style="background:#00ff88;box-shadow:0 0 4px #00ff88"></div>RESTING</div>
  <div class="leg-item"><div class="leg-dot" style="background:#ffaa00;box-shadow:0 0 4px #ffaa00"></div>FIRING</div>
  <div class="leg-item"><div class="leg-dot" style="background:#ff2d5e;box-shadow:0 0 4px #ff2d5e"></div>BURST</div>
  <div class="leg-item"><div class="leg-dot" style="background:#8b5cf6;box-shadow:0 0 4px #8b5cf6"></div>INHIBITED</div>
  <div class="leg-item"><div class="leg-dot" style="background:#00d4ff;box-shadow:0 0 4px #00d4ff"></div>PROPAGATING</div>
</div>
<div id="activity-bar">
  <div class="ab-row">δ <div style="width:80px;background:#0d1e3a;border-radius:2px;"><div class="ab-fill" style="width:{int(_bnorm_js['delta']*80)}px;background:#8b5cf6;"></div></div></div>
  <div class="ab-row">θ <div style="width:80px;background:#0d1e3a;border-radius:2px;"><div class="ab-fill" style="width:{int(_bnorm_js['theta']*80)}px;background:#00d4ff;"></div></div></div>
  <div class="ab-row">α <div style="width:80px;background:#0d1e3a;border-radius:2px;"><div class="ab-fill" style="width:{int(_bnorm_js['alpha']*80)}px;background:#00ff88;"></div></div></div>
  <div class="ab-row">β <div style="width:80px;background:#0d1e3a;border-radius:2px;"><div class="ab-fill" style="width:{int(_bnorm_js['beta']*80)}px;background:#ffaa00;"></div></div></div>
  <div class="ab-row">γ <div style="width:80px;background:#0d1e3a;border-radius:2px;"><div class="ab-fill" style="width:{int(_bnorm_js['gamma']*80)}px;background:#ff2d5e;"></div></div></div>
</div>
<div id="title-bar">NEUROGUARD · 3D CORTICAL ACTIVITY MODEL · REAL-TIME NEURAL DYNAMICS</div>

<script>
(function(){{
  const RISK  = {_risk_js:.4f};
  const PHASE = "{_phase_js}";
  const REP   = {_rep_js:.4f};
  const DIV   = {_div_js:.4f};
  const SUPP  = {_supp_js};
  const EXPL  = {_expl_js};
  const BNORM = {{
    delta:{_bnorm_js['delta']:.4f}, theta:{_bnorm_js['theta']:.4f},
    alpha:{_bnorm_js['alpha']:.4f}, beta:{_bnorm_js['beta']:.4f},
    gamma:{_bnorm_js['gamma']:.4f},
  }};

  const canvas = document.getElementById('c');
  const ctx    = canvas.getContext('2d');
  function resize(){{
    canvas.width  = canvas.offsetWidth  || 800;
    canvas.height = canvas.offsetHeight || 420;
  }}
  resize();
  window.addEventListener('resize', resize);

  const phaseColors = {{
    normal:   {{badge:'#00ff88', bg:'rgba(0,255,136,0.08)',  text:'NORMAL'}},
    preictal: {{badge:'#ffaa00', bg:'rgba(255,170,0,0.10)',  text:'PRE-ICTAL'}},
    ictal:    {{badge:'#ff2d5e', bg:'rgba(255,45,94,0.12)',  text:'ICTAL · SEIZURE'}},
  }};
  const PC = phaseColors[PHASE] || phaseColors.normal;
  const badge = document.getElementById('phase-badge');
  badge.textContent    = PC.text;
  badge.style.color    = PC.badge;
  badge.style.borderColor = PC.badge;
  badge.style.background  = PC.bg;
  badge.style.boxShadow   = `0 0 12px ${{PC.badge}}55`;

  const CX = ()=> canvas.width/2;
  const CY = ()=> canvas.height/2;
  let rotX=0.3, rotY=0.0, dragging=false, lmx=0, lmy=0;
  canvas.addEventListener('mousedown', e=>{{ dragging=true; lmx=e.clientX; lmy=e.clientY; }});
  canvas.addEventListener('mouseup',   ()=> dragging=false);
  canvas.addEventListener('mousemove', e=>{{
    if(!dragging) return;
    rotY += (e.clientX-lmx)*0.008; rotX += (e.clientY-lmy)*0.008;
    lmx=e.clientX; lmy=e.clientY;
  }});

  function project(x,y,z,scale){{
    const cX=Math.cos(rotX), sX=Math.sin(rotX), cY=Math.cos(rotY), sY=Math.sin(rotY);
    const x1= x*cY + z*sY, z1=-x*sY + z*cY;
    const y1= y*cX - z1*sX, z2= y*sX + z1*cX;
    const fov=500, dz=fov+z2*scale;
    return {{ px:CX()+(x1*scale*fov)/dz, py:CY()+(y1*scale*fov)/dz, depth:z2, size:fov/dz }};
  }}

  const N_COUNT=80, S_PER_N=3, RADIUS=160;
  function mkNeurons(n){{
    const ns=[];
    for(let i=0;i<n;i++){{
      const phi=Math.acos(1-2*(i+0.5)/n), theta=Math.PI*(1+Math.sqrt(5))*i;
      const r=RADIUS*(0.5+0.5*Math.random());
      ns.push({{
        x:r*Math.sin(phi)*Math.cos(theta), y:r*Math.sin(phi)*Math.sin(theta), z:r*Math.cos(phi),
        layer:Math.floor(Math.random()*6), state:'resting', potential:-70,
        threshold:-55+Math.random()*5, refract:0, phase:Math.random()*Math.PI*2,
        fireTimer:0, dendrites:[], axonPulses:[], baseFreq:0.5+Math.random()*2,
      }});
    }}
    return ns;
  }}

  const neurons = mkNeurons(N_COUNT);
  const synapses=[];
  neurons.forEach((n,i)=>{{
    const dists=neurons.map((m,j)=>({{j,d:Math.hypot(n.x-m.x,n.y-m.y,n.z-m.z)}}))
      .filter(x=>x.j!==i).sort((a,b)=>a.d-b.d);
    dists.slice(0,S_PER_N+Math.floor(Math.random()*3)).forEach(x=>{{
      synapses.push({{from:i,to:x.j,weight:0.3+Math.random()*0.7,pulse:null}});
      n.dendrites.push(x.j);
    }});
  }});

  document.getElementById('n-count').textContent = N_COUNT;
  document.getElementById('s-count').textContent = synapses.length;

  const burstProb=0.002+RISK*0.04, globalExcite=0.5+RISK*1.5;
  const syncStrength=REP*0.8, inhibStrength=SUPP?0.7:0.2;
  const propSpeed=0.5+BNORM.gamma*2.5+BNORM.beta*1.0;
  document.getElementById('prop-s').textContent=(1+propSpeed*5).toFixed(1);

  let firingCount=0, frameCount=0;
  const FIRE_WINDOW=60, fireLog=new Array(FIRE_WINDOW).fill(0);
  let fireLogIdx=0;
  const pulses=[];
  function spawnPulse(from,to,color){{
    pulses.push({{from,to,t:0,color,speed:0.02+propSpeed*0.015}});
  }}

  let simT=0;
  function step(){{
    simT+=0.016; frameCount++;
    neurons.forEach((n,i)=>{{
      if(n.refract>0){{n.refract--;n.state='inhibited';return;}}
      n.potential+=(-70-n.potential)*0.05;
      const bandDrive=[BNORM.delta*0.4,BNORM.theta*0.6,BNORM.alpha*0.5,
                       BNORM.beta*0.7,BNORM.gamma*1.0,BNORM.gamma*0.8][n.layer]||0;
      n.potential+=bandDrive*globalExcite*(0.5+0.5*Math.sin(simT*n.baseFreq+n.phase));
      if(syncStrength>0.3) n.potential+=Math.sin(simT*12*(1+BNORM.gamma))*syncStrength*3;
      if(Math.random()<burstProb) n.potential+=20*Math.random();
      if(SUPP&&Math.random()<inhibStrength*0.05){{n.potential-=15;n.state='inhibited';}}
      if(n.potential>=n.threshold){{
        n.state=RISK>0.7?'burst':'firing';
        n.potential=-70; n.refract=8+Math.floor(Math.random()*8); n.fireTimer=12;
        firingCount++; fireLog[fireLogIdx]=1;
        synapses.filter(s=>s.from===i).forEach(s=>{{
          spawnPulse(i,s.to,n.state==='burst'?'#ff2d5e':'#00d4ff');
          neurons[s.to].potential+=s.weight*8*(EXPL?1.4:1.0);
        }});
      }} else {{
        if(n.fireTimer>0){{n.fireTimer--;}}
        else{{n.state=n.potential>n.threshold-10?'propagating':'resting';}}
      }}
    }});
    for(let i=pulses.length-1;i>=0;i--){{
      pulses[i].t+=pulses[i].speed;
      if(pulses[i].t>=1) pulses.splice(i,1);
    }}
    fireLogIdx=(fireLogIdx+1)%FIRE_WINDOW; fireLog[fireLogIdx]=0;
    if(frameCount%10===0){{
      document.getElementById('f-rate').textContent=(fireLog.reduce((a,b)=>a+b,0)*6).toFixed(0);
      document.getElementById('sync-idx').textContent=(syncStrength*DIV).toFixed(3);
    }}
  }}

  const stateColor={{resting:'#00ff8855',firing:'#ffaa00',burst:'#ff2d5e',inhibited:'#8b5cf6',propagating:'#00d4ff'}};
  const stateGlow ={{resting:'rgba(0,255,136,0)',firing:'rgba(255,170,0,0.6)',burst:'rgba(255,45,94,0.8)',
                     inhibited:'rgba(139,92,246,0.4)',propagating:'rgba(0,212,255,0.5)'}};

  function draw(){{
    ctx.clearRect(0,0,canvas.width,canvas.height);
    const grad=ctx.createRadialGradient(CX(),CY(),20,CX(),CY(),RADIUS*1.4);
    grad.addColorStop(0,PC.bg); grad.addColorStop(1,'transparent');
    ctx.fillStyle=grad; ctx.fillRect(0,0,canvas.width,canvas.height);
    const scale=Math.min(canvas.width,canvas.height)/500;
    const proj=neurons.map((n,i)=>(({{...project(n.x,n.y,n.z,scale),idx:i}})));
    const sorted=[...proj].sort((a,b)=>a.depth-b.depth);
    synapses.forEach(s=>{{
      const A=proj[s.from],B=proj[s.to];
      const da=Math.max(0.03,Math.min(0.18,(A.depth+B.depth+400)/800));
      ctx.beginPath(); ctx.moveTo(A.px,A.py); ctx.lineTo(B.px,B.py);
      ctx.strokeStyle=`rgba(13,30,58,${{da+0.06}})`; ctx.lineWidth=0.5*scale; ctx.stroke();
    }});
    pulses.forEach(p=>{{
      const A=proj[p.from],B=proj[p.to];
      const px=A.px+(B.px-A.px)*p.t, py=A.py+(B.py-A.py)*p.t;
      const sz=3*scale*A.size;
      ctx.beginPath(); ctx.arc(px,py,sz,0,Math.PI*2);
      ctx.fillStyle=p.color; ctx.shadowBlur=10*scale; ctx.shadowColor=p.color;
      ctx.fill(); ctx.shadowBlur=0;
    }});
    sorted.forEach(p=>{{
      const n=neurons[p.idx], sz=Math.max(2,4*scale*p.size);
      const c=stateColor[n.state]||'#00ff8855', g=stateGlow[n.state]||'transparent';
      if(n.state!=='resting'){{
        ctx.beginPath(); ctx.arc(p.px,p.py,sz*3.5,0,Math.PI*2);
        const rg=ctx.createRadialGradient(p.px,p.py,0,p.px,p.py,sz*3.5);
        rg.addColorStop(0,g); rg.addColorStop(1,'transparent');
        ctx.fillStyle=rg; ctx.fill();
      }}
      ctx.beginPath(); ctx.arc(p.px,p.py,sz,0,Math.PI*2); ctx.fillStyle=c; ctx.fill();
      if(n.state==='firing'||n.state==='burst'){{
        ctx.beginPath(); ctx.arc(p.px,p.py,sz*0.45,0,Math.PI*2);
        ctx.fillStyle='#ffffff'; ctx.fill();
      }}
    }});
    ['I','II','III','IV','V','VI'].forEach((l,i)=>{{
      const yOff=(i-2.5)*28*scale+CY();
      ctx.fillStyle='#1e3450'; ctx.font=`${{Math.round(8*scale)}}px Share Tech Mono`;
      ctx.fillText(`L${{l}}`,8,yOff);
    }});
    ctx.beginPath(); ctx.arc(CX(),CY(),3*scale,0,Math.PI*2);
    ctx.fillStyle='rgba(0,212,255,0.2)'; ctx.fill();
  }}

  function loop(){{ step(); draw(); requestAnimationFrame(loop); }}
  loop();
}})();
</script>
</body>
</html>"""

st.components.v1.html(neuron_html, height=420, scrolling=False)

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:14px 0 6px;font-family:'Share Tech Mono';
     font-size:9px;color:#1e3450;letter-spacing:2px;
     border-top:1px solid #0d1e3a;margin-top:10px;">
  NEUROGUARD v4.0 · EEG PSFA ADAPTIVE MONITORING · REAL-TIME SEIZURE RISK PREDICTION · 3D NEURAL DYNAMICS
</div>
""", unsafe_allow_html=True)

# ─── AUTO REFRESH — sleep THEN rerun (minimizes blank flash) ─────────────────
if ss.running:
    st_autorefresh(interval=int(ss.ui_refresh * 1000), key="ui_refresh")