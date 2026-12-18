"""Streamlit dashboard (optional).  Run from the project root:

    streamlit run dashboard/app.py

Upload a recording (WAV/FLAC), pick trained models, and inspect waveform,
spectrum, spectrogram, features, predictions, confidence, anomaly scores and
the timestamps of flagged events. The model-comparison table and the dataset
assessment are shown when reports exist.

All results are EXPERIMENTAL and unvalidated. An anomaly is not a confirmed
weld defect, and nothing here may be connected to machine control or safety
circuits.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.evaluation import EXPERIMENTAL_WARNING, SYNTHETIC_WARNING  # noqa: E402
from src.inference import analyse_recording, list_models, load_bundle  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_comparison,
    plot_event_timeline,
    plot_overview,
)

st.set_page_config(page_title="Welding acoustic monitor", layout="wide")
st.title("Acoustic analysis of laser welding")
st.warning(EXPERIMENTAL_WARNING + " Predictions are research output, not weld-quality "
           "decisions.")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.header("Project")
root_text = st.sidebar.text_input("Project root", str(ROOT))
cfg = Config()
cfg.paths.root = Path(root_text)
available = list_models(cfg.paths.models)
names = [p.name for p in available]
chosen = st.sidebar.multiselect("Trained models", names, default=names)
channel_txt = st.sidebar.text_input("Channel (index or 'mean')", "0")
use_model_cfg = st.sidebar.checkbox(
    "Use processing settings stored in the model (recommended)", value=True,
    help="Reproduces the training-time noise reduction / windowing. Untick only to "
         "explore other settings; predictions may then be meaningless.")
if not use_model_cfg:
    st.sidebar.subheader("Processing (exploration only)")
    cfg.noise.enabled = st.sidebar.checkbox("Noise reduction enabled", True)
    cfg.noise.method = st.sidebar.selectbox(
        "Method", ["spectral_gate", "spectral_subtraction", "wiener", "noisereduce", "none"])
    hp = st.sidebar.number_input("High-pass (Hz, 0 = off)", 0.0, 20000.0, 0.0)
    lp = st.sidebar.number_input("Low-pass (Hz, 0 = off)", 0.0, 22000.0, 0.0)
    cfg.noise.highpass_hz = hp or None
    cfg.noise.lowpass_hz = lp or None
    cfg.segmentation.window_s = st.sidebar.number_input("Window (s)", 0.05, 5.0, 0.5, 0.05)
    cfg.segmentation.overlap = st.sidebar.slider("Overlap", 0.0, 0.9, 0.5, 0.05)

bundles_info = []
for p in available:
    if p.name in chosen:
        try:
            b = load_bundle(p)
            bundles_info.append((p.name, b.get("kind"), b.get("is_synthetic"),
                                 b.get("sample_rate_hz")))
        except Exception as exc:
            st.sidebar.error(f"{p.name}: {exc}")
if any(x[2] for x in bundles_info):
    st.error(SYNTHETIC_WARNING)

tabs = st.tabs(["Recording", "Spectra", "Features", "Predictions", "Events",
                "Processing", "Model comparison", "Dataset"])

# --------------------------------------------------------------------------- #
# Upload and analyse
# --------------------------------------------------------------------------- #
upload = st.file_uploader("Upload a welding recording", type=["wav", "flac", "aif", "aiff", "ogg"])
result = None
if upload is not None:
    data = upload.getvalue()
    key = hashlib.sha1(data + repr((chosen, channel_txt, use_model_cfg,
                                    cfg.noise.__dict__, cfg.segmentation.__dict__)
                                   ).encode()).hexdigest()
    if st.session_state.get("key") != key:
        suffix = Path(upload.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        ch = "mean" if channel_txt.strip() == "mean" else int(channel_txt or 0)
        try:
            with st.spinner("Cleaning, segmenting, extracting features, scoring..."):
                st.session_state["result"] = analyse_recording(
                    tmp_path, [cfg.paths.models / n for n in chosen], cfg, channel=ch,
                    experiment_id=Path(upload.name).stem, use_model_config=use_model_cfg)
            st.session_state["key"] = key
            st.session_state["error"] = None
        except Exception as exc:
            st.session_state["result"] = None
            st.session_state["key"] = key
            st.session_state["error"] = str(exc)
        finally:
            tmp_path.unlink(missing_ok=True)
    result = st.session_state.get("result")
    if st.session_state.get("error"):
        st.error(st.session_state["error"])

if result is not None:
    for line in result.summary_lines()[:4]:
        st.caption(line)
    for w in result.warnings:
        st.warning(w)
    fs = result.sample_rate_hz

    with tabs[0]:
        from src.data_loader import AudioRecording
        rec = AudioRecording(samples=result.original, sample_rate=fs)
        st.pyplot(plot_overview(rec, cfg, title=result.name,
                                weld_interval_s=(result.weld_interval.start_s,
                                                 result.weld_interval.end_s)))
        st.caption("Orange band = detected/declared weld interval. "
                   f"Quality checks: {result.inspection.get('issues') or 'none'}")
    with tabs[1]:
        st.pyplot(plot_comparison(result.original, result.cleaned, fs, cfg,
                                  description=result.processing.method_summary,
                                  noise_interval_s=result.processing.noise_interval_s))
    with tabs[2]:
        feat_cols = [c for c in result.windows.columns
                     if c.startswith(("td_", "fd_", "tf_", "tp_"))]
        id_cols = ["experiment_id", "window_index", "start_s", "end_s", "phase"]
        pick = st.multiselect("Feature columns", feat_cols, default=feat_cols[:12])
        st.dataframe(result.windows[id_cols + pick], use_container_width=True)
        st.download_button("Download all window features (CSV)",
                           result.windows.to_csv(index=False), f"{result.name}_features.csv")
    with tabs[3]:
        pred_models = sorted({c[:-5] for c in result.windows.columns if c.endswith("_pred")})
        if not pred_models and "anomaly_score" not in result.windows:
            st.info("Select at least one trained model in the sidebar.")
        for m in pred_models:
            st.subheader(m)
            d = result.windows[result.windows["phase"] == "weld"]
            fig = Figure(figsize=(9, 2.8), constrained_layout=True)
            ax = fig.subplots()
            classes = sorted(d[f"{m}_pred"].unique())
            colour = {c: f"C{i}" for i, c in enumerate(classes)}
            ax.scatter(0.5 * (d["start_s"] + d["end_s"]), d[f"{m}_confidence"],
                       c=[colour[c] for c in d[f"{m}_pred"]], s=18)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Confidence (max probability)")
            ax.set_title(f"{m}: predicted class per window (colours: {', '.join(classes)})",
                         fontsize=9)
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            st.dataframe(d[["start_s", "end_s", f"{m}_pred", f"{m}_confidence"]],
                         use_container_width=True)
        if "anomaly_score" in result.windows:
            w = result.windows[(result.windows["phase"] == "weld") & ~result.windows["excluded"]]
            thr = float(result.windows["anomaly_threshold"].iloc[0])
            from src.anomaly_detection import detect_events
            evs = [(e["start_s"], e["end_s"]) for e in detect_events(
                w, "anomaly_flag", "anomaly_score", cfg.anomaly.min_consecutive_windows,
                cfg.anomaly.max_gap_windows)]
            st.subheader("Anomaly score (Isolation Forest)")
            st.pyplot(plot_event_timeline(0.5 * (w["start_s"] + w["end_s"]).to_numpy(),
                                          w["anomaly_score"].to_numpy(), thr, evs,
                                          "Anomaly score vs time (unconfirmed anomalies)"))
    with tabs[4]:
        if result.events.empty:
            st.success("No acoustic events flagged by the selected models.")
        else:
            st.dataframe(result.events, use_container_width=True)
            st.caption("Events are unconfirmed acoustic anomalies / predictions. Confirm with "
                       "independent weld inspection before drawing any conclusion.")
    with tabs[5]:
        st.text(result.processing.description())
        st.json(result.processing.band_change_db)
else:
    with tabs[0]:
        st.info("Upload a recording to begin.")

with tabs[6]:
    cmp_path = cfg.paths.reports / "model_comparison.csv"
    if cmp_path.exists():
        st.dataframe(pd.read_csv(cmp_path), use_container_width=True)
    else:
        st.info(f"No comparison yet ({cmp_path}). Run `python main.py train` and "
                "`python main.py compare`.")
with tabs[7]:
    ap = cfg.paths.reports / "dataset_assessment.md"
    if ap.exists():
        st.markdown(ap.read_text())
    else:
        st.info("Run `python main.py assess` to create the dataset assessment.")
