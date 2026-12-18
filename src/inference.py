"""Run trained models on a new recording (batch) + a streaming scaffold.

*** EXPERIMENTAL. Outputs are unvalidated research results. ***
An "anomaly" is an acoustic deviation from learned normal behaviour, not a
confirmed defect, and a class prediction is only as good as the labels and the
number of welds it was trained on. Nothing here may be connected to machine
control, an emergency stop or any safety circuit. Any such integration would
need approval of the equipment manufacturer and qualified safety personnel.

Batch inference (``analyse_recording``)
---------------------------------------
load -> quality inspection -> (resample) -> noise reduction -> weld-interval
detection -> windowing -> features -> every selected model. The processing
settings stored inside the FIRST selected model are used, so inference
reproduces the training pipeline. Models that do not match the recording
(sampling rate, window length) are skipped with a warning, never run silently.

Streaming scaffold (``StreamWindower``, ``OnlineMonitor``)
----------------------------------------------------------
Chunk-in / window-out buffering and causal per-window scoring with a trained
anomaly model. It consumes NumPy chunks from *any* source; no acquisition
interface is implemented. No Apollo SDK or live interface is assumed. Before
real use, the causal conditioning applied upstream must be validated against
the offline pipeline that produced the training data.

CLI
---
python -m src.inference path/to/recording.wav [--models models/random_forest.joblib ...]
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .anomaly_detection import detect_events, score_windows
from .config import NORMAL_LABEL, Config, default_config
from .data_loader import (
    AudioLoadError,
    AudioRecording,
    amplitude_scale_for_row,
    inspect_recording,
    load_audio,
)
from .evaluation import EXPERIMENTAL_WARNING, SYNTHETIC_WARNING
from .feature_extraction import (
    add_temporal_features,
    extract_features_from_signal,
    window_features,
)
from .interference import MANUAL_REASON, label_intervals, parse_intervals
from .noise_reduction import NoiseReductionResult
from .preprocessing import clean_recording
from .segmentation import (
    WeldInterval,
    hop_length_samples,
    seconds_to_hop,
    window_length_samples,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Model bundles
# --------------------------------------------------------------------------- #
def load_bundle(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a saved model: ``.joblib`` (sklearn / anomaly) or ``.pt`` (CNN).

    Only load model files you created or trust: joblib files are pickles.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model file not found: {path}")
    if path.suffix == ".joblib":
        import joblib
        b = joblib.load(path)
        b["path"] = str(path)
        return b
    if path.suffix == ".pt":
        from .dl_common import load_checkpoint
        ck = load_checkpoint(path)
        return {"kind": "dl", "name": ck["name"], "checkpoint": ck, "path": str(path),
                "classes": ck["classes"], "is_synthetic": ck.get("is_synthetic", False),
                "train_groups": ck.get("train_groups"),
                "sample_rate_hz": (ck.get("extra") or {}).get("sample_rate_hz"),
                "config": ck.get("config")}
    raise ValueError(f"unsupported model file type: {path.suffix}")


def list_models(models_dir: Path) -> List[Path]:
    d = Path(models_dir)
    if not d.exists():
        return []
    return sorted([*d.glob("*.joblib"), *d.glob("*.pt")])


def config_for_bundle(bundle: Dict[str, Any], base: Config) -> Config:
    """Processing configuration stored with a model (paths stay as in ``base``)."""
    stored = bundle.get("config")
    if not stored:
        return base
    try:
        cfg = Config.from_dict({k: v for k, v in stored.items() if k != "paths"})
    except KeyError as exc:
        logger.warning("stored config not fully compatible (%s); using current settings", exc)
        return base
    cfg.paths = base.paths
    return cfg


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class InferenceResult:
    name: str
    sample_rate_hz: float
    duration_s: float
    inspection: Dict[str, Any]
    processing: NoiseReductionResult
    weld_interval: WeldInterval
    cleaned: np.ndarray
    original: np.ndarray
    windows: pd.DataFrame
    events: pd.DataFrame
    models_run: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    is_synthetic_model: bool = False
    model_info: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    disclaimer: str = EXPERIMENTAL_WARNING

    def model_verdicts(self) -> List[Dict[str, Any]]:
        """One verdict per model for the whole recording.

        Classifier: the class with the highest MEAN probability over the usable welding windows
        (same rule as the recording-level evaluation), with the share of windows voting for
        each class. Anomaly model: whether any flagged event occurred, with the highest score.
        """
        w = self.windows
        use = (w["phase"] == "weld") & ~w["excluded"].astype(bool)
        d = w[use] if use.any() else w[~w["excluded"].astype(bool)]
        out: List[Dict[str, Any]] = []
        for name in self.models_run:
            prefix = f"{name}_proba_"
            pcols = [c for c in w.columns if c.startswith(prefix)]
            if f"{name}_power_w" in w:
                from .model_compare import summarise_power
                levels = self.model_info.get(name, {}).get("levels_w", [])
                s = summarise_power(d[f"{name}_power_w"].tolist(), levels)
                out.append({"model": name, "kind": "power", "verdict": f"{s['estimate_w']:.0f} W",
                            **s})
            elif pcols and f"{name}_pred" in w:
                classes = [c[len(prefix):] for c in pcols]
                mean = d[pcols].mean()
                k = int(np.argmax(mean.to_numpy()))
                votes = d[f"{name}_pred"].value_counts(normalize=True)
                out.append({
                    "model": name, "kind": "classifier", "verdict": classes[k],
                    "mean_probability": float(mean.iloc[k]),
                    "mean_probabilities": {c: float(mean[pc]) for c, pc in zip(classes, pcols)},
                    "window_votes": {c: float(votes.get(c, 0.0)) for c in classes},
                    "n_windows": int(len(d))})
            elif "anomaly_score" in w and name not in {o["model"] for o in out}:
                ev = bool(d["anomaly_event"].astype(bool).any()) if "anomaly_event" in d else False
                out.append({
                    "model": name, "kind": "anomaly",
                    "verdict": ("acoustically unusual (unconfirmed)" if ev
                                else "within the learned normal range"),
                    "max_score": float(d["anomaly_score"].max()),
                    "threshold": float(w["anomaly_threshold"].iloc[0]),
                    "flagged_windows": int(d["anomaly_flag"].astype(bool).sum()),
                    "n_windows": int(len(d))})
        return out

    def summary_lines(self) -> List[str]:
        L = [f"Recording: {self.name}  ({self.duration_s:.2f} s at {self.sample_rate_hz:g} Hz)",
             f"Weld interval: {self.weld_interval.start_s:.2f}-{self.weld_interval.end_s:.2f} s "
             f"({self.weld_interval.source})",
             f"Processing: {self.processing.method_summary}",
             f"Windows analysed: {int((self.windows['phase'] == 'weld').sum())} weld "
             f"of {len(self.windows)}"]
        n_ex = int(self.windows["excluded"].sum()) if "excluded" in self.windows else 0
        if n_ex:
            L.append(f"{n_ex} window(s) excluded from alarms (voices or manual marks); see the "
                     "processing log for the intervals.")
        verdicts = self.model_verdicts()
        if verdicts:
            L.append("Model verdicts (whole recording, welding windows):")
        for v in verdicts:
            if v["kind"] == "classifier":
                votes = ", ".join(f"{c} {s:.0%}" for c, s in
                                  sorted(v["window_votes"].items(), key=lambda kv: -kv[1]))
                L.append(f"  {v['model']}: {v['verdict']} (mean probability "
                         f"{v['mean_probability']:.2f}; windows: {votes}; n={v['n_windows']})")
            elif v["kind"] == "power":
                note = (" between trained levels: untested interpolation" if v["interpolated"]
                        else "")
                L.append(f"  {v['model']}: about {v['estimate_w']:.0f} W (windows "
                         f"{v['low_w']:.0f}-{v['high_w']:.0f} W; nearest trained level "
                         f"{v['nearest_level_w']:.0f} W; trained levels "
                         f"{', '.join(f'{x:.0f}' for x in v['levels_w'])} W{note})")
            else:
                L.append(f"  {v['model']}: {v['verdict']} (max score {v['max_score']:.3f}, "
                         f"threshold {v['threshold']:.3f}, {v['flagged_windows']} of "
                         f"{v['n_windows']} windows above it)")
        if self.is_synthetic_model:
            L.append(SYNTHETIC_WARNING)
        L.append(self.disclaimer)
        for w in self.warnings:
            L.append(f"WARNING: {w}")
        if self.events.empty:
            L.append("No acoustic events flagged by the selected models.")
        else:
            for _, e in self.events.iterrows():
                L.append(f"[{e['model']}] unconfirmed acoustic event "
                         f"{e['start_s']:.2f}-{e['end_s']:.2f} s "
                         f"(peak score {e['peak_score']:.3f} at {e['peak_time_s']:.2f} s)")
        return L


# --------------------------------------------------------------------------- #
# Per-model prediction
# --------------------------------------------------------------------------- #
def _check_compatible(bundle: Dict[str, Any], fs: float, cfg: Config) -> Optional[str]:
    b_fs = bundle.get("sample_rate_hz")
    if b_fs and abs(float(b_fs) - fs) > 0.5:
        return (f"model '{bundle['name']}' was trained at {float(b_fs):g} Hz but the "
                f"recording is {fs:g} Hz (set preprocess.target_sample_rate_hz to resample)")
    stored = bundle.get("config")
    if stored:
        seg = stored.get("segmentation", {})
        if (abs(seg.get("window_s", cfg.segmentation.window_s) - cfg.segmentation.window_s) > 1e-9
                or abs(seg.get("overlap", cfg.segmentation.overlap) - cfg.segmentation.overlap) > 1e-9):
            return f"model '{bundle['name']}' uses a different window length / overlap"
    return None


def _predict_sklearn(bundle: Dict[str, Any], feats: pd.DataFrame) -> pd.DataFrame:
    name, cols, classes = bundle["name"], bundle["feature_columns"], bundle["classes"]
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise KeyError(f"{len(missing)} feature column(s) missing, e.g. {missing[:3]}; "
                       "was the recording processed with different settings?")
    proba = bundle["pipeline"].predict_proba(feats[cols])
    out = pd.DataFrame(index=feats.index)
    out[f"{name}_pred"] = [classes[i] for i in proba.argmax(axis=1)]
    out[f"{name}_confidence"] = proba.max(axis=1)
    for i, c in enumerate(classes):
        out[f"{name}_proba_{c}"] = proba[:, i]
    return out


def _predict_dl(bundle: Dict[str, Any], signal: np.ndarray, fs: float,
                windows: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    from .dl_common import predict_proba
    ck = bundle["checkpoint"]
    name, classes = ck["name"], ck["classes"]
    wave = np.stack([signal[int(s):int(e)] for s, e in
                     zip(windows["start_sample"], windows["end_sample"])]).astype(np.float32)
    if name == "cnn_1d":
        from .train_cnn_1d import build_model
        X = wave
    elif name == "cnn_2d":
        from .spectrogram_generation import spectrogram_batch
        from .train_cnn_2d import build_model
        sp = (ck.get("extra") or {}).get("spectrogram", {})
        c2 = cfg.copy()
        for k in ("representation", "n_fft", "hop_length", "db_floor", "n_mels", "f_max_hz"):
            if k in sp:
                setattr(c2.spectrogram, k, sp[k])
        if "target_shape" in sp:
            c2.spectrogram.target_shape = list(sp["target_shape"])
        X = spectrogram_batch(wave, fs, c2)
    else:
        raise ValueError(f"unknown deep-learning model '{name}'")
    X = (X - ck["norm_mean"]) / ck["norm_std"]
    model = build_model(len(classes), tuple(ck["input_shape"]), ck["arch"])
    model.load_state_dict(ck["state_dict"])
    proba = predict_proba(model, X)
    out = pd.DataFrame(index=windows.index)
    out[f"{name}_pred"] = [classes[i] for i in proba.argmax(axis=1)]
    out[f"{name}_confidence"] = proba.max(axis=1)
    for i, c in enumerate(classes):
        out[f"{name}_proba_{c}"] = proba[:, i]
    return out


def _classifier_events(df: pd.DataFrame, name: str, classes: Sequence[str], cfg: Config
                       ) -> List[Dict[str, Any]]:
    """Events from a classifier: windows predicted 'not normal'."""
    if NORMAL_LABEL not in classes:
        return []
    d = df[(df["phase"] == "weld") & ~df["excluded"]].copy()
    d["anomaly_score"] = 1.0 - d[f"{name}_proba_{NORMAL_LABEL}"]
    d["anomaly_flag"] = d[f"{name}_pred"] != NORMAL_LABEL
    evs = detect_events(d, "anomaly_flag", "anomaly_score", cfg.anomaly.min_consecutive_windows,
                        cfg.anomaly.max_gap_windows)
    for e in evs:
        e["model"] = name
        e["interpretation"] = "predicted not-normal (classifier output; unvalidated)"
    return evs


# --------------------------------------------------------------------------- #
# Batch analysis
# --------------------------------------------------------------------------- #
def analyse_recording(source: Union[str, Path, AudioRecording],
                      models: Sequence[Union[str, Path, Dict[str, Any]]] = (),
                      cfg: Optional[Config] = None,
                      row: Optional[Dict[str, Any]] = None,
                      channel: Union[int, str, None] = None,
                      experiment_id: Optional[str] = None,
                      use_model_config: bool = True) -> InferenceResult:
    """Analyse one recording with the given model files.

    ``use_model_config=True`` (default) reproduces the processing settings
    stored in the first model, which is what the models were trained on. Set it
    to False only for exploration (e.g. comparing noise-reduction settings);
    predictions are then not guaranteed to be meaningful.

    Raises ``AudioLoadError`` / ``ValueError`` if the file cannot be used.
    With no models, only processing, windowing and features are produced.
    """
    base = cfg or default_config()
    warnings: List[str] = []
    # model files, or bundles that were already loaded (faster when analysing many files)
    bundles = [m if isinstance(m, dict) else load_bundle(m) for m in models]
    use_cfg = config_for_bundle(bundles[0], base) if (bundles and use_model_config) else base
    if isinstance(source, AudioRecording):
        rec = source
    else:
        rec = load_audio(source, base.load.channel if channel is None else channel)
    insp = inspect_recording(rec, use_cfg)
    if not insp["usable"]:
        raise ValueError("recording is not usable: " + "; ".join(insp["issues"]))
    for issue in insp["issues"]:
        warnings.append(f"input: {issue}")
    if use_cfg.load.amplitude_scale == "from_metadata":
        src_row: Dict[str, Any] = dict(row or {})
        if src_row.get("amplitude_scale") is None and rec.path is not None:
            from .labelling import LabelRules, parse_path
            src_row["amplitude_scale"] = parse_path(rec.path.name, LabelRules()).amplitude_scale
        scale = amplitude_scale_for_row(src_row, use_cfg)      # ValueError if none is found
        if scale is not None:
            rec = rec.with_samples(rec.samples * scale)

    out = clean_recording(rec, row, use_cfg)
    fs = float(out["sample_rate"])
    name = experiment_id or (rec.path.stem if rec.path else "recording")
    excluded = []
    if use_cfg.interference.enabled and use_cfg.interference.exclude_flagged_windows:
        excluded = list(out["result"].interference_intervals_s)
        if row is not None:
            try:
                excluded += label_intervals(parse_intervals(row.get("exclude_intervals_s")),
                                            MANUAL_REASON)
            except ValueError as exc:
                warnings.append(f"exclude_intervals_s ignored: {exc}")
    feats = extract_features_from_signal(out["cleaned"], fs, use_cfg, name,
                                         out["weld_interval"], row, excluded)
    if feats.empty:
        raise ValueError(f"recording shorter than one {use_cfg.segmentation.window_s}s window")

    events: List[Dict[str, Any]] = []
    run: List[str] = []
    synthetic = False
    model_info: Dict[str, Dict[str, Any]] = {}
    table = feats.copy()
    for b in bundles:
        bad = _check_compatible(b, fs, use_cfg)
        if bad:
            warnings.append(bad)
            continue
        synthetic = synthetic or bool(b.get("is_synthetic"))
        try:
            if b["kind"] == "sklearn":
                pred = _predict_sklearn(b, table)
                table = pd.concat([table, pred], axis=1)
                events += _classifier_events(table, b["name"], b["classes"], use_cfg)
            elif b["kind"] == "anomaly":
                sc = score_windows(b, table)
                table["anomaly_score"] = sc["anomaly_score"]
                table["anomaly_flag"] = sc["anomaly_flag"]
                table["anomaly_event"] = sc["anomaly_event"]
                table["anomaly_threshold"] = b["threshold"]
                w = table[(table["phase"] == "weld") & ~table["excluded"]]
                for e in detect_events(w, "anomaly_flag", "anomaly_score",
                                       use_cfg.anomaly.min_consecutive_windows,
                                       use_cfg.anomaly.max_gap_windows):
                    e["model"] = b["name"]
                    events.append(e)
            elif b["kind"] == "power":
                from .power_model import predict_power
                table[f"{b['name']}_power_w"] = predict_power(b, table)
                model_info[b["name"]] = {"levels_w": list(b.get("levels_w", []))}
            elif b["kind"] == "dl":
                pred = _predict_dl(b, out["cleaned"], fs, table, use_cfg)
                table = pd.concat([table, pred], axis=1)
                events += _classifier_events(table, b["name"], b["classes"], use_cfg)
            else:
                warnings.append(f"unknown model kind {b.get('kind')!r}")
                continue
            run.append(b["name"])
        except Exception as exc:     # one failing model must not hide the others
            logger.exception("model %s failed", b.get("name"))
            warnings.append(f"model '{b.get('name')}' failed: {exc}")
    ev_df = pd.DataFrame(events)
    return InferenceResult(
        name=name, sample_rate_hz=fs, duration_s=out["original"].size / fs, inspection=insp,
        processing=out["result"], weld_interval=out["weld_interval"], cleaned=out["cleaned"],
        original=out["original"], windows=table, events=ev_df, models_run=run,
        warnings=warnings, is_synthetic_model=synthetic, model_info=model_info)


# --------------------------------------------------------------------------- #
# Streaming scaffold (no hardware interface)
# --------------------------------------------------------------------------- #
class StreamWindower:
    """Turn arbitrary-sized chunks into the same windows as batch segmentation.

    ``push(chunk)`` returns ``(window_index, start_sample, samples)`` for each
    window completed by the chunk. Windows are identical to
    ``segmentation.window_bounds`` for the same total signal.
    """

    def __init__(self, fs: float, window_s: float, overlap: float):
        self.fs = float(fs)
        self.win = window_length_samples(fs, window_s)
        self.hop = hop_length_samples(fs, window_s, overlap)
        self._buf = np.zeros(0, dtype=np.float64)
        self._buf_start = 0         # absolute index of _buf[0]
        self._next = 0              # absolute start index of the next window
        self.n_emitted = 0

    @property
    def samples_received(self) -> int:
        return self._buf_start + self._buf.size

    def push(self, chunk: np.ndarray) -> List[Tuple[int, int, np.ndarray]]:
        chunk = np.asarray(chunk, dtype=np.float64).ravel()
        if chunk.size and not np.all(np.isfinite(chunk)):
            raise ValueError("chunk contains NaN/Inf")
        self._buf = np.concatenate([self._buf, chunk])
        out: List[Tuple[int, int, np.ndarray]] = []
        while self._next + self.win <= self._buf_start + self._buf.size:
            lo = self._next - self._buf_start
            out.append((self.n_emitted, self._next, self._buf[lo:lo + self.win].copy()))
            self.n_emitted += 1
            self._next += self.hop
        drop = self._next - self._buf_start
        if drop > 0:
            self._buf = self._buf[drop:]
            self._buf_start = self._next
        return out


class OnlineMonitor:
    """Causal window-by-window scoring with a trained anomaly bundle.

    ``conditioner(window) -> window`` is applied to each raw window before
    feature extraction (default: identity, i.e. the stream is assumed to be
    conditioned exactly like the training data). Alerts need
    ``min_consecutive_windows`` flagged windows in a row. This class performs
    NO I/O and controls NOTHING; it returns dictionaries for a human or a
    logging system to inspect.
    """

    def __init__(self, bundle: Dict[str, Any], cfg: Config, fs: float,
                 conditioner: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        if bundle.get("kind") != "anomaly":
            raise ValueError("OnlineMonitor needs an anomaly bundle")
        bad = _check_compatible(bundle, fs, cfg)
        if bad:
            raise ValueError(bad)
        self.bundle, self.cfg, self.fs = bundle, cfg, float(fs)
        self.windower = StreamWindower(fs, cfg.segmentation.window_s, cfg.segmentation.overlap)
        self.conditioner = conditioner or (lambda w: w)
        self._rows: List[Dict[str, float]] = []
        self._coarse: List[np.ndarray] = []
        self._run = 0
        self._hist = max(cfg.features.abnormal_history_n, cfg.features.moving_window_n) + 1

    def process_chunk(self, chunk: np.ndarray) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        hop_s = seconds_to_hop(self.cfg)
        for idx, start, seg in self.windower.push(chunk):
            feats, coarse = window_features(self.conditioner(seg), self.fs, self.cfg)
            self._rows.append(feats)
            self._coarse.append(coarse)
            self._rows = self._rows[-self._hist:]
            self._coarse = self._coarse[-self._hist:]
            df = add_temporal_features(pd.DataFrame(self._rows), np.asarray(self._coarse),
                                       hop_s, self.cfg)
            last = df.iloc[[-1]]
            score = float(-self.bundle["pipeline"].score_samples(
                last[self.bundle["feature_columns"]])[0])
            flag = score > self.bundle["threshold"]
            self._run = self._run + 1 if flag else 0
            results.append({
                "window_index": idx, "start_s": start / self.fs,
                "end_s": (start + self.windower.win) / self.fs, "anomaly_score": score,
                "threshold": float(self.bundle["threshold"]), "flag": bool(flag),
                "alert": self._run >= self.cfg.anomaly.min_consecutive_windows,
                "notice": "unconfirmed acoustic anomaly; experimental; not a safety signal"})
        return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    from .cli_utils import add_common_args, config_from_args
    ap = argparse.ArgumentParser(description="Analyse a welding recording with trained models")
    ap.add_argument("recording")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model files (default: every model in models/)")
    ap.add_argument("--channel", default=None)
    add_common_args(ap)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    models = args.models if args.models is not None else list_models(cfg.paths.models)
    ch: Union[int, str, None] = args.channel
    if ch is not None and ch != "mean":
        ch = int(ch)
    try:
        res = analyse_recording(args.recording, models, cfg, channel=ch)
    except (AudioLoadError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print("\n".join(res.summary_lines()))
    out_dir = cfg.paths.reports
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"inference_{res.name}.csv"
    res.windows.to_csv(csv, index=False)
    print(f"window table: {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
