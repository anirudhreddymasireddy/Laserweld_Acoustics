"""Sliding-window segmentation of welding recordings.

Purpose
-------
Cut a continuous recording into (optionally overlapping) windows and record,
for each window, everything needed to trace it back: experiment ID, start and
end timestamps, sampling frequency, window number, phase (pre / weld / post)
and the weld-level label(s) when known.

Window defaults: 0.5 s, 50 % overlap (both configurable, see
``SegmentationConfig``). Only complete windows are produced; a partial tail
is dropped, never zero-padded (padding would fabricate signal).

Important scientific notes
--------------------------
* Window labels are *inherited from the weld* (the label of the whole
  experiment). A weld labelled "porosity" can contain many windows that
  sound normal. Window-level metrics therefore describe weak labels. Use
  ``defect_onset_s`` / ``defect_end_s`` (when known) for event-level checks.
* Windows from one experiment must stay together in a data split. That is
  enforced in ``training_common.grouped_split``; the ``experiment_id`` column
  is the grouping key.

Inputs / outputs
----------------
``window_bounds``              sample bounds of all windows of a signal
``detect_weld_interval``       find the active (welding) part of a signal
``resolve_weld_interval``      metadata interval, else detected, else whole
``window_table_from_signal``   per-window table for one signal
``build_window_table``         table for a whole dataset (reads audio)
``load_waveform_windows``      (N, samples) float32 matrix for the 1D CNN
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .config import Config, SegmentationConfig, default_config
from .interference import (
    MANUAL_REASON,
    LabelledInterval,
    label_intervals,
    parse_intervals,
    read_sidecar_intervals,
    window_exclusions,
)
from .data_loader import (
    AudioLoadError,
    amplitude_scale_for_row,
    channel_for_row,
    format_labels,
    load_audio,
    parse_labels,
    recording_path,
)

logger = logging.getLogger(__name__)

WINDOW_TABLE_COLUMNS = [
    "experiment_id", "group_id", "window_index", "start_s", "end_s", "start_sample",
    "end_sample", "sample_rate_hz", "phase", "labels", "n_labels",
    "is_synthetic", "defect_onset_s", "defect_end_s", "in_defect_interval",
    "filename", "channel", "laser_power_w", "excluded", "exclusion_reason",
    "amplitude_scale",
]


# --------------------------------------------------------------------------- #
# Window geometry
# --------------------------------------------------------------------------- #
def window_length_samples(fs: float, window_s: float) -> int:
    n = int(round(window_s * fs))
    if n < 2:
        raise ValueError(f"window of {window_s}s at {fs} Hz has < 2 samples")
    return n


def hop_length_samples(fs: float, window_s: float, overlap: float) -> int:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    return max(1, int(round(window_length_samples(fs, window_s) * (1.0 - overlap))))


def window_bounds(n_samples: int, fs: float, window_s: float, overlap: float
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Start/end sample indices (end exclusive) of all COMPLETE windows."""
    win = window_length_samples(fs, window_s)
    hop = hop_length_samples(fs, window_s, overlap)
    if n_samples < win:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    n = (n_samples - win) // hop + 1
    starts = np.arange(n, dtype=np.int64) * hop
    return starts, starts + win


# --------------------------------------------------------------------------- #
# Weld-interval detection
# --------------------------------------------------------------------------- #
@dataclass
class WeldInterval:
    start_s: float
    end_s: float
    source: str        # "metadata" | "detected" | "whole_recording"
    note: str = ""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


def _runs(mask: np.ndarray) -> List[Tuple[int, int, bool]]:
    """Run-length encode a boolean mask as (start, end_exclusive, value)."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    change = np.flatnonzero(np.diff(m.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [m.size]))
    return [(int(s), int(e), bool(m[s])) for s, e in zip(starts, ends)]


def frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    """RMS of consecutive non-overlapping frames (tail dropped)."""
    n = x.size // frame
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1))


def detect_weld_interval(x: np.ndarray, fs: float, frame_s: float = 0.05,
                         rms_ratio: float = 3.0, min_gap_s: float = 0.2
                         ) -> WeldInterval:
    """Find the longest active (welding) section by frame RMS.

    The noise floor is the 10th percentile of frame RMS. If the recording has
    no clearly quieter section (high/floor < ``rms_ratio``) the whole
    recording is treated as welding. This is a heuristic: if the exact weld
    timing matters, give ``weld_start_s`` / ``weld_end_s`` in metadata.
    """
    duration = x.size / fs
    frame = max(1, int(round(frame_s * fs)))
    rms = frame_rms(x, frame)
    if rms.size < 4:
        return WeldInterval(0.0, duration, "whole_recording",
                            "too short to detect a weld interval")
    floor = float(np.percentile(rms, 10))
    high = float(np.percentile(rms, 95))
    if floor <= 0:
        floor = max(high * 1e-3, 1e-12)
    if high / floor < rms_ratio:
        return WeldInterval(0.0, duration, "whole_recording",
                            "no clearly quieter section found")
    thr = min(floor * rms_ratio, float(np.sqrt(floor * high)))
    active = rms > thr
    gap_frames = max(1, int(round(min_gap_s / (frame / fs))))
    for s, e, v in _runs(active):
        if (not v) and (e - s) <= gap_frames and s > 0 and e < active.size:
            active[s:e] = True
    runs = [(s, e) for s, e, v in _runs(active) if v]
    if not runs:
        return WeldInterval(0.0, duration, "whole_recording",
                            "no active frames above threshold")
    s, e = max(runs, key=lambda r: r[1] - r[0])
    return WeldInterval(s * frame / fs, min(duration, e * frame / fs), "detected",
                        f"RMS threshold {thr:.3g} (floor {floor:.3g})")


def resolve_weld_interval(x: np.ndarray, fs: float,
                          row: Optional[Union[pd.Series, Dict[str, Any]]],
                          seg: SegmentationConfig) -> WeldInterval:
    """Metadata interval > automatic detection > whole recording."""
    duration = x.size / fs
    ws = we = np.nan
    if row is not None:
        ws = row.get("weld_start_s", np.nan)
        we = row.get("weld_end_s", np.nan)
    ws = float(ws) if ws is not None and pd.notna(ws) else np.nan
    we = float(we) if we is not None and pd.notna(we) else np.nan
    if not np.isnan(ws) or not np.isnan(we):
        start = 0.0 if np.isnan(ws) else max(0.0, ws)
        end = duration if np.isnan(we) else min(duration, we)
        if end > start:
            return WeldInterval(start, end, "metadata")
    if seg.auto_detect_weld_interval:
        return detect_weld_interval(x, fs, seg.weld_detect_frame_s,
                                    seg.weld_detect_rms_ratio,
                                    seg.weld_detect_min_gap_s)
    return WeldInterval(0.0, duration, "whole_recording",
                        "auto detection disabled")


# --------------------------------------------------------------------------- #
# Window tables
# --------------------------------------------------------------------------- #
def _num(row: Any, key: str) -> float:
    v = row.get(key, np.nan) if row is not None else np.nan
    return float(v) if v is not None and pd.notna(v) else np.nan


def _group(row: Any, experiment_id: str) -> str:
    """group_id of a metadata row; falls back to the recording's own ID."""
    v = row.get("group_id") if row is not None else None
    if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
        return experiment_id
    return str(v).strip()


def window_table_from_signal(n_samples: int, fs: float, experiment_id: str,
                             seg: SegmentationConfig,
                             weld_interval: Optional[WeldInterval] = None,
                             row: Optional[Union[pd.Series, Dict[str, Any]]] = None,
                             excluded: Optional[Sequence[LabelledInterval]] = None,
                             min_overlap_fraction: float = 0.1
                             ) -> pd.DataFrame:
    """Table with one row per window of a signal of ``n_samples`` samples.

    ``excluded``: flagged stretches ``(start_s, end_s, reason)`` (voices, manual marks). A window
    covered by them for at least ``min_overlap_fraction`` gets ``excluded=True`` and the reason.
    """
    starts, ends = window_bounds(n_samples, fs, seg.window_s, seg.overlap)
    n = starts.size
    t0, t1 = starts / fs, ends / fs
    centre = 0.5 * (t0 + t1)
    phase = np.full(n, "weld", dtype=object)
    if weld_interval is not None:
        phase[centre < weld_interval.start_s] = "pre"
        phase[centre >= weld_interval.end_s] = "post"
    labels = parse_labels(row.get("labels") if row is not None else "")
    onset, d_end = _num(row, "defect_onset_s"), _num(row, "defect_end_s")
    if np.isnan(onset):
        in_defect = np.zeros(n, dtype=bool)
    else:
        stop = np.inf if np.isnan(d_end) else d_end
        in_defect = (t1 > onset) & (t0 < stop)
    reasons = window_exclusions(t0.tolist(), t1.tolist(), list(excluded or []),
                                min_overlap_fraction)
    df = pd.DataFrame({
        "experiment_id": experiment_id,
        "group_id": _group(row, experiment_id),
        "window_index": np.arange(n, dtype=int),
        "start_s": t0, "end_s": t1,
        "start_sample": starts, "end_sample": ends,
        "sample_rate_hz": float(fs),
        "phase": phase,
        "labels": format_labels(labels),
        "n_labels": len(labels),
        "is_synthetic": bool(row.get("is_synthetic", False)) if row is not None else False,
        "defect_onset_s": onset, "defect_end_s": d_end,
        "in_defect_interval": in_defect,
        "laser_power_w": _num(row, "laser_power_w"),
        "amplitude_scale": _num(row, "amplitude_scale"),
        "excluded": [bool(r) for r in reasons],
        "exclusion_reason": reasons,
        "filename": str(row.get("filename", "")) if row is not None else "",
        "channel": str(row.get("channel", "")) if row is not None else "",
    })
    return df[WINDOW_TABLE_COLUMNS]


def row_exclusions(row: Union[pd.Series, Dict[str, Any]], cfg: Config
                   ) -> List[LabelledInterval]:
    """Stretches to leave out for one recording: those typed into the metadata plus the ones
    the cleaning stage flagged (read from its processing log). May raise ``ValueError`` for
    a malformed ``exclude_intervals_s``."""
    out = label_intervals(parse_intervals(row.get("exclude_intervals_s")), MANUAL_REASON)
    if cfg.interference.enabled and cfg.interference.exclude_flagged_windows:
        side = recording_path(row, cfg, "cleaned").with_suffix(".processing.json")
        out += read_sidecar_intervals(side)
    return out


def build_window_table(meta: pd.DataFrame, cfg: Optional[Config] = None,
                       source: Optional[str] = None
                       ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Segment every recording listed in ``meta``.

    Returns ``(windows, weld_intervals, skipped)``. Unreadable recordings are
    skipped and listed in ``skipped`` (never silently dropped).
    """
    cfg = cfg or default_config()
    source = source or cfg.features.source
    tables, intervals, skipped = [], [], []
    for _, row in meta.iterrows():
        eid = str(row["experiment_id"])
        path = recording_path(row, cfg, source)
        try:
            rec = load_audio(path, channel_for_row(row, cfg) if source == "raw" else 0)
        except AudioLoadError as exc:
            skipped.append(f"{eid}: {exc}")
            logger.warning("skipping %s: %s", eid, exc)
            continue
        wi = resolve_weld_interval(rec.samples, rec.sample_rate, row, cfg.segmentation)
        try:
            excl = row_exclusions(row, cfg)
        except ValueError as exc:
            skipped.append(f"{eid}: exclude_intervals_s: {exc}")
            continue
        tab = window_table_from_signal(rec.n_samples, rec.sample_rate, eid, cfg.segmentation,
                                       wi, row, excl, cfg.interference.window_overlap_fraction)
        if tab.empty:
            skipped.append(f"{eid}: shorter than one window "
                           f"({cfg.segmentation.window_s}s)")
            continue
        tables.append(tab)
        intervals.append({"experiment_id": eid, "weld_start_s": wi.start_s,
                          "weld_end_s": wi.end_s, "source": wi.source,
                          "note": wi.note, "duration_s": rec.duration_s,
                          "sample_rate_hz": rec.sample_rate})
    windows = (pd.concat(tables, ignore_index=True) if tables
               else pd.DataFrame(columns=WINDOW_TABLE_COLUMNS))
    return windows, pd.DataFrame(intervals), skipped


def extract_window(x: np.ndarray, start: int, end: int) -> np.ndarray:
    return x[int(start):int(end)]


def iter_experiment_signals(table: pd.DataFrame, cfg: Config,
                            source: Optional[str] = None):
    """Yield ``(experiment_id, rows, signal, fs)`` per experiment in ``table``.

    Files are read once per experiment. Raises ``AudioLoadError`` when a file
    that the table refers to can no longer be read.
    """
    source = source or cfg.features.source
    for eid, rows in table.groupby("experiment_id", sort=False):
        first = rows.iloc[0]
        ch = first.get("channel", "")
        if source == "raw" and str(ch).strip() and str(ch).lower() != "nan":
            channel: Union[int, str] = "mean" if str(ch) == "mean" else int(float(ch))
        else:
            channel = cfg.load.channel if source == "raw" else 0
        rec = load_audio(recording_path(first, cfg, source), channel)
        x = rec.samples
        if source == "raw":                    # cleaned files already carry the factor
            scale = amplitude_scale_for_row(first, cfg)
            if scale is not None:
                x = x * scale
        yield eid, rows, x, rec.sample_rate


def load_waveform_windows(table: pd.DataFrame, cfg: Optional[Config] = None,
                          source: Optional[str] = None) -> np.ndarray:
    """Raw-waveform matrix ``(len(table), samples_per_window)`` float32.

    Rows follow the order of ``table``. All windows must have equal length
    (guaranteed when the table comes from one segmentation configuration and
    one sampling rate).
    """
    cfg = cfg or default_config()
    if table.empty:
        return np.zeros((0, 0), dtype=np.float32)
    lengths = (table["end_sample"] - table["start_sample"]).unique()
    if lengths.size != 1:
        raise ValueError(f"windows have unequal lengths {lengths.tolist()}; "
                         "use one sampling rate and window length")
    out = np.zeros((len(table), int(lengths[0])), dtype=np.float32)
    position = {idx: i for i, idx in enumerate(table.index)}
    for _, rows, x, _fs in iter_experiment_signals(table, cfg, source):
        for idx, r in rows.iterrows():
            seg = x[int(r["start_sample"]):int(r["end_sample"])]
            if seg.size != out.shape[1]:
                raise ValueError(
                    f"window {r['experiment_id']}#{r['window_index']} exceeds the "
                    "file length; was the audio changed after segmentation?")
            out[position[idx]] = seg
    return out


def segmentation_summary(windows: pd.DataFrame) -> pd.DataFrame:
    """Windows per experiment and phase (for reports)."""
    if windows.empty:
        return pd.DataFrame()
    return (windows.groupby(["experiment_id", "phase"]).size()
            .unstack(fill_value=0).reset_index())


def check_sequence(windows: pd.DataFrame) -> List[str]:
    """Sanity checks on a window table; returns a list of problems."""
    problems: List[str] = []
    for eid, g in windows.groupby("experiment_id"):
        if not (np.diff(g["start_s"].to_numpy()) > 0).all():
            problems.append(f"{eid}: window start times are not increasing")
        if g["window_index"].tolist() != list(range(len(g))):
            problems.append(f"{eid}: window_index is not 0..n-1")
        if g["sample_rate_hz"].nunique() != 1:
            problems.append(f"{eid}: multiple sampling rates")
    return problems


def window_params_from_config(cfg: Config) -> Dict[str, Any]:
    s = cfg.segmentation
    return {"window_s": s.window_s, "overlap": s.overlap}


def seconds_to_hop(cfg: Config) -> float:
    """Time between consecutive window starts (s)."""
    s = cfg.segmentation
    return s.window_s * (1.0 - s.overlap)


__all__: Sequence[str] = [
    "WINDOW_TABLE_COLUMNS", "WeldInterval", "window_length_samples",
    "hop_length_samples", "window_bounds", "detect_weld_interval",
    "resolve_weld_interval", "window_table_from_signal", "build_window_table",
    "load_waveform_windows", "iter_experiment_signals", "frame_rms",
    "segmentation_summary", "check_sequence", "seconds_to_hop",
]
