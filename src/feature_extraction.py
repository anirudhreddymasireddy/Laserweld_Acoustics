"""Acoustic feature extraction for windows of a welding recording.

Feature families (column prefixes)
----------------------------------
``td_``  time domain: mean, mean |x|, RMS, peak, min, max, std, variance,
         crest factor, zero-crossing rate, skewness, kurtosis, peak-to-peak,
         transient count / fraction / maximum robust z.
``fd_``  frequency domain (Welch PSD, limited to the *effective* bandwidth):
         dominant frequency, strongest spectral peaks, centroid, bandwidth,
         roll-off, flatness, entropy, total energy, band energies and ratios.
``tf_``  time-frequency: MFCC (+ delta, delta-delta) from a Mel filterbank,
         LFCC from a *linear*-frequency filterbank (for comparison with Mel),
         spectral flux inside the window, wavelet and wavelet-packet energy.
``tp_``  temporal context across consecutive windows of the SAME experiment:
         moving RMS / std, change of dominant frequency and centroid, spectral
         flux between consecutive windows, relative change of spectral energy,
         moving transient count, rate of change, abnormal-run duration.

All temporal features are causal (they use only the current and earlier
windows), so they can be reproduced in real-time monitoring and cannot leak
information between experiments.

Design notes
------------
* Mel scaling is not assumed to be optimal for industrial sound; LFCC is
  computed alongside so the two representations can be compared with
  ``train_random_forest.compare_feature_groups``.
* The usable band is ``HardwareConfig.effective_bandwidth_hz(fs)``: no
  feature uses frequencies above the recorded, guarded bandwidth.
* Digital silence yields zero-valued spectral features, not NaN.
* All values are finite after ``sanitize_features``.

Output
------
``extract_features(window_table, cfg)`` -> DataFrame with the window columns
(experiment ID, start/end time, ...) plus feature columns. The pipeline
saves it as ``data/processed/features.csv``.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import signal as sps
from scipy import stats as sstats

from .config import Config, default_config
from .segmentation import (
    WeldInterval,
    _runs,
    frame_rms,
    iter_experiment_signals,
    seconds_to_hop,
    window_table_from_signal,
)

logger = logging.getLogger(__name__)
_TINY = 1e-30

FEATURE_PREFIXES = ("td_", "fd_", "tf_", "tp_")
FEATURE_GROUP_PATTERNS: Dict[str, str] = {
    "time": r"^td_",
    "frequency": r"^fd_",
    "mfcc": r"^tf_(mfcc|dmfcc|ddmfcc)",
    "lfcc": r"^tf_lfcc",
    "flux": r"^tf_flux",
    "wavelet": r"^tf_(wav|wp)_",
    "temporal": r"^tp_",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def feature_columns(df: pd.DataFrame, groups: Optional[Sequence[str]] = None
                    ) -> List[str]:
    """Names of feature columns, optionally restricted to named groups."""
    cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    if groups is None:
        return cols
    unknown = [g for g in groups if g not in FEATURE_GROUP_PATTERNS]
    if unknown:
        raise KeyError(f"unknown feature group(s) {unknown}; "
                       f"available: {sorted(FEATURE_GROUP_PATTERNS)}")
    rx = re.compile("|".join(FEATURE_GROUP_PATTERNS[g] for g in groups))
    return [c for c in cols if rx.search(c)]


def feature_group_of(column: str) -> str:
    for name, pat in FEATURE_GROUP_PATTERNS.items():
        if re.search(pat, column):
            return name
    return "other"


def band_edges(fs: float, cfg: Config) -> List[float]:
    """Band edges (Hz) clipped to the effective bandwidth of this recording."""
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    base = cfg.features.band_edges_hz or cfg.features.default_band_edges_hz
    edges = sorted({float(e) for e in base if 0 <= e < bw})
    if not edges or edges[0] > 0:
        edges = [0.0] + edges
    edges.append(float(bw))
    return edges


def _band_label(lo: float, hi: float) -> str:
    return f"{int(round(lo))}_{int(round(hi))}Hz"


# --------------------------------------------------------------------------- #
# A. Time-domain features
# --------------------------------------------------------------------------- #
def time_domain_features(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    std = float(np.std(x))
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if std < 1e-15:
        skew = kurt = 0.0
    else:
        skew = float(sstats.skew(x))
        kurt = float(sstats.kurtosis(x))      # excess (Fisher) kurtosis
    sign = np.signbit(x).astype(np.int8)
    zcr = float(np.mean(np.abs(np.diff(sign)))) if x.size > 1 else 0.0
    return {
        "td_mean": float(np.mean(x)),
        "td_mean_abs": float(np.mean(np.abs(x))),
        "td_rms": rms,
        "td_peak": peak,
        "td_min": xmin,
        "td_max": xmax,
        "td_std": std,
        "td_var": std ** 2,
        "td_crest_factor": peak / rms if rms > 0 else 0.0,
        "td_zero_crossing_rate": zcr,
        "td_skewness": skew,
        "td_kurtosis": kurt,
        "td_peak_to_peak": xmax - xmin,
    }


def transient_features(x: np.ndarray, fs: float, frame_s: float, mad_k: float
                       ) -> Dict[str, float]:
    """Count short-lived energy bursts inside a window.

    The signal is cut into ``frame_s`` frames. A frame is transient if its RMS
    exceeds the window median by ``mad_k`` robust standard deviations
    (1.4826 * MAD, floored at 1 % of the median). Contiguous transient frames
    count as one event.
    """
    frame = max(1, int(round(frame_s * fs)))
    rms = frame_rms(np.asarray(x, dtype=np.float64), frame)
    if rms.size < 8:
        return {"td_transient_count": 0.0, "td_transient_fraction": 0.0,
                "td_transient_max_z": 0.0}
    med = float(np.median(rms))
    mad = 1.4826 * float(np.median(np.abs(rms - med)))
    scale = max(mad, 0.01 * med, _TINY)
    z = (rms - med) / scale
    flag = z > mad_k
    count = sum(1 for _, _, v in _runs(flag) if v)
    return {"td_transient_count": float(count),
            "td_transient_fraction": float(np.mean(flag)),
            "td_transient_max_z": float(min(np.max(z), 1e3))}


# --------------------------------------------------------------------------- #
# B. Frequency-domain features
# --------------------------------------------------------------------------- #
def _zero_spectral_features(fs: float, cfg: Config) -> Dict[str, float]:
    out: Dict[str, float] = {
        "fd_dominant_freq_hz": 0.0, "fd_n_peaks": 0.0, "fd_centroid_hz": 0.0,
        "fd_bandwidth_hz": 0.0, "fd_rolloff_hz": 0.0, "fd_flatness": 0.0,
        "fd_entropy": 0.0, "fd_total_energy": 0.0,
    }
    for i in range(cfg.features.n_spectral_peaks):
        out[f"fd_peak{i + 1}_freq_hz"] = 0.0
        out[f"fd_peak{i + 1}_db"] = 0.0
    e = band_edges(fs, cfg)
    for lo, hi in zip(e[:-1], e[1:]):
        out[f"fd_band_energy_{_band_label(lo, hi)}"] = 0.0
        out[f"fd_band_ratio_{_band_label(lo, hi)}"] = 0.0
    return out


def spectral_features(x: np.ndarray, fs: float, cfg: Config
                      ) -> Tuple[Dict[str, float], np.ndarray]:
    """Welch-PSD features and a coarse (magnitude) spectrum for flux.

    Returns ``(features, coarse_spectrum)``. The coarse spectrum has
    ``features.coarse_spectrum_bins`` linear bins up to the effective
    bandwidth; it is used to compute spectral flux between windows.
    """
    fc = cfg.features
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    x = np.asarray(x, dtype=np.float64)
    nper = int(min(fc.welch_nperseg, x.size))
    f, p = sps.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2,
                     detrend="constant", scaling="density")
    m = (f > 0) & (f <= bw)
    f, p = f[m], p[m]
    coarse = np.zeros(fc.coarse_spectrum_bins)
    if f.size < 4 or float(p.sum()) <= 0:
        return _zero_spectral_features(fs, cfg), coarse

    df = float(f[1] - f[0])
    total = float(p.sum())
    pn = p / total
    centroid = float(np.sum(f * pn))
    spread = float(np.sqrt(np.sum(((f - centroid) ** 2) * pn)))
    k = int(np.searchsorted(np.cumsum(pn), fc.rolloff_percent))
    rolloff = float(f[min(k, f.size - 1)])
    flatness = float(np.exp(np.mean(np.log(p + _TINY))) / (np.mean(p) + _TINY))
    entropy = float(-np.sum(pn * np.log2(pn + _TINY)) / np.log2(pn.size))
    pdb = 10.0 * np.log10(p + _TINY)
    peaks, _ = sps.find_peaks(pdb, prominence=fc.peak_min_prominence_db)
    order = peaks[np.argsort(pdb[peaks])[::-1]][:fc.n_spectral_peaks] if peaks.size else peaks
    floor_db = float(pdb.min())

    feats: Dict[str, float] = {
        "fd_dominant_freq_hz": float(f[int(np.argmax(p))]),
        "fd_n_peaks": float(peaks.size),
        "fd_centroid_hz": centroid,
        "fd_bandwidth_hz": spread,
        "fd_rolloff_hz": rolloff,
        "fd_flatness": flatness,
        "fd_entropy": entropy,
        "fd_total_energy": total * df,
    }
    for i in range(fc.n_spectral_peaks):
        if i < len(order):
            feats[f"fd_peak{i + 1}_freq_hz"] = float(f[order[i]])
            feats[f"fd_peak{i + 1}_db"] = float(pdb[order[i]])
        else:
            feats[f"fd_peak{i + 1}_freq_hz"] = 0.0
            feats[f"fd_peak{i + 1}_db"] = floor_db
    edges = band_edges(fs, cfg)
    for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = j == len(edges) - 2
        mb = (f >= lo) & ((f <= hi) if last else (f < hi))
        e = float(p[mb].sum() * df)
        feats[f"fd_band_energy_{_band_label(lo, hi)}"] = e
        feats[f"fd_band_ratio_{_band_label(lo, hi)}"] = e / (total * df)
    bins = np.linspace(0.0, bw, fc.coarse_spectrum_bins + 1)
    coarse = np.sqrt(np.histogram(f, bins=bins, weights=p)[0] * df)
    return feats, coarse


# --------------------------------------------------------------------------- #
# C. Time-frequency features
# --------------------------------------------------------------------------- #
def stft_magnitude(x: np.ndarray, fs: float, n_fft: int, hop: int, fmax: float
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """STFT magnitude restricted to ``f <= fmax``; returns (freqs, mag)."""
    nfft = int(min(n_fft, x.size))
    hop = int(max(1, min(hop, nfft // 2)))
    f, _, z = sps.stft(x, fs=fs, window="hann", nperseg=nfft, noverlap=nfft - hop,
                       boundary=None, padded=False)
    keep = f <= fmax
    return f[keep], np.abs(z[keep])


def linear_filterbank(freqs: np.ndarray, n_filters: int, fmax: float) -> np.ndarray:
    """Triangular filters equally spaced on a LINEAR frequency axis."""
    edges = np.linspace(0.0, fmax, n_filters + 2)
    fb = np.zeros((n_filters, freqs.size))
    for i in range(n_filters):
        lo, ce, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / max(ce - lo, _TINY)
        down = (hi - freqs) / max(hi - ce, _TINY)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def _stats(prefix: str, mat: np.ndarray) -> Dict[str, float]:
    """Mean and std over time for each row (coefficient) of ``mat``."""
    out: Dict[str, float] = {}
    for k in range(mat.shape[0]):
        out[f"{prefix}{k + 1:02d}_mean"] = float(np.mean(mat[k]))
        out[f"{prefix}{k + 1:02d}_std"] = float(np.std(mat[k]))
    return out


def _delta(m: np.ndarray, order: int) -> np.ndarray:
    import librosa
    n_frames = m.shape[1]
    width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
    if width < 3:
        return np.zeros_like(m)
    return librosa.feature.delta(m, width=width, order=order, axis=-1)


def cepstral_features(x: np.ndarray, fs: float, cfg: Config) -> Dict[str, float]:
    """MFCC (+deltas) on the Mel scale and LFCC on a linear scale."""
    fc = cfg.features
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    feats: Dict[str, float] = {}
    nfft = int(min(fc.n_fft, x.size))
    hop = int(max(1, min(fc.hop_length, nfft // 2)))
    if fc.include_mfcc:
        import librosa
        mf = librosa.feature.mfcc(y=x.astype(np.float64), sr=fs, n_mfcc=fc.n_mfcc,
                                  n_fft=nfft, hop_length=hop, n_mels=fc.n_mels,
                                  fmax=bw)
        feats.update(_stats("tf_mfcc", mf))
        feats.update(_stats("tf_dmfcc", _delta(mf, 1)))
        feats.update(_stats("tf_ddmfcc", _delta(mf, 2)))
    if fc.include_lfcc:
        f, mag = stft_magnitude(x, fs, nfft, hop, bw)
        fb = linear_filterbank(f, fc.n_linear_filters, bw)
        log_e = np.log(fb @ (mag ** 2) + 1e-20)
        lf = sfft.dct(log_e, type=2, axis=0, norm="ortho")[:fc.n_lfcc]
        feats.update(_stats("tf_lfcc", lf))
    return feats


def flux_features(x: np.ndarray, fs: float, cfg: Config) -> Dict[str, float]:
    """Spectral flux between consecutive STFT frames inside the window."""
    fc = cfg.features
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    _, mag = stft_magnitude(x, fs, fc.n_fft, fc.hop_length, bw)
    if mag.shape[1] < 2:
        return {"tf_flux_mean": 0.0, "tf_flux_std": 0.0, "tf_flux_max": 0.0}
    flux = np.linalg.norm(np.diff(mag, axis=1), axis=0) / np.sqrt(mag.shape[0])
    return {"tf_flux_mean": float(flux.mean()), "tf_flux_std": float(flux.std()),
            "tf_flux_max": float(flux.max())}


def wavelet_features(x: np.ndarray, cfg: Config) -> Dict[str, float]:
    """Relative energy per wavelet decomposition level + wavelet entropy,
    and (optionally) wavelet-packet node energies.

    Level ``Dk`` covers roughly ``[fs/2^(k+1), fs/2^k]``; ``A{L}`` is the
    remaining low band ``[0, fs/2^(L+1)]``.
    """
    import pywt
    fc = cfg.features
    feats: Dict[str, float] = {}
    w = pywt.Wavelet(fc.wavelet)
    max_lvl = pywt.dwt_max_level(x.size, w.dec_len)
    lvl = int(min(fc.wavelet_level, max_lvl))
    names = [f"A{fc.wavelet_level}"] + [f"D{k}" for k in range(fc.wavelet_level, 0, -1)]
    rel = np.zeros(len(names))
    if lvl >= 1:
        coeffs = pywt.wavedec(x, w, level=lvl)
        energy = np.array([float(np.sum(c ** 2)) for c in coeffs])
        total = energy.sum()
        if total > 0:
            r = energy / total
            # Decomposition order is (A_lvl, D_lvl, ..., D_1). Keep the low band
            # in the "A" slot and the details aligned to D_lvl..D_1; levels the
            # window is too short for stay at zero (names remain consistent).
            rel[0] = r[0]
            rel[len(names) - lvl:] = r[1:]
    for n, v in zip(names, rel):
        feats[f"tf_wav_rel_{n}"] = float(v)
    feats["tf_wav_entropy"] = float(-np.sum(rel * np.log2(rel + _TINY)))
    if fc.include_wavelet_packet:
        n_nodes = 2 ** fc.wavelet_packet_level
        wp_rel = np.zeros(n_nodes)
        if pywt.dwt_max_level(x.size, w.dec_len) >= fc.wavelet_packet_level:
            wp = pywt.WaveletPacket(data=x, wavelet=w, mode="symmetric",
                                    maxlevel=fc.wavelet_packet_level)
            nodes = wp.get_level(fc.wavelet_packet_level, order="freq")
            e = np.array([float(np.sum(n.data ** 2)) for n in nodes])
            if e.sum() > 0:
                wp_rel = e / e.sum()
        for k, v in enumerate(wp_rel):
            feats[f"tf_wp_rel_{k}"] = float(v)
    return feats


# --------------------------------------------------------------------------- #
# Per-window driver
# --------------------------------------------------------------------------- #
def window_features(x: np.ndarray, fs: float, cfg: Optional[Config] = None
                    ) -> Tuple[Dict[str, float], np.ndarray]:
    """All within-window features of one window ``x``.

    Returns ``(features, coarse_spectrum)``. The coarse spectrum is needed
    only for the between-window spectral flux (``tp_`` features).
    """
    cfg = cfg or default_config()
    x = np.asarray(x, dtype=np.float64)
    if x.size < 16:
        raise ValueError(f"window too short ({x.size} samples) for feature extraction")
    feats: Dict[str, float] = {}
    feats.update(time_domain_features(x))
    feats.update(transient_features(x, fs, cfg.features.transient_frame_s,
                                    cfg.features.transient_mad_k))
    spec, coarse = spectral_features(x, fs, cfg)
    feats.update(spec)
    feats.update(cepstral_features(x, fs, cfg))
    feats.update(flux_features(x, fs, cfg))
    feats.update(wavelet_features(x, cfg))
    return feats, coarse


# --------------------------------------------------------------------------- #
# D. Temporal (cross-window, causal) features
# --------------------------------------------------------------------------- #
def _rolling_slope(values: np.ndarray, n: int, dt: float) -> np.ndarray:
    """Least-squares slope (units per second) over the last ``n`` samples."""
    out = np.zeros(values.size)
    for i in range(values.size):
        seg = values[max(0, i - n + 1):i + 1]
        if seg.size < 2:
            continue
        t = np.arange(seg.size) * dt
        t = t - t.mean()
        out[i] = float(np.sum(t * (seg - seg.mean())) / np.sum(t ** 2))
    return out


def add_temporal_features(f: pd.DataFrame, coarse: np.ndarray, hop_s: float,
                          cfg: Config) -> pd.DataFrame:
    """Append ``tp_`` columns. ``f`` holds the per-window features of ONE
    experiment in time order; ``coarse`` the matching coarse spectra."""
    fc = cfg.features
    n = len(f)
    N = max(1, fc.moving_window_n)
    out = pd.DataFrame(index=f.index)
    rms = f["td_rms"].to_numpy(dtype=float)
    ser = pd.Series(rms)
    out["tp_moving_rms"] = np.sqrt((ser ** 2).rolling(N, min_periods=1).mean()).to_numpy()
    out["tp_moving_std_rms"] = ser.rolling(N, min_periods=1).std(ddof=0).fillna(0.0).to_numpy()
    out["tp_delta_dominant_freq_hz"] = f["fd_dominant_freq_hz"].diff().fillna(0.0).to_numpy()
    out["tp_delta_centroid_hz"] = f["fd_centroid_hz"].diff().fillna(0.0).to_numpy()

    flux = np.zeros(n)
    if n > 1:
        prev = coarse[:-1]
        flux[1:] = (np.linalg.norm(coarse[1:] - prev, axis=1)
                    / (np.linalg.norm(prev, axis=1) + _TINY))
    out["tp_spectral_flux_between_windows"] = flux

    en = f["fd_total_energy"].to_numpy(dtype=float)
    rel = np.zeros(n)
    if n > 1:
        rel[1:] = (en[1:] - en[:-1]) / (en[:-1] + _TINY)
    out["tp_rel_change_spectral_energy"] = np.clip(rel, -1e3, 1e3)
    out["tp_transient_count_moving"] = (
        f["td_transient_count"].rolling(N, min_periods=1).sum().to_numpy())
    out["tp_rate_of_change_rms_per_s"] = _rolling_slope(rms, N, hop_s)
    out["tp_rate_of_change_centroid_hz_per_s"] = _rolling_slope(
        f["fd_centroid_hz"].to_numpy(dtype=float), N, hop_s)

    # causal "abnormal run": robust z of RMS vs. the preceding history
    run = np.zeros(n)
    count = 0
    for i in range(n):
        hist = rms[max(0, i - fc.abnormal_history_n):i]
        abnormal = False
        if hist.size >= 5:
            med = float(np.median(hist))
            mad = 1.4826 * float(np.median(np.abs(hist - med)))
            z = (rms[i] - med) / max(mad, 0.01 * med, _TINY)
            abnormal = abs(z) > fc.abnormal_z
        count = count + 1 if abnormal else 0
        run[i] = count * hop_s
    out["tp_abnormal_run_s"] = run
    return pd.concat([f, out], axis=1)


# --------------------------------------------------------------------------- #
# Dataset-level extraction
# --------------------------------------------------------------------------- #
# Columns kept for traceability: experiment_id, start/end times and the file name.
DROP_FROM_FEATURES: List[str] = []


def extract_recording_features(x: np.ndarray, fs: float, table: pd.DataFrame,
                               cfg: Config) -> pd.DataFrame:
    """Features for every window row of ``table`` (one experiment)."""
    table = table.sort_values("window_index")
    rows, coarse = [], []
    for r in table.itertuples(index=False):
        seg = x[int(r.start_sample):int(r.end_sample)]
        feats, cs = window_features(seg, fs, cfg)
        rows.append(feats)
        coarse.append(cs)
    feat = pd.DataFrame(rows, index=table.index)
    feat = add_temporal_features(feat, np.asarray(coarse), seconds_to_hop(cfg), cfg)
    out = pd.concat([table.drop(columns=DROP_FROM_FEATURES, errors="ignore"), feat], axis=1)
    return out


def extract_features(table: pd.DataFrame, cfg: Optional[Config] = None,
                     source: Optional[str] = None) -> pd.DataFrame:
    """Features for all windows in ``table`` (reads each audio file once)."""
    cfg = cfg or default_config()
    parts = []
    for eid, rows, x, fs in iter_experiment_signals(table, cfg, source):
        logger.info("features: %s (%d windows)", eid, len(rows))
        parts.append(extract_recording_features(x, fs, rows, cfg))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    return sanitize_features(df)


def extract_features_from_signal(x: np.ndarray, fs: float, cfg: Optional[Config] = None,
                                 experiment_id: str = "recording",
                                 weld_interval: Optional[WeldInterval] = None,
                                 row: Optional[Dict[str, Any]] = None,
                                 excluded: Optional[Sequence[Any]] = None) -> pd.DataFrame:
    """Segment and featurise an in-memory signal (used by inference). ``excluded`` holds
    flagged stretches ``(start_s, end_s, reason)``."""
    cfg = cfg or default_config()
    table = window_table_from_signal(x.size, fs, experiment_id, cfg.segmentation,
                                     weld_interval, row, excluded,
                                     cfg.interference.window_overlap_fraction)
    if table.empty:
        return pd.DataFrame()
    return sanitize_features(extract_recording_features(x, fs, table, cfg))


def sanitize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf by NaN and warn about any non-finite feature values."""
    cols = feature_columns(df)
    vals = df[cols].to_numpy(dtype=float)
    bad = ~np.isfinite(vals)
    if bad.any():
        names = [c for c, b in zip(cols, bad.any(axis=0)) if b]
        logger.warning("%d non-finite feature value(s) in %s; set to NaN "
                       "(training imputes them using training data only)",
                       int(bad.sum()), names[:10])
        df = df.copy()
        v = vals.copy()
        v[bad] = np.nan
        df[cols] = v
    return df


def feature_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    cols = feature_columns(df)
    vals = df[cols].to_numpy(dtype=float)
    const = [c for c in cols if df[c].nunique(dropna=True) <= 1]
    return {"n_rows": int(len(df)), "n_features": len(cols),
            "n_nan_cells": int(np.isnan(vals).sum()),
            "constant_features": const,
            "n_experiments": int(df["experiment_id"].nunique()) if len(df) else 0}


def save_features(df: pd.DataFrame, path) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
