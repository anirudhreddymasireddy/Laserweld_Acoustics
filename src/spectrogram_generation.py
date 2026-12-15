"""Spectrogram generation for the 2D CNN (and for plots).

Purpose
-------
Turn each waveform window into a fixed-size time-frequency image
``(freq_bins, time_frames)`` in dB, using either

* ``stft``: linear-frequency STFT (default; no assumption about perception), or
* ``mel``:  Mel-scaled spectrogram (optional; compare against ``stft`` rather
  than assuming it is better for industrial sound).

Fixed size
----------
Whatever the window length or sampling rate, the output has exactly
``SpectrogramConfig.target_shape`` (default 128 x 128). Resizing is done by
*area averaging of power* (not by interpolating dB values) so energy is
preserved. The frequency axis is cropped to the effective bandwidth first, so
nothing above the guarded recorded bandwidth is shown.

Caching
-------
``build_spectrograms`` caches per-experiment arrays in
``data/spectrograms/<experiment_id>.npz`` together with a hash of all
parameters that affect the result; a changed configuration recomputes them.

Normalisation of the dB images for training (mean/std) is fitted on
training data only, in ``train_cnn_2d``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal as sps

from .config import Config, default_config
from .segmentation import iter_experiment_signals

logger = logging.getLogger(__name__)
_EPS = 1e-20


def area_resize_axis(a: np.ndarray, n_out: int, axis: int) -> np.ndarray:
    """Resize one axis to ``n_out`` samples by area averaging.

    Works for up- and down-sampling; the mean over each output cell's span of
    input cells is computed exactly (with fractional edge weights).
    """
    if n_out < 1:
        raise ValueError("n_out must be >= 1")
    a = np.moveaxis(np.asarray(a, dtype=np.float64), axis, 0)
    n_in = a.shape[0]
    if n_in == n_out:
        return np.moveaxis(a, 0, axis)
    bshape = (-1,) + (1,) * (a.ndim - 1)
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)
    edges = np.linspace(0.0, n_in, n_out + 1)
    lo = np.minimum(np.floor(edges).astype(int), n_in)
    hi = np.minimum(lo + 1, n_in)
    frac = (edges - lo).reshape(bshape)
    cs_at = cs[lo] + (cs[hi] - cs[lo]) * frac
    out = np.diff(cs_at, axis=0) / np.diff(edges).reshape(bshape)
    return np.moveaxis(out, 0, axis)


def spectrogram_fmax(fs: float, cfg: Config) -> float:
    """Upper frequency (Hz) of the spectrogram image."""
    sc = cfg.spectrogram
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    return float(min(sc.f_max_hz, bw)) if sc.f_max_hz else float(bw)


def window_spectrogram(x: np.ndarray, fs: float, cfg: Optional[Config] = None
                       ) -> np.ndarray:
    """dB spectrogram of one window, shape ``target_shape`` (float32)."""
    cfg = cfg or default_config()
    sc = cfg.spectrogram
    x = np.asarray(x, dtype=np.float64)
    if x.size < 32:
        raise ValueError("window too short for a spectrogram")
    n_freq, n_time = int(sc.target_shape[0]), int(sc.target_shape[1])
    fmax = spectrogram_fmax(fs, cfg)
    nfft = int(min(sc.n_fft, x.size))
    hop = int(max(1, min(sc.hop_length, nfft // 2)))
    if sc.representation == "mel":
        import librosa
        power = librosa.feature.melspectrogram(
            y=x, sr=fs, n_fft=nfft, hop_length=hop, n_mels=sc.n_mels,
            fmax=fmax, power=2.0)
    else:
        f, _, z = sps.stft(x, fs=fs, window="hann", nperseg=nfft,
                           noverlap=nfft - hop, boundary=None, padded=False)
        power = np.abs(z[f <= fmax]) ** 2
    power = area_resize_axis(area_resize_axis(power, n_freq, 0), n_time, 1)
    db = 10.0 * np.log10(np.maximum(power, _EPS))
    return np.maximum(db, sc.db_floor).astype(np.float32)


def spectrogram_batch(windows: np.ndarray, fs: float, cfg: Optional[Config] = None
                      ) -> np.ndarray:
    """Spectrograms for a ``(N, samples)`` waveform matrix -> ``(N, F, T)``."""
    cfg = cfg or default_config()
    if windows.shape[0] == 0:
        return np.zeros((0, *cfg.spectrogram.target_shape), dtype=np.float32)
    return np.stack([window_spectrogram(w, fs, cfg) for w in windows]).astype(np.float32)


def params_hash(cfg: Config, fs: float, source: str) -> str:
    """Hash of every setting that changes the spectrogram of a given window."""
    payload: Dict[str, object] = {
        "window_s": cfg.segmentation.window_s, "overlap": cfg.segmentation.overlap,
        "spec": cfg.spectrogram.__dict__, "fs": fs, "source": source,
        "bw": cfg.hardware.effective_bandwidth_hz(fs),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def build_spectrograms(table: pd.DataFrame, cfg: Optional[Config] = None,
                       source: Optional[str] = None, use_cache: bool = True
                       ) -> np.ndarray:
    """Spectrograms for all rows of ``table`` (order preserved), shape (N, F, T)."""
    cfg = cfg or default_config()
    source = source or cfg.features.source
    n_freq, n_time = (int(v) for v in cfg.spectrogram.target_shape)
    out = np.zeros((len(table), n_freq, n_time), dtype=np.float32)
    if table.empty:
        return out
    position = {idx: i for i, idx in enumerate(table.index)}
    cache_dir = cfg.paths.spectrograms
    for eid, rows, x, fs in iter_experiment_signals(table, cfg, source):
        h = params_hash(cfg, fs, source)
        cache_file = cache_dir / f"{eid}.npz"
        wanted = rows["window_index"].to_numpy()
        cached = _read_cache(cache_file, h, wanted) if use_cache else None
        if cached is None:
            cached = np.stack([window_spectrogram(
                x[int(r.start_sample):int(r.end_sample)], fs, cfg)
                for r in rows.itertuples(index=False)]).astype(np.float32)
            if use_cache:
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_file, spec=cached, window_index=wanted,
                                    params_hash=np.array(h))
        for k, idx in enumerate(rows.index):
            out[position[idx]] = cached[k]
    return out


def _read_cache(path: Path, h: str, wanted: np.ndarray) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            if str(d["params_hash"]) != h:
                return None
            idx = d["window_index"]
            lookup = {int(w): i for i, w in enumerate(idx)}
            if not all(int(w) in lookup for w in wanted):
                return None
            return d["spec"][[lookup[int(w)] for w in wanted]]
    except Exception as exc:    # corrupt cache -> recompute
        logger.warning("ignoring unreadable spectrogram cache %s: %s", path.name, exc)
        return None


def plot_spectrogram_image(spec_db: np.ndarray, fs: float, cfg: Config,
                           title: str = "", window_s: Optional[float] = None):
    """Figure for one fixed-size dB spectrogram (axes in s and Hz)."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.2, 3.4), constrained_layout=True)
    ax = fig.subplots()
    wl = window_s or cfg.segmentation.window_s
    fmax = spectrogram_fmax(fs, cfg)
    im = ax.imshow(spec_db, origin="lower", aspect="auto", cmap="magma",
                   extent=(0, wl, 0, fmax))
    ax.set_xlabel("Time in window (s)")
    ax.set_ylabel("Frequency (Hz)" if cfg.spectrogram.representation == "stft"
                  else "Mel bins (mapped to 0..fmax)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax).set_label("dB")
    return fig


def save_spectrogram_images(table: pd.DataFrame, specs: np.ndarray, cfg: Config,
                            max_images: Optional[int] = None) -> List[Path]:
    """Save one example spectrogram PNG for each of the first few experiments."""
    from .visualization import save_figure
    max_images = cfg.spectrogram.max_images if max_images is None else max_images
    saved: List[Path] = []
    for eid in table["experiment_id"].drop_duplicates().head(max_images):
        positions = np.flatnonzero((table["experiment_id"] == eid).to_numpy())
        pos = int(positions[len(positions) // 2])        # a window from mid-recording
        r = table.iloc[pos]
        fig = plot_spectrogram_image(
            specs[pos], float(r["sample_rate_hz"]), cfg,
            title=f"{eid} | window {int(r['window_index'])} | "
                  f"{cfg.spectrogram.representation}")
        saved.append(save_figure(fig, cfg.paths.spectrograms / f"{eid}_example.png"))
    return saved


def spectrogram_shape(cfg: Config) -> Tuple[int, int]:
    return int(cfg.spectrogram.target_shape[0]), int(cfg.spectrogram.target_shape[1])
