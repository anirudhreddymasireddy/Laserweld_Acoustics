"""Background-noise estimation, filtering and noise reduction.

Purpose
-------
Provide configurable, individually switchable processing steps and a clear,
machine-readable record of exactly what was done to every recording.

Principles (see README)
-----------------------
* Nothing is applied unless enabled in ``NoiseConfig``. The defaults remove DC
  offset and apply a spectral gate *only when a valid noise-only reference
  exists*; there is no default low-pass, band-pass or high-pass filter, so
  possibly informative high-frequency content is not discarded blindly.
* The input array is never modified. Raw recordings stay untouched on disk;
  results are written elsewhere (``data/cleaned``).
* Every filter cutoff is validated against the recording's own Nyquist
  frequency, which is derived from the sampling rate read from the file.
* Spectral methods (gate, subtraction, Wiener) need a noise-only section.
  If none can be found, they are skipped and the reason is logged. The
  weld signal is never used as its own noise estimate.
* ``NoiseReductionResult.description()`` states, in words, which techniques
  were applied and which were skipped, and why.

Inputs / outputs
----------------
``reduce_noise(x, fs, noise_cfg, row=None, signal_interval_s=None)``
    -> :class:`NoiseReductionResult` (processed samples + processing log)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy import signal as sps

from .config import InterferenceConfig, NoiseConfig
from .interference import SPEECH_REASON, detect_speech_like, label_intervals, subtract_intervals
from .segmentation import frame_rms

logger = logging.getLogger(__name__)

_TINY = 1e-30
SPECTRAL_METHODS = ("spectral_gate", "spectral_subtraction", "wiener")


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class ProcessingStep:
    name: str
    applied: bool
    params: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def text(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        head = f"{self.name}" + (f" ({p})" if p else "")
        if self.applied:
            return head + (f" - {self.note}" if self.note else "")
        return f"[NOT applied] {head}" + (f" - {self.note}" if self.note else "")


@dataclass
class NoiseProfile:
    """STFT-domain statistics of a noise-only section."""

    mean_power: np.ndarray
    mean_mag: np.ndarray
    std_mag: np.ndarray
    n_frames: int
    nfft: int
    hop: int
    sample_rate: float
    interval_s: Tuple[float, float]


@dataclass
class NoiseReductionResult:
    samples: np.ndarray
    sample_rate: float
    steps: List[ProcessingStep]
    noise_interval_s: Optional[Tuple[float, float]] = None
    noise_reference_source: str = "none"      # metadata | auto | none
    noise_reference_note: str = ""
    snr_db_before: float = float("nan")
    snr_db_after: float = float("nan")
    band_change_db: Dict[str, float] = field(default_factory=dict)
    mains_detected_hz: List[float] = field(default_factory=list)
    # every noise-only stretch that went into the noise profile (before and/or after the weld)
    noise_intervals_s: List[Tuple[float, float]] = field(default_factory=list)
    # stretches flagged as voices etc.: audio NOT altered, windows excluded from training/scoring
    interference_intervals_s: List[Tuple[float, float, str]] = field(default_factory=list)
    reference_difference_db: float = float("nan")    # before-weld vs after-weld machine noise

    @property
    def applied_steps(self) -> List[ProcessingStep]:
        return [s for s in self.steps if s.applied]

    @property
    def method_summary(self) -> str:
        """Short machine-readable label, e.g. 'dc_removal+spectral_gate'."""
        # speech_detection only reports; it does not change the audio
        names = [s.name for s in self.applied_steps if s.name != "speech_detection"]
        return "+".join(names) if names else "none"

    def description(self) -> str:
        """Plain-language statement of what was applied to this recording."""
        lines = [s.text() for s in self.steps]
        if self.noise_interval_s is not None:
            a, b = self.noise_interval_s
            lines.append(f"Noise reference: {a:.3f}-{b:.3f} s "
                         f"({self.noise_reference_source}). {self.noise_reference_note}".strip())
        elif self.noise_reference_note:
            lines.append(f"Noise reference: none. {self.noise_reference_note}")
        if len(self.noise_intervals_s) > 1:
            parts = ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in self.noise_intervals_s)
            lines.append(f"Noise profile built from {len(self.noise_intervals_s)} stretches: {parts}.")
        if not np.isnan(self.reference_difference_db):
            lines.append(f"Machine noise before vs after the weld differs by a median of "
                         f"{self.reference_difference_db:.1f} dB.")
        if self.interference_intervals_s:
            iv = ", ".join(f"{a:.2f}-{b:.2f} s ({r})" for a, b, r in self.interference_intervals_s[:12])
            more = "" if len(self.interference_intervals_s) <= 12 else " ..."
            lines.append(f"Flagged (audio unchanged, excluded from training/scoring): {iv}{more}")
        if not np.isnan(self.snr_db_before):
            lines.append(f"SNR estimate (signal vs. noise reference): "
                         f"{self.snr_db_before:.1f} dB before, "
                         f"{self.snr_db_after:.1f} dB after.")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        def clean(v: Any) -> Any:
            if isinstance(v, float) and not np.isfinite(v):
                return None
            return v
        return {
            "method_summary": self.method_summary,
            "sample_rate_hz": self.sample_rate,
            "steps": [{"name": s.name, "applied": s.applied,
                       "params": {k: clean(v) for k, v in s.params.items()},
                       "note": s.note} for s in self.steps],
            "noise_interval_s": list(self.noise_interval_s) if self.noise_interval_s else None,
            "noise_reference_source": self.noise_reference_source,
            "noise_reference_note": self.noise_reference_note,
            "snr_db_before": clean(self.snr_db_before),
            "snr_db_after": clean(self.snr_db_after),
            "band_change_db": {k: clean(v) for k, v in self.band_change_db.items()},
            "mains_detected_hz": self.mains_detected_hz,
            "noise_intervals_s": [list(iv) for iv in self.noise_intervals_s],
            "reference_difference_db": clean(self.reference_difference_db),
            "interference_intervals_s": [[a, b, r] for a, b, r in self.interference_intervals_s],
            "description": self.description(),
        }


# --------------------------------------------------------------------------- #
# A. Basic signal processing
# --------------------------------------------------------------------------- #
def remove_dc(x: np.ndarray) -> np.ndarray:
    """Subtract the mean (returns a new array)."""
    return np.asarray(x, dtype=np.float64) - float(np.mean(x))


def _check_cutoff(value: float, fs: float, name: str) -> None:
    if not 0 < value < fs / 2:
        raise ValueError(
            f"{name} cutoff {value} Hz is invalid for fs={fs:g} Hz "
            f"(must satisfy 0 < f < Nyquist = {fs / 2:g} Hz)")


def design_butterworth(btype: str, cutoff: Union[float, Sequence[float]],
                       fs: float, order: int = 4) -> np.ndarray:
    """Butterworth filter as second-order sections (numerically stable)."""
    if btype in ("lowpass", "highpass"):
        _check_cutoff(float(cutoff), fs, btype)  # type: ignore[arg-type]
        wn: Any = float(cutoff)  # type: ignore[arg-type]
    elif btype == "bandpass":
        lo, hi = float(cutoff[0]), float(cutoff[1])  # type: ignore[index]
        _check_cutoff(lo, fs, "band-pass low")
        _check_cutoff(hi, fs, "band-pass high")
        if lo >= hi:
            raise ValueError(f"band-pass requires low < high, got {lo}, {hi}")
        wn = [lo, hi]
    else:
        raise ValueError(f"unknown filter type {btype!r}")
    return sps.butter(order, wn, btype=btype, fs=fs, output="sos")


def apply_sos(x: np.ndarray, sos: np.ndarray, zero_phase: bool = True) -> np.ndarray:
    """Apply a filter. Zero-phase (offline) or causal (real-time compatible)."""
    x = np.asarray(x, dtype=np.float64)
    min_len = 3 * (2 * sos.shape[0] + 1) + 1
    if zero_phase and x.size > min_len:
        return sps.sosfiltfilt(sos, x)
    if zero_phase:
        logger.warning("signal too short for zero-phase filtering; using causal filter")
    return sps.sosfilt(sos, x)


def highpass(x, fs, cutoff_hz, order=4, zero_phase=True):
    return apply_sos(x, design_butterworth("highpass", cutoff_hz, fs, order), zero_phase)


def lowpass(x, fs, cutoff_hz, order=4, zero_phase=True):
    return apply_sos(x, design_butterworth("lowpass", cutoff_hz, fs, order), zero_phase)


def bandpass(x, fs, low_hz, high_hz, order=4, zero_phase=True):
    return apply_sos(x, design_butterworth("bandpass", [low_hz, high_hz], fs, order),
                     zero_phase)


def notch(x: np.ndarray, fs: float, f0_hz: float, q: float = 30.0,
          zero_phase: bool = True) -> np.ndarray:
    """Second-order IIR notch at ``f0_hz`` with quality factor ``q``."""
    _check_cutoff(f0_hz, fs, "notch")
    b, a = sps.iirnotch(f0_hz, q, fs=fs)
    return apply_sos(x, sps.tf2sos(b, a), zero_phase)


def detect_mains_hum(x: np.ndarray, fs: float,
                     candidates_hz: Sequence[float] = (50.0, 60.0),
                     harmonics: int = 3, min_prominence_db: float = 10.0
                     ) -> List[float]:
    """Find mains-hum lines (fundamental and harmonics) that stand out.

    A line counts only if its PSD peak exceeds the median PSD of the
    neighbouring 3-12 Hz on both sides by ``min_prominence_db``. Needs at
    least ~1 s of signal for adequate frequency resolution.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < fs:
        return []
    nper = int(min(x.size, max(256, round(2 * fs))))
    f, p = sps.welch(x, fs=fs, nperseg=nper)
    pdb = 10 * np.log10(p + _TINY)
    df = float(f[1] - f[0])
    found: List[float] = []
    for base in candidates_hz:
        for h in range(1, harmonics + 1):
            f0 = base * h
            if f0 >= 0.95 * fs / 2:
                break
            k = int(np.argmin(np.abs(f - f0)))
            if abs(f[k] - f0) > max(df, 1.0):
                continue
            peak = float(pdb[max(k - 1, 0):k + 2].max())
            side = ((f > f0 - 12) & (f < f0 - 3)) | ((f > f0 + 3) & (f < f0 + 12))
            if not side.any():
                continue
            if peak - float(np.median(pdb[side])) >= min_prominence_db:
                found.append(float(f0))
    return sorted(set(found))


# --------------------------------------------------------------------------- #
# B. Noise reference and SNR
# --------------------------------------------------------------------------- #
def find_noise_reference(x: np.ndarray, fs: float, nc: NoiseConfig,
                         row: Optional[Union[pd.Series, Dict[str, Any]]] = None
                         ) -> Tuple[Optional[Tuple[float, float]], str, str]:
    """Locate a noise-only section.

    Order of preference: interval given in the metadata, then an automatic
    search for a quiet leading section. Returns ``(interval_s, source, note)``
    where ``interval_s`` is ``None`` when no valid reference exists.

    The automatic search accepts the leading frames whose RMS stays within
    ``auto_noise_rms_ratio`` of the quietest 10 % of frames. It is rejected if
    shorter than ``noise_reference_min_s`` or if the remaining signal is not at
    least ``auto_noise_min_contrast`` times louder (i.e. there is no clear
    weld-vs-background step).
    """
    duration = x.size / fs
    if row is not None:
        a, b = row.get("noise_ref_start_s", np.nan), row.get("noise_ref_end_s", np.nan)
        if pd.notna(a) and pd.notna(b):
            a, b = float(a), float(b)
            if 0 <= a < b <= duration + 1e-9 and (b - a) * fs >= nc.nfft:
                return (a, min(b, duration)), "metadata", ""
            return None, "none", (f"metadata noise interval [{a}, {b}] s is invalid "
                                  f"or shorter than one STFT frame")
    if not nc.auto_noise_reference:
        return None, "none", "automatic noise-reference search disabled"

    frame = max(1, int(round(nc.auto_noise_frame_s * fs)))
    rms = frame_rms(x, frame)
    if rms.size < 6:
        return None, "none", "recording too short to search for a noise reference"
    floor = float(np.percentile(rms, 10))
    if floor <= 0:
        floor = max(float(np.percentile(rms, 95)) * 1e-3, 1e-12)
    quiet = rms <= nc.auto_noise_rms_ratio * floor
    n_lead = int(np.argmin(quiet)) if not quiet.all() else quiet.size
    if quiet.all():
        return None, "none", "whole recording looks stationary: no weld-vs-background step"
    end_frame = max(0, n_lead - int(round(nc.noise_reference_margin_s * fs / frame)) - 1)
    end_s = end_frame * frame / fs
    if end_s < nc.noise_reference_min_s or end_s * fs < nc.nfft:
        return None, "none", (f"leading quiet section is {end_s:.2f}s, shorter than the "
                              f"required {nc.noise_reference_min_s}s")
    noise_rms = float(np.sqrt(np.mean(x[:int(end_s * fs)] ** 2)))
    rest = rms[n_lead:]
    contrast = float(np.median(rest) / max(noise_rms, 1e-12))
    if contrast < nc.auto_noise_min_contrast:
        return None, "none", (f"signal-to-background contrast {contrast:.2f} < "
                              f"{nc.auto_noise_min_contrast}: no clear weld onset")
    return (0.0, end_s), "auto", f"leading quiet section, contrast {contrast:.1f}x"


def find_trailing_reference(x: np.ndarray, fs: float, nc: NoiseConfig
                            ) -> Tuple[Optional[Tuple[float, float]], str]:
    """Quiet stretch AFTER the weld (the automatic search run on the time-reversed signal).

    Returns ``(interval_s or None, note)``. Same acceptance rules as the lead-in search:
    long enough, and clearly quieter than the weld that precedes it.
    """
    interval, _, note = find_noise_reference(x[::-1], fs, nc, None)
    if interval is None:
        return None, note
    duration = x.size / fs
    return (duration - interval[1], duration - interval[0]), note


def reference_difference_db(a: np.ndarray, b: np.ndarray, fs: float) -> float:
    """Median absolute difference (dB) between the power spectra of two noise-only stretches.
    A large value means the machine noise changed between them (drift, a machine switched on)."""
    nper = int(min(1024, a.size, b.size))
    if nper < 64:
        return float("nan")
    f, pa = sps.welch(a, fs=fs, nperseg=nper)
    _, pb = sps.welch(b, fs=fs, nperseg=nper)
    m = (f > 20.0) & (f <= 0.45 * fs)
    if not m.any():
        return float("nan")
    d = 10.0 * np.log10((pa[m] + _TINY) / (pb[m] + _TINY))
    return float(np.median(np.abs(d)))


def estimate_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """SNR (dB) = 10 log10((P_signal+noise - P_noise) / P_noise).

    ``signal`` is a section containing the process (signal + background).
    Returns NaN if the noise power is zero or the signal is not above noise.
    """
    if signal.size == 0 or noise.size == 0:
        return float("nan")
    ps, pn = float(np.var(signal)), float(np.var(noise))
    if pn <= 0 or ps <= pn:
        return float("nan")
    return float(10 * np.log10((ps - pn) / pn))


def band_energy_change_db(original: np.ndarray, processed: np.ndarray, fs: float,
                          edges_hz: Sequence[float], nperseg: int = 2048
                          ) -> Dict[str, float]:
    """Per-band change of PSD energy (processed minus original, in dB).

    Use to confirm that useful bands were not removed accidentally.
    """
    nper = int(min(nperseg, original.size))
    f, p0 = sps.welch(original, fs=fs, nperseg=nper)
    _, p1 = sps.welch(processed, fs=fs, nperseg=nper)
    edges = [e for e in edges_hz if e < fs / 2] + [fs / 2]
    out: Dict[str, float] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if not m.any():
            continue
        e0, e1 = float(p0[m].sum()), float(p1[m].sum())
        out[f"{lo:g}-{hi:g}Hz"] = float(10 * np.log10((e1 + _TINY) / (e0 + _TINY)))
    return out


# --------------------------------------------------------------------------- #
# C. Spectral noise reduction
# --------------------------------------------------------------------------- #
def _check_stft_params(nfft: int, hop: int) -> None:
    if hop < 1 or hop > nfft // 2 or nfft % hop != 0:
        raise ValueError(
            f"STFT hop ({hop}) must divide nfft ({nfft}) and be <= nfft/2 "
            "to allow perfect reconstruction with a Hann window")


def _stft(x: np.ndarray, fs: float, nfft: int, hop: int) -> np.ndarray:
    _check_stft_params(nfft, hop)
    _, _, z = sps.stft(x, fs=fs, window="hann", nperseg=nfft, noverlap=nfft - hop,
                       boundary="zeros", padded=True)
    return z


def _istft(z: np.ndarray, fs: float, nfft: int, hop: int, n: int) -> np.ndarray:
    _, y = sps.istft(z, fs=fs, window="hann", nperseg=nfft, noverlap=nfft - hop,
                     boundary=True)
    if y.size >= n:
        return y[:n]
    return np.concatenate([y, np.zeros(n - y.size)])


def estimate_noise_profile(noise: Union[np.ndarray, Sequence[np.ndarray]], fs: float,
                           nfft: int = 1024, hop: int = 256,
                           interval_s: Tuple[float, float] = (0.0, 0.0)
                           ) -> NoiseProfile:
    """Per-frequency noise statistics from one noise-only stretch, or from several
    (for example before and after the weld; their STFT frames are pooled)."""
    segments = [noise] if isinstance(noise, np.ndarray) else list(noise)
    mags = []
    for seg in segments:
        seg = np.asarray(seg, dtype=np.float64)
        if seg.size < nfft:
            raise ValueError(f"noise reference ({seg.size} samples) is shorter than "
                             f"one STFT frame ({nfft})")
        mag_s = np.abs(_stft(seg, fs, nfft, hop))
        edge = nfft // (2 * hop)            # frames contaminated by zero padding
        if mag_s.shape[1] > 2 * edge + 3:
            mag_s = mag_s[:, edge:mag_s.shape[1] - edge]
        mags.append(mag_s)
    mag = np.concatenate(mags, axis=1)
    return NoiseProfile(
        mean_power=(mag ** 2).mean(axis=1), mean_mag=mag.mean(axis=1),
        std_mag=mag.std(axis=1), n_frames=int(mag.shape[1]), nfft=nfft, hop=hop,
        sample_rate=float(fs), interval_s=interval_s)


def spectral_gate(x: np.ndarray, fs: float, profile: NoiseProfile,
                  n_std: float = 1.5, reduction_db: float = 12.0,
                  smooth_time: int = 3, smooth_freq: int = 3) -> np.ndarray:
    """Attenuate STFT bins that do not exceed mean + n_std * std of the noise.

    Bins below threshold are attenuated by ``reduction_db`` (not zeroed), and
    the binary mask is smoothed in time and frequency to limit musical-noise
    artefacts.
    """
    z = _stft(x, fs, profile.nfft, profile.hop)
    thr = profile.mean_mag + n_std * profile.std_mag
    mask = (np.abs(z) > thr[:, None]).astype(np.float64)
    if smooth_time > 1 or smooth_freq > 1:
        mask = ndimage.uniform_filter(
            mask, size=(max(1, smooth_freq), max(1, smooth_time)), mode="nearest")
    floor_gain = 10 ** (-reduction_db / 20.0)
    gain = floor_gain + (1.0 - floor_gain) * mask
    return _istft(z * gain, fs, profile.nfft, profile.hop, x.size)


def spectral_subtraction(x: np.ndarray, fs: float, profile: NoiseProfile,
                         alpha: float = 1.0, beta: float = 0.1) -> np.ndarray:
    """Power spectral subtraction with over-subtraction ``alpha`` and spectral
    floor ``beta`` (fraction of the noise power)."""
    z = _stft(x, fs, profile.nfft, profile.hop)
    power = np.abs(z) ** 2
    pn = np.maximum(profile.mean_power, _TINY)[:, None]
    clean = np.maximum(power - alpha * pn, beta * pn)
    gain = np.minimum(np.sqrt(clean / np.maximum(power, _TINY)), 1.0)
    return _istft(z * gain, fs, profile.nfft, profile.hop, x.size)


def wiener_filter(x: np.ndarray, fs: float, profile: NoiseProfile,
                  smoothing: float = 0.98, gain_floor: float = 0.1) -> np.ndarray:
    """Wiener filter with decision-directed a-priori SNR estimation."""
    z = _stft(x, fs, profile.nfft, profile.hop)
    mag = np.abs(z)
    power = mag ** 2
    pn = np.maximum(profile.mean_power, _TINY)
    gains = np.empty_like(mag)
    prev = np.zeros(mag.shape[0])
    for t in range(mag.shape[1]):
        gamma = power[:, t] / pn
        xi = smoothing * prev / pn + (1.0 - smoothing) * np.maximum(gamma - 1.0, 0.0)
        g = np.maximum(xi / (1.0 + xi), gain_floor)
        gains[:, t] = g
        prev = (g * mag[:, t]) ** 2
    return _istft(z * gains, fs, profile.nfft, profile.hop, x.size)


def noisereduce_wrapper(x: np.ndarray, fs: float, noise: Optional[np.ndarray],
                        stationary: bool = True, prop_decrease: float = 0.8
                        ) -> np.ndarray:
    """Optional: the third-party ``noisereduce`` library."""
    try:
        import noisereduce as nr
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("noise.method='noisereduce' needs `pip install "
                           "noisereduce`") from exc
    kwargs: Dict[str, Any] = dict(y=x, sr=int(round(fs)), stationary=stationary,
                                  prop_decrease=prop_decrease)
    if noise is not None and stationary:
        kwargs["y_noise"] = noise
    return np.asarray(nr.reduce_noise(**kwargs), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def reduce_noise(x: np.ndarray, fs: float, nc: NoiseConfig,
                 row: Optional[Union[pd.Series, Dict[str, Any]]] = None,
                 signal_interval_s: Optional[Tuple[float, float]] = None,
                 ic: Optional[InterferenceConfig] = None
                 ) -> NoiseReductionResult:
    """Apply the configured processing chain and document it.

    Order: DC removal -> (high/low/band-pass) -> (notch) -> spectral method.
    ``x`` is not modified. ``signal_interval_s`` marks the welding part used
    for the SNR estimate (default: everything after the noise reference).
    """
    original = np.array(x, dtype=np.float64, copy=True)
    steps: List[ProcessingStep] = []
    if not nc.enabled:
        steps.append(ProcessingStep("none", False, note="noise reduction disabled "
                                    "by configuration; signal unchanged"))
        flagged_off: List[Tuple[float, float, str]] = []
        if ic is not None and ic.enabled and ic.detect_speech:
            flagged_off = label_intervals(
                detect_speech_like(remove_dc(original), fs, ic), SPEECH_REASON)
            steps.append(ProcessingStep(
                "speech_detection", True,
                {"n_intervals": len(flagged_off),
                 "flagged_s": round(sum(b - a for a, b, _ in flagged_off), 3)},
                "audio NOT altered; detection still runs because it only flags windows"))
        return NoiseReductionResult(samples=original, sample_rate=fs, steps=steps,
                                    interference_intervals_s=flagged_off)

    y = original.copy()
    if nc.dc_removal:
        y = remove_dc(y)
        steps.append(ProcessingStep("dc_removal", True,
                                    note=f"removed mean {float(np.mean(original)):.3g}"))
    zp = nc.zero_phase
    phase_txt = "zero-phase" if zp else "causal"
    if nc.highpass_hz:
        y = highpass(y, fs, nc.highpass_hz, nc.filter_order, zp)
        steps.append(ProcessingStep("highpass", True, {"cutoff_hz": nc.highpass_hz,
                     "order": nc.filter_order}, f"Butterworth, {phase_txt}"))
    if nc.lowpass_hz:
        y = lowpass(y, fs, nc.lowpass_hz, nc.filter_order, zp)
        steps.append(ProcessingStep("lowpass", True, {"cutoff_hz": nc.lowpass_hz,
                     "order": nc.filter_order}, f"Butterworth, {phase_txt}"))
    if nc.bandpass_hz:
        y = bandpass(y, fs, nc.bandpass_hz[0], nc.bandpass_hz[1], nc.filter_order, zp)
        steps.append(ProcessingStep("bandpass", True, {"band_hz": list(nc.bandpass_hz),
                     "order": nc.filter_order}, f"Butterworth, {phase_txt}"))

    mains = detect_mains_hum(y, fs, nc.mains_candidates_hz, nc.mains_harmonics,
                             nc.mains_min_prominence_db)
    notch_freqs = list(nc.notch_hz)
    if nc.auto_notch:
        notch_freqs = sorted(set(notch_freqs) | set(mains))
    for f0 in notch_freqs:
        y = notch(y, fs, f0, nc.notch_q, zp)
        steps.append(ProcessingStep("notch", True, {"f0_hz": f0, "q": nc.notch_q},
                                    "detected mains line" if f0 in mains else "user-specified"))
    if mains and not nc.auto_notch:
        steps.append(ProcessingStep(
            "notch", False, {"detected_hz": mains},
            "mains-like lines detected but auto_notch=False and no notch_hz given"))

    # ---- voices etc.: flagged stretches are kept OUT of the noise reference; audio unchanged
    flagged: List[Tuple[float, float, str]] = []
    if ic is not None and ic.enabled and ic.detect_speech:
        flagged = label_intervals(detect_speech_like(y, fs, ic), SPEECH_REASON)
        total_flagged = sum(b - a for a, b, _ in flagged)
        steps.append(ProcessingStep(
            "speech_detection", True,
            {"n_intervals": len(flagged), "flagged_s": round(total_flagged, 3)},
            ("audio NOT altered; windows overlapping these intervals are excluded from "
             "training and scoring" if flagged else
             "no speech-like stretch found (heuristic: quiet or unvoiced talking can be missed)")))

    # ---- noise references: quiet stretch BEFORE the weld and, if found, AFTER it
    interval, source, ref_note = find_noise_reference(y, fs, nc, row)
    refs: List[Tuple[float, float]] = [interval] if interval is not None else []
    if nc.use_trailing_reference and nc.auto_noise_reference:
        tail, tail_note = find_trailing_reference(y, fs, nc)
        if tail is not None and (interval is None or tail[0] > interval[1] + 1e-9):
            refs.append(tail)
            ref_note = (f"no usable quiet section before the weld ({ref_note}); using the quiet "
                        "section after the weld" if interval is None
                        else f"{ref_note}; plus the quiet section after the weld")
            source = source if interval is not None else "auto"

    cut = [(a, b) for a, b, _ in flagged]
    min_piece = (nc.nfft + 2) / fs
    pieces: List[List[Tuple[float, float]]] = []        # per reference, speech removed
    for a, b in refs:
        pieces.append([(pa, pb) for pa, pb in subtract_intervals((a, b), cut)
                       if pb - pa >= min_piece])
    kept = [pc for per_ref in pieces for pc in per_ref]
    kept_total = sum(b - a for a, b in kept)
    refs_total = sum(b - a for a, b in refs)
    if refs and kept_total < min(refs_total, nc.noise_reference_min_s) - 1e-9:
        ref_note = ("noise reference too short once speech-like stretches were removed. "
                    + ref_note)
        kept, pieces = [], []
    elif refs and kept_total < refs_total - 1e-9:
        ref_note = f"{ref_note} (speech-like parts removed from the reference)".strip()
    interval = kept[0] if kept else None
    if not kept:
        source = "none"
    segments = [y[int(a * fs):int(b * fs)] for a, b in kept]
    noise: Optional[np.ndarray] = np.concatenate(segments) if segments else None

    ref_diff = float("nan")
    per_ref_audio = [np.concatenate([y[int(a * fs):int(b * fs)] for a, b in pc])
                     for pc in pieces if pc]
    if len(per_ref_audio) == 2:
        ref_diff = reference_difference_db(per_ref_audio[0], per_ref_audio[1], fs)
        if np.isfinite(ref_diff) and ref_diff > nc.reference_difference_warn_db:
            ref_note = (f"{ref_note}; WARNING machine noise before and after the weld differs "
                        f"by {ref_diff:.1f} dB (median): the profile is an average, check for drift")
            logger.warning("noise before/after weld differ by %.1f dB", ref_diff)

    # ---- spectral method
    method = nc.method
    if method == "none":
        steps.append(ProcessingStep("spectral_method", False, note="method='none'"))
    elif method in SPECTRAL_METHODS:
        if noise is None:
            steps.append(ProcessingStep(method, False, note=(
                "no valid noise-only reference; skipped rather than estimating noise "
                f"from the weld signal. {ref_note}")))
        else:
            profile = estimate_noise_profile(segments, fs, nc.nfft, nc.hop,
                                             interval or (0.0, 0.0))
            if method == "spectral_gate":
                y = spectral_gate(y, fs, profile, nc.gate_n_std, nc.gate_reduction_db,
                                  nc.gate_smooth_time, nc.gate_smooth_freq)
                params = {"n_std": nc.gate_n_std, "reduction_db": nc.gate_reduction_db,
                          "smooth_time": nc.gate_smooth_time,
                          "smooth_freq": nc.gate_smooth_freq}
            elif method == "spectral_subtraction":
                y = spectral_subtraction(y, fs, profile, nc.subtraction_alpha,
                                         nc.subtraction_beta)
                params = {"alpha": nc.subtraction_alpha, "beta": nc.subtraction_beta}
            else:
                y = wiener_filter(y, fs, profile, nc.wiener_smoothing, nc.wiener_gain_floor)
                params = {"smoothing": nc.wiener_smoothing, "gain_floor": nc.wiener_gain_floor}
            params.update({"nfft": nc.nfft, "hop": nc.hop, "noise_frames": profile.n_frames})
            steps.append(ProcessingStep(method, True, params,
                                        "noise profile from noise-only section"))
    elif method == "noisereduce":
        if noise is None and nc.noisereduce_stationary:
            steps.append(ProcessingStep(method, False, note=(
                "stationary mode needs a noise-only reference; none found. "
                f"{ref_note}")))
        else:
            y = noisereduce_wrapper(y, fs, noise, nc.noisereduce_stationary,
                                    nc.noisereduce_prop_decrease)
            steps.append(ProcessingStep(method, True, {
                "stationary": nc.noisereduce_stationary,
                "prop_decrease": nc.noisereduce_prop_decrease}, "third-party library"))
    else:
        raise ValueError(f"unknown noise method {method!r}")

    if not np.all(np.isfinite(y)):
        raise FloatingPointError("noise reduction produced non-finite samples")

    # ---- diagnostics
    snr_before = snr_after = float("nan")
    if kept and noise is not None:
        duration = original.size / fs
        if signal_interval_s is not None:
            lo, hi = signal_interval_s
        else:                                   # the part between the references
            lo = max([b for a, b in kept if a <= 1e-9], default=0.0)
            hi = min([a for a, b in kept if b >= duration - 1e-9], default=duration)
        s0, s1 = int(lo * fs), int(hi * fs)
        if s1 - s0 > nc.nfft:
            ref0 = remove_dc(original)
            noise_before = np.concatenate([ref0[int(a * fs):int(b * fs)] for a, b in kept])
            noise_after = np.concatenate([y[int(a * fs):int(b * fs)] for a, b in kept])
            snr_before = estimate_snr_db(ref0[s0:s1], noise_before)
            snr_after = estimate_snr_db(y[s0:s1], noise_after)
    band_change = band_energy_change_db(original, y, fs, nc.report_retention_bands_hz)

    return NoiseReductionResult(
        samples=y, sample_rate=fs, steps=steps, noise_interval_s=interval,
        noise_reference_source=source, noise_reference_note=ref_note,
        snr_db_before=snr_before, snr_db_after=snr_after,
        band_change_db=band_change, mains_detected_hz=mains,
        noise_intervals_s=list(kept), interference_intervals_s=flagged,
        reference_difference_db=ref_diff)
