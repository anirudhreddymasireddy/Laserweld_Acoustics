"""Interference during a recording: voices, bumps and other events that are not the weld.

What this module does, and what it deliberately does not do
-----------------------------------------------------------
* It FINDS stretches that look like speech (``detect_speech_like``) and lets you mark
  stretches by hand (``exclude_intervals_s`` in ``metadata.csv``, e.g. ``12.0-13.5;20-21``).
* Those stretches are not cut out of the audio. Windows that overlap them are flagged
  ``excluded`` with a reason and are left out of training, evaluation and alarms by default,
  and they are kept out of the noise reference. The audio itself is not altered, because
  filtering a voice out of loud welding sound would also change the welding sound that the
  models are meant to learn.
* Every flagged interval is listed in ``data/cleaned/<name>.processing.json`` so a person can
  listen to it and confirm or correct it.

The speech detector is a heuristic (voiced speech is periodic at 75-400 Hz, welding noise is
not; hum is periodic too, but in every frame, so it is not unusual). A strong steady tone inside
the 70-600 Hz band that is present only during the weld can hide voices; tones above 600 Hz
cannot. It will miss whispering,
unvoiced consonants, distant quiet talking under loud welding noise, and recordings where
people talk almost all the time. It can also react to other periodic bursts such as a
squealing tool. Treat the result as a first pass and check the listed intervals.

The interval helpers below use only the standard library.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from .config import InterferenceConfig

Interval = Tuple[float, float]
LabelledInterval = Tuple[float, float, str]

SPEECH_REASON = "speech_like"
MANUAL_REASON = "manual"


# --------------------------------------------------------------------------- #
# Interval helpers (pure Python)
# --------------------------------------------------------------------------- #
def parse_intervals(text: Any) -> List[Interval]:
    """Parse ``"12.0-13.5;20-21"`` into ``[(12.0, 13.5), (20.0, 21.0)]``.

    Empty / NaN / None gives ``[]``. Raises ``ValueError`` for malformed text, negative
    times or an end that is not after the start, so typing mistakes are not ignored.
    """
    if text is None or (isinstance(text, float) and text != text):
        return []
    s = str(text).strip()
    if not s or s.lower() in {"nan", "none"}:
        return []
    out: List[Interval] = []
    for part in re.split(r"[;,|]", s):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:-|to|:)\s*(\d+(?:\.\d+)?)", part)
        if not m:
            raise ValueError(f"cannot read interval {part!r}; use start-end in seconds, "
                             "e.g. 12.0-13.5;20-21")
        a, b = float(m.group(1)), float(m.group(2))
        if b <= a:
            raise ValueError(f"interval {part!r}: end must be after start")
        out.append((a, b))
    return merge_intervals(out)


def merge_intervals(intervals: Sequence[Interval], gap: float = 0.0) -> List[Interval]:
    """Sort and merge intervals that overlap or are at most ``gap`` seconds apart."""
    out: List[Interval] = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def dilate_intervals(intervals: Sequence[Interval], margin: float, lo: float, hi: float
                     ) -> List[Interval]:
    """Widen each interval by ``margin`` on both sides, clamped to ``[lo, hi]``, then merge."""
    return merge_intervals([(max(lo, a - margin), min(hi, b + margin)) for a, b in intervals])


def subtract_intervals(span: Interval, cuts: Sequence[Interval]) -> List[Interval]:
    """The parts of ``span`` that are not covered by any interval in ``cuts``."""
    pieces: List[Interval] = []
    cur = span[0]
    for a, b in merge_intervals(cuts):
        if b <= cur:
            continue
        if a >= span[1]:
            break
        if a > cur:
            pieces.append((cur, min(a, span[1])))
        cur = max(cur, b)
    if cur < span[1]:
        pieces.append((cur, span[1]))
    return pieces


def window_exclusions(starts_s: Sequence[float], ends_s: Sequence[float],
                      intervals: Sequence[LabelledInterval], min_fraction: float = 0.1
                      ) -> List[str]:
    """Reason text (``""`` if none) for each window.

    A window is excluded when the flagged intervals cover at least ``min_fraction`` of it.
    Several reasons are joined with ``;``.
    """
    out: List[str] = []
    for s, e in zip(starts_s, ends_s):
        length = e - s
        reasons: List[str] = []
        for reason in dict.fromkeys(r for _, _, r in intervals):
            cover = merge_intervals([(a, b) for a, b, r in intervals if r == reason])
            covered = sum(max(0.0, min(e, b) - max(s, a)) for a, b in cover)
            if length > 0 and covered / length >= min_fraction:
                reasons.append(reason)
        out.append(";".join(reasons))
    return out


def label_intervals(intervals: Sequence[Interval], reason: str) -> List[LabelledInterval]:
    return [(float(a), float(b), reason) for a, b in intervals]


def read_sidecar_intervals(path: Union[str, Path]) -> List[LabelledInterval]:
    """Flagged intervals stored by the cleaning stage (``[]`` if the file is missing or
    unreadable; the cleaning log is optional input, never required)."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    out: List[LabelledInterval] = []
    for item in data.get("interference_intervals_s", []) or []:
        try:
            out.append((float(item[0]), float(item[1]), str(item[2])))
        except (IndexError, TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------- #
# Speech-like detector (needs numpy and scipy)
# --------------------------------------------------------------------------- #
def detect_speech_like(x: Any, fs: float, ic: InterferenceConfig) -> List[Interval]:
    """Intervals (seconds) where the signal looks like voiced speech.

    Per 32 ms frame (50 % overlap), on the 70-600 Hz band: the normalised autocorrelation
    peak between the lags of 400 Hz and 75 Hz (``periodicity``), and the log energy. A frame is
    speech-like when its periodicity is high in absolute terms AND clearly above the usual
    periodicity of this recording (robust z-score), AND louder than usual. Because the
    reference is the recording's own median, stationary periodic hum (present in every frame)
    is not flagged. Runs are bridged over short gaps, short blips are dropped and the rest is
    widened by a margin.
    """
    import numpy as np
    from scipy import signal as sps

    if not ic.enabled or not ic.detect_speech:
        return []
    x = np.asarray(x, dtype=np.float64)
    frame = int(round(ic.frame_s * fs))
    hop = max(1, frame // 2)
    hi = min(ic.f_high_hz, 0.45 * fs)
    if frame < 16 or x.size < 8 * frame or ic.f_low_hz >= hi:
        return []
    sos = sps.butter(4, [ic.f_low_hz, hi], btype="band", fs=fs, output="sos")
    xb = (sps.sosfiltfilt(sos, x - x.mean()) if x.size > 64 * 3
          else sps.sosfilt(sos, x - x.mean()))

    n = 1 + (xb.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = xb[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    energy = np.mean(fr ** 2, axis=1)

    nfft = 2 * frame                                   # zero padding: linear, not circular
    spec = np.fft.rfft(fr, nfft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, nfft, axis=1)[:, :frame]
    lags = np.arange(frame)
    # unbiased normalised autocorrelation: about 1.0 for a perfectly periodic frame
    norm = ac / np.maximum(ac[:, :1], 1e-30) * (frame / np.maximum(frame - lags, 1))[None, :]
    lag_lo = max(1, int(np.floor(fs / ic.pitch_max_hz)))
    lag_hi = min(int(np.ceil(fs / ic.pitch_min_hz)), frame // 2)
    if lag_hi <= lag_lo + 1:
        return []
    periodicity = np.clip(norm[:, lag_lo:lag_hi + 1].max(axis=1), -1.0, 1.5)

    def robust_z(v: Any, floor: float) -> Any:
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        return (v - med) / max(float(mad), floor)

    z_p = robust_z(periodicity, 0.05)
    z_e = robust_z(np.log10(energy + 1e-30), 0.05)
    flag = (periodicity >= ic.min_periodicity) & (z_p >= ic.z_periodicity) & (z_e >= ic.z_energy)
    if not flag.any():
        return []

    # runs of flagged frames: (start_s, end_s, number_of_flagged_frames)
    raw: List[Tuple[float, float, int]] = []
    first: Optional[int] = None
    for i, f in enumerate(list(flag) + [False]):
        if f and first is None:
            first = i
        elif not f and first is not None:
            raw.append((first * hop / fs, ((i - 1) * hop + frame) / fs, i - first))
            first = None
    # bridge short gaps (syllables), but count only the frames that were really flagged, so
    # two stray blips close together cannot add up to an "event"
    merged: List[Tuple[float, float, int]] = []
    for a, b, k in raw:
        if merged and a - merged[-1][1] <= ic.bridge_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b), merged[-1][2] + k)
        else:
            merged.append((a, b, k))
    min_frames = max(1, int(np.ceil((ic.min_event_s - ic.frame_s) / (hop / fs))) + 1)
    kept = [(a, b) for a, b, k in merged if k >= min_frames]
    return dilate_intervals(kept, ic.margin_s, 0.0, x.size / fs)
