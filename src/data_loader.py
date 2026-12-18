"""Audio and metadata loading with quality inspection.

Purpose
-------
* Read recordings (WAV, also FLAC/AIFF/OGG via libsndfile) exactly as stored.
  The sampling rate is ALWAYS taken from the file itself.
* Select a channel (or average channels) from mono / multichannel files.
* Detect empty, corrupted, clipped, DC-offset, silent and non-finite files.
* Read and validate ``data/metadata.csv`` (one row per welding experiment).

Inputs / outputs
----------------
``load_audio(path, channel)``          -> :class:`AudioRecording`
``inspect_recording(rec, cfg)``        -> dict of quality metrics + issues
``inspect_dataset(meta, cfg)``         -> DataFrame, one row per recording
``load_metadata(path)``                -> validated DataFrame
``validate_metadata(meta, ...)``       -> list of :class:`MetadataIssue`

Metadata schema (``data/metadata.csv``)
---------------------------------------
Required: ``experiment_id``, ``filename``
Optional: ``group_id`` (independent unit for splits, e.g. one experiment with many
recordings; blank => the recording itself), ``labels`` (``;``-separated, empty => unlabelled), ``label_source``,
``laser_power_w``, ``weld_speed_mm_s``, ``material``, ``shield_gas``,
``focus_position_mm``, ``sample_rate_hz`` (informational, cross-checked),
``channel``, ``weld_start_s``, ``weld_end_s``, ``noise_ref_start_s``,
``noise_ref_end_s``, ``defect_onset_s``, ``defect_end_s``, ``is_synthetic``,
``notes``.

``labels`` is a ``;``-separated list so several defects in one weld can be
represented (future multi-label classification). Single-label training is a
policy applied later (see ``training_common.resolve_single_label``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import soundfile as sf

from .interference import parse_intervals
from .config import (
    LABEL_SEPARATOR,
    UNLABELLED,
    Config,
    LoadConfig,
    default_config,
)

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".ogg"}

REQUIRED_METADATA_COLUMNS = ["experiment_id", "filename"]
OPTIONAL_METADATA_COLUMNS = [
    "group_id", "labels", "label_source", "laser_power_w", "weld_speed_mm_s", "material",
    "shield_gas", "focus_position_mm", "sample_rate_hz", "channel",
    "weld_start_s", "weld_end_s", "noise_ref_start_s", "noise_ref_end_s",
    "defect_onset_s", "defect_end_s", "exclude_intervals_s", "amplitude_scale",
    "is_synthetic", "notes",
]
NUMERIC_METADATA_COLUMNS = [
    "laser_power_w", "weld_speed_mm_s", "focus_position_mm", "sample_rate_hz",
    "weld_start_s", "weld_end_s", "noise_ref_start_s", "noise_ref_end_s",
    "defect_onset_s", "defect_end_s", "amplitude_scale",
]


class AudioLoadError(Exception):
    """Raised when a recording is missing, empty or unreadable."""


# --------------------------------------------------------------------------- #
# Audio recording container
# --------------------------------------------------------------------------- #
@dataclass
class AudioRecording:
    """A single-channel signal plus everything known about its origin."""

    samples: np.ndarray                 # float64, shape (n,), channel-selected
    sample_rate: float                  # Hz, READ FROM THE FILE
    path: Optional[Path] = None
    n_channels: int = 1
    channel: Union[int, str] = 0
    subtype: str = ""                   # e.g. PCM_16, FLOAT
    file_format: str = ""
    file_metadata: Dict[str, str] = field(default_factory=dict)
    all_channels: Optional[np.ndarray] = None   # (n, ch) when multichannel

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate if self.sample_rate else 0.0

    @property
    def nyquist_hz(self) -> float:
        return 0.5 * self.sample_rate

    def time_axis(self) -> np.ndarray:
        return np.arange(self.n_samples) / self.sample_rate

    def with_samples(self, samples: np.ndarray) -> "AudioRecording":
        """Copy with replaced samples (same rate and provenance)."""
        return AudioRecording(
            samples=np.asarray(samples, dtype=np.float64),
            sample_rate=self.sample_rate, path=self.path,
            n_channels=self.n_channels, channel=self.channel,
            subtype=self.subtype, file_format=self.file_format,
            file_metadata=dict(self.file_metadata),
        )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def select_channel(data: np.ndarray, channel: Union[int, str]) -> np.ndarray:
    """Pick one channel from ``data`` of shape (n,) or (n, channels)."""
    if data.ndim == 1:
        if channel not in (0, "mean"):
            raise AudioLoadError(
                f"Channel {channel!r} requested but the file is mono")
        return data
    n_ch = data.shape[1]
    if isinstance(channel, str):
        if channel == "mean":
            return data.mean(axis=1)
        raise AudioLoadError(f"Unknown channel selector {channel!r}")
    idx = int(channel)
    if not 0 <= idx < n_ch:
        raise AudioLoadError(
            f"Channel {idx} requested but the file has {n_ch} channel(s)")
    return data[:, idx]


def load_audio(path: Union[str, Path],
               channel: Union[int, str] = 0,
               keep_all_channels: bool = False) -> AudioRecording:
    """Load an audio file.

    The sampling rate is read from the file header; it is never assumed.

    Raises
    ------
    AudioLoadError
        File missing, unreadable/corrupt, zero-length, or channel invalid.
    """
    path = Path(path)
    if not path.exists():
        raise AudioLoadError(f"File not found: {path}")
    if path.stat().st_size == 0:
        raise AudioLoadError(f"File is empty (0 bytes): {path}")
    try:
        info = sf.info(str(path))
        data, sr = sf.read(str(path), dtype="float64", always_2d=False)
        try:
            with sf.SoundFile(str(path)) as f:
                tags = {k: v for k, v in f.copy_metadata().items() if v}
        except Exception:  # metadata is optional
            tags = {}
    except Exception as exc:  # libsndfile raises several exception types
        raise AudioLoadError(f"Cannot read {path.name}: {exc}") from exc

    if data.size == 0 or info.frames == 0:
        raise AudioLoadError(f"File contains no audio frames: {path.name}")
    if not sr or sr <= 0:
        raise AudioLoadError(f"Invalid sampling rate in {path.name}: {sr}")

    samples = select_channel(data, channel)
    return AudioRecording(
        samples=np.ascontiguousarray(samples, dtype=np.float64),
        sample_rate=float(sr), path=path, n_channels=int(info.channels),
        channel=channel, subtype=info.subtype or "",
        file_format=info.format or "", file_metadata=tags,
        all_channels=(data if keep_all_channels and data.ndim == 2 else None),
    )


def save_audio(path: Union[str, Path], samples: np.ndarray,
               sample_rate: float, subtype: str = "FLOAT") -> Path:
    """Write a mono signal. FLOAT subtype avoids clipping/quantisation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Refusing to write non-finite samples")
    sf.write(str(path), x, int(round(sample_rate)), subtype=subtype)
    return path


# --------------------------------------------------------------------------- #
# Quality inspection
# --------------------------------------------------------------------------- #
def inspect_recording(rec: AudioRecording,
                      cfg: Optional[Config] = None,
                      expected_sample_rate_hz: Optional[float] = None
                      ) -> Dict[str, Any]:
    """Return quality metrics and a list of human-readable ``issues``.

    Clipping uses two criteria: samples at/above ``clip_threshold`` of full
    scale (1.0), and a flat-top heuristic (the global extreme value repeated
    in consecutive samples). For FLOAT files full scale is not defined by the
    format, so both are heuristics; treat them as warnings, not proof.
    """
    cfg = cfg or default_config()
    lc: LoadConfig = cfg.load
    x = rec.samples
    issues: List[str] = []

    n_bad = int(np.size(x) - np.count_nonzero(np.isfinite(x)))
    finite = x[np.isfinite(x)]
    if n_bad:
        issues.append(f"{n_bad} non-finite sample(s) (NaN/Inf)")
    if finite.size == 0:
        return {"duration_s": rec.duration_s, "sample_rate_hz": rec.sample_rate,
                "n_samples": rec.n_samples, "n_nonfinite": n_bad,
                "usable": False, "issues": ["no finite samples"]}

    peak = float(np.max(np.abs(finite)))
    rms = float(np.sqrt(np.mean(finite ** 2)))
    mean = float(np.mean(finite))
    dc_fraction = abs(mean) / peak if peak > 0 else 0.0

    clip_frac = float(np.mean(np.abs(finite) >= lc.clip_threshold))
    flat_top = _flat_top_samples(finite, lc.flat_top_run_length)
    flat_frac = flat_top / finite.size

    duration = rec.duration_s
    if duration < lc.min_duration_s:
        issues.append(f"duration {duration:.3f}s < min {lc.min_duration_s}s")
    if rms < lc.silent_rms_threshold or peak == 0:
        issues.append("signal is silent (RMS ~ 0)")
    if clip_frac > lc.clip_fraction_warn:
        issues.append(f"clipping: {clip_frac:.4%} of samples at full scale")
    if flat_frac > lc.clip_fraction_warn:
        issues.append(f"possible clipping: {flat_frac:.4%} samples in flat-top runs")
    if abs(peak - 1.0) < 1e-6 and lc.amplitude_scale == "none":
        issues.append("peak is exactly 1.0: the file is probably peak-normalised, so absolute "
                      "level is lost unless a scale factor is applied (load.amplitude_scale)")
    if dc_fraction > lc.dc_offset_warn_fraction and peak > 0:
        issues.append(f"DC offset {mean:.3g} ({dc_fraction:.1%} of peak)")
    exp = expected_sample_rate_hz or lc.expected_sample_rate_hz
    if exp and abs(rec.sample_rate - exp) > 0.5:
        issues.append(
            f"sample rate {rec.sample_rate:g} Hz differs from expected {exp:g} Hz")
    apollo_max = cfg.hardware.apollo_max_sample_rate_hz
    if apollo_max and rec.sample_rate > apollo_max * 1.0001:
        issues.append(
            f"sample rate {rec.sample_rate:g} Hz exceeds the stated Apollo "
            f"maximum {apollo_max:g} Hz (check the export/resampling)")

    bandwidth = cfg.hardware.effective_bandwidth_hz(rec.sample_rate)
    return {
        "duration_s": float(duration),
        "sample_rate_hz": float(rec.sample_rate),
        "nyquist_hz": float(rec.nyquist_hz),
        "effective_bandwidth_hz": float(bandwidth),
        "n_samples": int(rec.n_samples),
        "n_channels_in_file": int(rec.n_channels),
        "channel_used": str(rec.channel),
        "subtype": rec.subtype,
        "format": rec.file_format,
        "peak": peak,
        "rms": rms,
        "dc_offset": mean,
        "dc_offset_fraction_of_peak": float(dc_fraction),
        "clipped_fraction": clip_frac,
        "flat_top_fraction": float(flat_frac),
        "n_nonfinite": n_bad,
        "usable": bool(n_bad == 0 and rms >= lc.silent_rms_threshold
                       and duration >= lc.min_duration_s),
        "issues": issues,
    }


def _flat_top_samples(x: np.ndarray, run_length: int) -> int:
    """Count samples belonging to runs of the global max/min value."""
    if x.size < run_length or run_length < 2:
        return 0
    total = 0
    for extreme in (float(np.max(x)), float(np.min(x))):
        if extreme == 0:
            continue
        hit = (x == extreme).astype(np.int8)
        # run lengths of consecutive ones
        padded = np.concatenate(([0], hit, [0]))
        d = np.diff(padded)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        runs = ends - starts
        total += int(runs[runs >= run_length].sum())
    return total


def inspect_file(path: Union[str, Path], cfg: Optional[Config] = None,
                 channel: Union[int, str, None] = None) -> Dict[str, Any]:
    """Inspect a file; load failures are reported, not raised."""
    cfg = cfg or default_config()
    path = Path(path)
    ch = cfg.load.channel if channel is None else channel
    try:
        rec = load_audio(path, ch)
    except AudioLoadError as exc:
        return {"filename": path.name, "usable": False, "issues": [str(exc)]}
    out = inspect_recording(rec, cfg)
    out["filename"] = path.name
    return out


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
@dataclass
class MetadataIssue:
    level: str          # "error" | "warning"
    experiment_id: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level.upper()}] {self.experiment_id}: {self.message}"


def parse_labels(cell: Any) -> List[str]:
    """Parse a ``labels`` cell into a list. Empty/NaN => ``[]`` (unlabelled)."""
    if cell is None or (isinstance(cell, float) and math.isnan(cell)):
        return []
    text = str(cell).strip()
    if not text or text.lower() in {UNLABELLED, "nan", "none", "unknown", "?"}:
        return []
    parts = [p.strip().lower().replace(" ", "_") for p in text.split(LABEL_SEPARATOR)]
    seen: List[str] = []
    for p in parts:
        if p and p not in seen:
            seen.append(p)
    return seen


def format_labels(labels: Iterable[str]) -> str:
    return LABEL_SEPARATOR.join(labels)


def load_metadata(path: Union[str, Path]) -> pd.DataFrame:
    """Read metadata.csv and normalise dtypes.

    Raises ``FileNotFoundError`` / ``ValueError`` for a missing file or
    missing required columns. Content problems are reported separately by
    :func:`validate_metadata`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"metadata file not found: {path}")
    df = pd.read_csv(path, dtype={"experiment_id": str, "filename": str})
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"metadata.csv is missing required column(s): {missing}")
    for col in OPTIONAL_METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan if col in NUMERIC_METADATA_COLUMNS else ""
    for col in NUMERIC_METADATA_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["experiment_id"] = df["experiment_id"].astype(str).str.strip()
    # group_id = the independent unit used for train/test splits (e.g. one experiment with
    # many recordings). Blank means "this recording is its own group".
    df["group_id"] = df["group_id"].fillna("").astype(str).str.strip()
    df["group_id"] = df["group_id"].where(df["group_id"] != "", df["experiment_id"])
    df["labels"] = df["labels"].fillna("").astype(str)
    df["is_synthetic"] = (df["is_synthetic"].astype(str).str.strip().str.lower()
                          .isin({"1", "true", "yes", "y", "t"}))
    for col in ("label_source", "material", "shield_gas", "notes", "channel",
                "exclude_intervals_s"):
        df[col] = df[col].fillna("").astype(str)
    return df


def save_metadata(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def validate_metadata(meta: pd.DataFrame,
                      cfg: Optional[Config] = None,
                      audio_dir: Optional[Union[str, Path]] = None,
                      check_files: bool = True) -> List[MetadataIssue]:
    """Check metadata consistency; never raises for content problems.

    Checks: duplicate IDs, missing files, unknown labels, contradictory
    labels, unlabelled rows, labels without ``label_source``, interval
    consistency, and sample-rate mismatch vs. the actual file.
    """
    cfg = cfg or default_config()
    audio_dir = Path(audio_dir) if audio_dir else cfg.paths.raw
    issues: List[MetadataIssue] = []
    known = set(cfg.labels)

    dup = meta["experiment_id"][meta["experiment_id"].duplicated()].unique()
    for eid in dup:
        issues.append(MetadataIssue("error", eid, "duplicate experiment_id"))

    if "group_id" in meta:
        mixed = meta.groupby("group_id")["labels"].nunique()
        for gid in mixed.index[mixed > 1]:
            issues.append(MetadataIssue(
                "warning", str(gid), "recordings of this group_id carry different labels; "
                "a group is split as one unit, so check the labels or the group_id"))

    for _, row in meta.iterrows():
        eid = str(row["experiment_id"])
        if not eid or eid.lower() == "nan":
            issues.append(MetadataIssue("error", "<blank>", "empty experiment_id"))
            continue
        labels = parse_labels(row.get("labels"))
        unknown = [lab for lab in labels if lab not in known]
        if unknown:
            issues.append(MetadataIssue(
                "error", eid, f"unknown label(s) {unknown}; configured: {sorted(known)}"))
        if "normal" in labels and len(labels) > 1:
            issues.append(MetadataIssue(
                "error", eid, "label 'normal' combined with other labels"))
        if not labels:
            issues.append(MetadataIssue(
                "warning", eid, "unlabelled (usable for anomaly detection only)"))
        elif not str(row.get("label_source", "")).strip():
            issues.append(MetadataIssue(
                "warning", eid,
                "labelled but label_source (inspection method) is empty"))

        ws, we = row.get("weld_start_s"), row.get("weld_end_s")
        if pd.notna(ws) and pd.notna(we) and we <= ws:
            issues.append(MetadataIssue("error", eid, "weld_end_s <= weld_start_s"))
        ns, ne = row.get("noise_ref_start_s"), row.get("noise_ref_end_s")
        if pd.notna(ns) and pd.notna(ne) and ne <= ns:
            issues.append(MetadataIssue("error", eid, "noise_ref_end_s <= noise_ref_start_s"))
        ds, de = row.get("defect_onset_s"), row.get("defect_end_s")
        if pd.notna(ds) and pd.notna(de) and de < ds:
            issues.append(MetadataIssue("error", eid, "defect_end_s < defect_onset_s"))
        excl: List[Any] = []
        try:
            excl = parse_intervals(row.get("exclude_intervals_s"))
        except ValueError as exc:
            issues.append(MetadataIssue("error", eid, f"exclude_intervals_s: {exc}"))
        if cfg.load.amplitude_scale == "from_metadata":
            try:
                amplitude_scale_for_row(row, cfg)
            except ValueError as exc:
                issues.append(MetadataIssue("error", eid, str(exc)))
        if pd.notna(ds) and not any(lab in cfg.labels and lab != "normal" for lab in labels):
            issues.append(MetadataIssue(
                "warning", eid, "defect_onset_s given but no defect label"))

        if check_files:
            fpath = audio_dir / str(row["filename"])
            if not fpath.exists():
                issues.append(MetadataIssue("error", eid, f"file not found: {fpath}"))
                continue
            try:
                info = sf.info(str(fpath))
            except Exception as exc:
                issues.append(MetadataIssue("error", eid, f"unreadable file: {exc}"))
                continue
            declared = row.get("sample_rate_hz")
            if pd.notna(declared) and abs(declared - info.samplerate) > 0.5:
                issues.append(MetadataIssue(
                    "error", eid,
                    f"metadata sample_rate_hz={declared:g} but file says "
                    f"{info.samplerate} Hz (the FILE value is used)"))
            dur = info.frames / info.samplerate if info.samplerate else 0.0
            for _a, _b in excl:
                if _b > dur + 1e-6:
                    issues.append(MetadataIssue(
                        "error", eid, f"exclude_intervals_s ends at {_b:g}s, beyond file "
                        f"duration {dur:.3f}s"))
            for col in ("weld_end_s", "noise_ref_end_s", "defect_onset_s"):
                v = row.get(col)
                if pd.notna(v) and v > dur + 1e-6:
                    issues.append(MetadataIssue(
                        "error", eid, f"{col}={v:g}s beyond file duration {dur:.3f}s"))
    return issues


def raise_on_errors(issues: Sequence[MetadataIssue]) -> None:
    errs = [i for i in issues if i.level == "error"]
    if errs:
        raise ValueError("metadata has errors:\n" + "\n".join(str(i) for i in errs))


def amplitude_scale_for_row(row: Union[pd.Series, Dict[str, Any]], cfg: Config
                            ) -> Optional[float]:
    """Factor to multiply the stored WAV values by, or ``None`` when no scaling is configured.

    Raises ``ValueError`` when ``load.amplitude_scale == "from_metadata"`` and the row has no
    positive, finite ``amplitude_scale``.
    """
    if cfg.load.amplitude_scale != "from_metadata":
        return None
    v = row.get("amplitude_scale") if hasattr(row, "get") else None
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        f = float("nan")
    if not (math.isfinite(f) and f > 0):
        raise ValueError(f"amplitude_scale is required (load.amplitude_scale='from_metadata') "
                         f"but is {v!r}")
    return f


def recording_path(row: Union[pd.Series, Dict[str, Any]], cfg: Config,
                   source: str = "raw") -> Path:
    """Resolve the audio path of a metadata row for raw/cleaned data."""
    base = cfg.paths.raw if source == "raw" else cfg.paths.cleaned
    fname = str(row["filename"])
    if source == "cleaned":
        fname = str(Path(fname).with_suffix(".wav"))
    return base / fname


def channel_for_row(row: Union[pd.Series, Dict[str, Any]], cfg: Config
                    ) -> Union[int, str]:
    """Per-file channel override from metadata, else the global setting."""
    raw = str(row.get("channel", "")).strip() if hasattr(row, "get") else ""
    if raw and raw.lower() != "nan":
        return "mean" if raw == "mean" else int(float(raw))
    return cfg.load.channel


def load_experiment(row: Union[pd.Series, Dict[str, Any]], cfg: Config,
                    source: str = "raw") -> AudioRecording:
    """Load the audio of one metadata row."""
    return load_audio(recording_path(row, cfg, source),
                      channel_for_row(row, cfg) if source == "raw" else 0)


def inspect_dataset(meta: pd.DataFrame, cfg: Optional[Config] = None
                    ) -> pd.DataFrame:
    """Quality-inspect every recording in ``meta``; returns one row each."""
    cfg = cfg or default_config()
    rows = []
    for _, r in meta.iterrows():
        res = inspect_file(recording_path(r, cfg, "raw"), cfg,
                           channel_for_row(r, cfg))
        res["experiment_id"] = r["experiment_id"]
        res["issues"] = " | ".join(res.get("issues", []))
        rows.append(res)
    df = pd.DataFrame(rows)
    first = ["experiment_id", "filename"]
    return df[first + [c for c in df.columns if c not in first]]


def discover_recordings(directory: Union[str, Path]) -> List[Path]:
    """List audio files in a directory (non-recursive, sorted)."""
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)


def draft_metadata_from_directory(directory: Union[str, Path]) -> pd.DataFrame:
    """Create a *draft* metadata table from files. Labels stay EMPTY.

    Labels must be filled in by the user from inspection records.
    """
    rows = []
    for p in discover_recordings(directory):
        try:
            info = sf.info(str(p))
            sr = info.samplerate
        except Exception:
            sr = np.nan
        rows.append({"experiment_id": p.stem, "filename": p.name,
                     "labels": "", "label_source": "", "sample_rate_hz": sr})
    df = pd.DataFrame(rows, columns=["experiment_id", "filename", "labels",
                                     "label_source", "sample_rate_hz"])
    return df
