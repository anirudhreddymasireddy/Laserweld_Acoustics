"""Dataset-level preprocessing: raw recordings -> cleaned recordings.

Purpose
-------
For each experiment in ``metadata.csv``:

1. load the raw file (never modified),
2. inspect quality (empty / corrupt / NaN / silent files are skipped and
   reported, not silently dropped),
3. optionally resample to a common rate (``preprocess.target_sample_rate_hz``),
4. run :func:`noise_reduction.reduce_noise` with the configured settings,
5. write the cleaned signal to ``data/cleaned/<name>.wav`` (float32) plus a
   ``<name>.processing.json`` side-car describing exactly what was done,
6. append a row to ``data/processed/preprocessing_log.csv``.

Amplitude is deliberately NOT normalised per recording: absolute level may
carry process information, and per-file scaling would hide gain differences.
Feature/CNN input scaling is fitted on training data only (see
``training_common``).

CLI
---
python -m src.preprocessing [--root PATH] [--config FILE] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import signal as sps

from .config import Config, default_config
from .data_loader import (
    AudioLoadError,
    amplitude_scale_for_row,
    AudioRecording,
    channel_for_row,
    inspect_recording,
    load_audio,
    load_metadata,
    recording_path,
    save_audio,
    validate_metadata,
)
from .noise_reduction import NoiseReductionResult, reduce_noise
from .segmentation import resolve_weld_interval

logger = logging.getLogger(__name__)


def resample_signal(x: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Polyphase resampling with built-in anti-alias filtering.

    Downsampling cannot restore or invent information; upsampling does not
    create content above the original Nyquist frequency.
    """
    if abs(fs - target_fs) < 1e-6:
        return np.asarray(x, dtype=np.float64)
    ratio = Fraction(int(round(target_fs)), int(round(fs)))
    return sps.resample_poly(np.asarray(x, dtype=np.float64),
                             ratio.numerator, ratio.denominator)


def clean_recording(rec: AudioRecording, row: Optional[Dict[str, Any]],
                    cfg: Config) -> Dict[str, Any]:
    """Resample (optional) and noise-reduce one recording in memory.

    Returns a dict with ``original`` (after optional resampling), ``cleaned``,
    ``sample_rate``, ``result`` (:class:`NoiseReductionResult`) and
    ``resampled_from`` (Hz or None).
    """
    x, fs = rec.samples, rec.sample_rate
    resampled_from: Optional[float] = None
    target = cfg.preprocess.target_sample_rate_hz
    if target and abs(fs - target) > 1e-6:
        x = resample_signal(x, fs, target)
        resampled_from, fs = fs, float(target)
    wi = resolve_weld_interval(x, fs, row, cfg.segmentation)
    result: NoiseReductionResult = reduce_noise(
        x, fs, cfg.noise, row=row, signal_interval_s=(wi.start_s, wi.end_s),
        ic=cfg.interference)
    return {"original": x, "cleaned": result.samples, "sample_rate": fs,
            "result": result, "resampled_from": resampled_from, "weld_interval": wi}


def process_dataset(meta: pd.DataFrame, cfg: Optional[Config] = None,
                    overwrite: Optional[bool] = None, make_figures: bool = True,
                    max_figures: int = 6) -> pd.DataFrame:
    """Clean every experiment in ``meta``. Returns the processing log.

    Existing cleaned files are kept unless ``overwrite`` (or
    ``cfg.preprocess.overwrite``) is true.
    """
    cfg = cfg or default_config()
    cfg.paths.ensure()
    overwrite = cfg.preprocess.overwrite if overwrite is None else overwrite
    rows: List[Dict[str, Any]] = []
    n_fig = 0
    for _, r in meta.iterrows():
        eid = str(r["experiment_id"])
        rowd = r.to_dict()
        entry: Dict[str, Any] = {"experiment_id": eid, "filename": r["filename"]}
        out_path = recording_path(r, cfg, "cleaned")
        try:
            rec = load_audio(recording_path(r, cfg, "raw"), channel_for_row(r, cfg))
        except AudioLoadError as exc:
            entry.update(status="skipped", issues=str(exc))
            rows.append(entry)
            logger.warning("%s skipped: %s", eid, exc)
            continue
        insp = inspect_recording(rec, cfg)
        entry["issues"] = " | ".join(insp["issues"])
        if not insp["usable"]:
            entry.update(status="skipped")
            rows.append(entry)
            logger.warning("%s unusable: %s", eid, entry["issues"])
            continue
        try:
            scale = amplitude_scale_for_row(r, cfg)
        except ValueError as exc:
            entry.update(status="error", issues=f"{entry['issues']} | {exc}".strip(" |"))
            rows.append(entry)
            continue
        if out_path.exists() and not overwrite:
            if _stored_scale(out_path) == scale:
                entry.update(status="kept_existing", sample_rate_hz=_stored_rate(out_path))
                rows.append(entry)
                continue
            logger.info("%s: amplitude scaling changed since cleaning; re-cleaning", eid)
        if scale is not None:
            rec = rec.with_samples(rec.samples * scale)
        try:
            out = clean_recording(rec, rowd, cfg)
        except Exception as exc:    # report and continue with other files
            entry.update(status="error", issues=f"{entry['issues']} | {exc}".strip(" |"))
            rows.append(entry)
            logger.exception("%s failed", eid)
            continue
        res: NoiseReductionResult = out["result"]
        save_audio(out_path, out["cleaned"], out["sample_rate"], cfg.preprocess.output_subtype)
        side = res.to_dict()
        side.update({"experiment_id": eid, "raw_file": str(r["filename"]),
                     "raw_sample_rate_hz": rec.sample_rate,
                     "resampled_from_hz": out["resampled_from"],
                     "amplitude_scale_applied": scale,
                     "is_synthetic": bool(r.get("is_synthetic", False))})
        out_path.with_suffix(".processing.json").write_text(
            json.dumps(side, indent=2, default=str))
        entry.update(status="ok", sample_rate_hz=out["sample_rate"],
                     raw_sample_rate_hz=rec.sample_rate,
                     amplitude_scale_applied=scale,
                     processing=res.method_summary,
                     noise_reference=res.noise_reference_source,
                     noise_stretches=len(res.noise_intervals_s),
                     machine_noise_change_db=res.reference_difference_db,
                     voices_flagged=len(res.interference_intervals_s),
                     voices_flagged_s=round(sum(b - a for a, b, _ in
                                                res.interference_intervals_s), 3),
                     snr_db_before=res.snr_db_before, snr_db_after=res.snr_db_after,
                     description=res.description().replace("\n", " || "))
        rows.append(entry)
        if make_figures and n_fig < max_figures:
            from .visualization import plot_comparison, save_figure
            fig = plot_comparison(out["original"], out["cleaned"], out["sample_rate"], cfg,
                                  description=res.method_summary,
                                  noise_interval_s=res.noise_interval_s)
            save_figure(fig, cfg.paths.figures / f"cleaning_{eid}.png")
            n_fig += 1
    log = pd.DataFrame(rows)
    log.to_csv(cfg.paths.processed / "preprocessing_log.csv", index=False)
    return log


def _stored_scale(path: Path) -> Optional[float]:
    """Amplitude factor recorded when the cleaned file was written (``None`` if none, or if the
    log is missing, which is treated like "no scaling")."""
    side = path.with_suffix(".processing.json")
    try:
        v = json.loads(side.read_text()).get("amplitude_scale_applied")
    except (OSError, json.JSONDecodeError):
        return None
    return None if v is None else float(v)


def _stored_rate(path: Path) -> float:
    import soundfile as sf
    return float(sf.info(str(path)).samplerate)


def ensure_uniform_sample_rate(rates: Sequence[float], require: bool = True,
                               tol_hz: float = 0.5) -> float:
    """Return the single sampling rate of a dataset or raise ``ValueError``.

    Features and CNN input shapes depend on the sampling rate, so mixing
    rates would make columns mean different physical things.
    """
    r = np.asarray([x for x in rates if x and x > 0], dtype=float)
    if r.size == 0:
        raise ValueError("no sampling rates available")
    if np.ptp(r) <= tol_hz:
        return float(r[0])
    msg = f"recordings use different sampling rates: {sorted(set(np.round(r, 1)))}"
    if require:
        raise ValueError(msg + ". Set preprocess.target_sample_rate_hz to resample "
                         "everything to one rate, or process the groups separately.")
    logger.warning(msg)
    return float(np.median(r))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Clean raw welding recordings")
    ap.add_argument("--root", default=None, help="project root (default: this project)")
    ap.add_argument("--config", default=None, help="YAML/JSON config override")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    cfg = Config.from_file(args.config)
    if args.root:
        cfg.paths.root = Path(args.root)
    meta = load_metadata(cfg.paths.metadata_csv)
    for issue in validate_metadata(meta, cfg):
        print(issue)
    log = process_dataset(meta, cfg, overwrite=args.overwrite or None)
    print(log[["experiment_id", "status", "processing"]
              if "processing" in log else ["experiment_id", "status"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
