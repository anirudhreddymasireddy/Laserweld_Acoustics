"""Central configuration for the welding acoustic-analysis project.

Design rules
------------
* Every tunable number lives here (or in a YAML override) - none is buried in
  processing code.
* The sampling rate is NEVER configured here. It is always read from each
  recording. Hardware numbers below are only used for sanity checks and for
  deriving the usable analysis bandwidth.
* Defaults are deliberately conservative (e.g. no band-limiting filters are
  enabled by default) so that no useful welding signature is removed
  unless the user decides so.

Usage
-----
>>> from src.config import Config
>>> cfg = Config()                          # defaults
>>> cfg = Config.from_file("my_config.yaml")  # defaults overridden by YAML
>>> cfg.segmentation.window_s = 0.25        # programmatic override
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Label taxonomy
# --------------------------------------------------------------------------- #
# Labels must come from experiment records and INDEPENDENT weld inspection
# (e.g. metallography, X-ray/CT, visual inspection). They are never inferred
# from the sound itself.
NORMAL_LABEL = "normal"
UNLABELLED = "unlabelled"

DEFAULT_LABELS: List[str] = [
    "normal",               # Normal / successful weld
    "process_anomaly",      # Recorded process deviation, NOT a confirmed defect
    "out_of_focus",         # Deliberately set focus offset (process condition)
    "overline",             # Deliberately set "overline" condition (process condition)
    "porosity",
    "lack_of_fusion",
    "incomplete_penetration",
    "crack",
    "spatter",
    "burn_through",
    "other_defect",         # Other inspection-confirmed defect
]

# Labels defined by the process condition that was deliberately set and recorded in the
# experiment log, NOT by post-weld inspection. A model trained on them learns to recognise
# the condition; it does not by itself tell whether the weld is physically defective.
PROCESS_CONDITION_LABELS: List[str] = ["process_anomaly", "out_of_focus", "overline"]

# Labels that denote an inspection-confirmed defect (vs. normal / process note).
CONFIRMED_DEFECT_LABELS: List[str] = [
    "porosity", "lack_of_fusion", "incomplete_penetration",
    "crack", "spatter", "burn_through", "other_defect",
]

LABEL_SEPARATOR = ";"  # separator for multi-label cells in metadata.csv


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
@dataclass
class HardwareConfig:
    """Hardware description. Used for checks and bandwidth derivation only."""

    laser_system: str = "TRUMPF TruLaser Station 5005"
    # Nominal setting; the REAL value per weld must be stored in metadata.csv.
    nominal_laser_power_w: float = 500.0
    daq: str = "SINUS Apollo Box"
    # Highest sampling rate the acquisition hardware supports. The first real recordings use
    # 51 200 Hz, so no limit is assumed; set it once the hardware maximum is confirmed.
    apollo_max_sample_rate_hz: Optional[float] = None
    # UNVERIFIED: microphone datasheet bandwidth (~100 kHz was quoted). The
    # usable bandwidth is limited by the DAQ sample rate, not the microphone.
    microphone_bandwidth_hz: Optional[float] = None
    # Hard override of the highest frequency used in analysis (Hz).
    analysis_max_hz: Optional[float] = None
    # Fraction of Nyquist treated as trustworthy. The anti-aliasing filter
    # response of the Apollo Box is NOT known to this project; the guard
    # excludes the transition band conservatively. Set to 1.0 only if the
    # manufacturer confirms a flat response up to Nyquist.
    anti_alias_guard_fraction: float = 0.9

    def effective_bandwidth_hz(self, sample_rate_hz: float) -> float:
        """Highest frequency (Hz) that analysis may use for this recording."""
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        limits = [0.5 * sample_rate_hz * self.anti_alias_guard_fraction]
        if self.microphone_bandwidth_hz:
            limits.append(float(self.microphone_bandwidth_hz))
        if self.analysis_max_hz:
            limits.append(float(self.analysis_max_hz))
        return float(min(limits))


@dataclass
class LoadConfig:
    """Audio loading and quality-check options."""

    # int -> that channel; "mean" -> average of all channels.
    channel: Any = 0
    # Optional expectation: if set, a recording with a different rate is
    # flagged as an issue (the file's own rate is still what is used).
    expected_sample_rate_hz: Optional[float] = None
    min_duration_s: float = 0.5
    clip_threshold: float = 0.999          # fraction of full scale
    clip_fraction_warn: float = 1e-3       # warn if > 0.1 % of samples clipped
    flat_top_run_length: int = 3           # consecutive samples at the peak
    dc_offset_warn_fraction: float = 0.01  # |mean| / full scale
    silent_rms_threshold: float = 1e-6     # RMS below this -> "silent"
    # "none": use the WAV values as stored. "from_metadata": multiply every recording by its
    # ``amplitude_scale`` (metadata column) before cleaning, to undo a per-file normalisation
    # at export. Only switch this on once the meaning of the factor is confirmed.
    amplitude_scale: str = "none"


@dataclass
class PreprocessConfig:
    """Dataset-level preprocessing."""

    # None -> keep each file's own rate. Otherwise resample (polyphase,
    # anti-aliased) to this rate so every recording shares one bandwidth.
    target_sample_rate_hz: Optional[float] = None
    # Features and CNN inputs depend on the sampling rate; mixing rates in one
    # experiment is refused unless this is False.
    require_uniform_sample_rate: bool = True
    overwrite: bool = False             # re-clean files that already exist
    output_subtype: str = "FLOAT"       # avoids re-quantisation / clipping


@dataclass
class NoiseConfig:
    """Noise reduction. Every step is optional and individually configured.

    method: "none" | "spectral_gate" | "spectral_subtraction" | "wiener"
            | "noisereduce"
    The spectral methods need a noise-only reference. If none can be found,
    they are skipped and the reason is recorded.
    """

    enabled: bool = True
    dc_removal: bool = True
    highpass_hz: Optional[float] = None
    lowpass_hz: Optional[float] = None
    bandpass_hz: Optional[List[float]] = None   # [low, high]
    notch_hz: List[float] = field(default_factory=list)
    notch_q: float = 30.0
    # Only notch mains hum when it is actually detected in the recording.
    auto_notch: bool = False
    mains_candidates_hz: List[float] = field(default_factory=lambda: [50.0, 60.0])
    mains_harmonics: int = 3
    mains_min_prominence_db: float = 10.0
    filter_order: int = 4
    zero_phase: bool = True      # False -> causal filtering (real-time safe)

    method: str = "spectral_gate"
    # Noise reference
    noise_reference_min_s: float = 0.3
    noise_reference_margin_s: float = 0.05  # safety gap before weld onset
    # Also use the quiet stretch AFTER the weld as noise reference (machine noise is then
    # estimated from before and after the weld and applied to the whole recording).
    use_trailing_reference: bool = True
    # Warn when the machine noise before and after the weld differs by more than this
    # (median absolute difference of the two power spectra, dB): the profile is an average.
    reference_difference_warn_db: float = 6.0
    auto_noise_reference: bool = True
    auto_noise_frame_s: float = 0.05
    auto_noise_rms_ratio: float = 2.0       # leading frames <= ratio * floor
    auto_noise_min_contrast: float = 2.0    # active RMS / noise RMS required
    # STFT settings for the spectral methods
    nfft: int = 1024
    hop: int = 256
    # Spectral gate
    gate_n_std: float = 1.5
    gate_reduction_db: float = 12.0         # attenuation applied to gated bins
    gate_smooth_time: int = 3
    gate_smooth_freq: int = 3
    # Spectral subtraction / Wiener
    subtraction_alpha: float = 1.0          # over-subtraction factor
    subtraction_beta: float = 0.1           # spectral floor (fraction of noise)
    wiener_smoothing: float = 0.98          # decision-directed smoothing
    wiener_gain_floor: float = 0.1
    # noisereduce library
    noisereduce_prop_decrease: float = 0.8
    noisereduce_stationary: bool = True
    # Diagnostics: bands used to check that useful energy was retained
    report_retention_bands_hz: List[float] = field(
        default_factory=lambda: [0, 500, 1000, 2000, 4000, 8000, 12000, 16000, 22500]
    )


@dataclass
class InterferenceConfig:
    """Detection of voices and other events that are not the weld (see interference.py).
    Flagged stretches are excluded from noise references, training, evaluation and alarms;
    the audio itself is not altered."""

    enabled: bool = True
    detect_speech: bool = True
    # 64 ms: with 32 ms frames the narrow analysis band leaves noise so autocorrelated that
    # voices no longer stand out (seen on the first laptop run). Chosen with a pure-Python replica
    # of the detector: 7 test scenarios x 10 seeds, no misses, no false events.
    frame_s: float = 0.064
    # Analysis band: voice fundamentals and their lowest harmonics. Kept low on purpose: a steady
    # tone inside the band (e.g. at 1200 Hz) is periodic at every lag and would make welding
    # frames look as periodic as speech, hiding voices.
    f_low_hz: float = 70.0
    f_high_hz: float = 600.0
    pitch_min_hz: float = 75.0
    pitch_max_hz: float = 400.0
    min_periodicity: float = 0.5         # normalised autocorrelation peak (1.0 = perfectly periodic)
    z_periodicity: float = 4.0           # robust z-score against this recording's own frames
    z_energy: float = 1.0
    min_event_s: float = 0.15            # shorter blips are dropped
    bridge_gap_s: float = 0.25           # gaps between syllables are bridged
    margin_s: float = 0.1                # widen each event on both sides
    window_overlap_fraction: float = 0.1  # a window is excluded if this much of it is flagged
    exclude_flagged_windows: bool = True


@dataclass
class SegmentationConfig:
    window_s: float = 0.5
    overlap: float = 0.5          # fraction in [0, 1)
    # Only analyse windows inside the welding interval (if known / detected).
    weld_phase_only: bool = True
    # Windows whose centre lies within the weld interval are phase "weld".
    auto_detect_weld_interval: bool = True
    weld_detect_frame_s: float = 0.05
    weld_detect_rms_ratio: float = 3.0
    weld_detect_min_gap_s: float = 0.2      # shorter dropouts are bridged


@dataclass
class FeatureConfig:
    # "cleaned" -> data/cleaned/<id>.wav, "raw" -> data/raw
    source: str = "cleaned"
    welch_nperseg: int = 2048
    n_spectral_peaks: int = 3
    peak_min_prominence_db: float = 6.0
    rolloff_percent: float = 0.85
    # Band edges in Hz. None -> derived from the effective bandwidth.
    band_edges_hz: Optional[List[float]] = None
    default_band_edges_hz: List[float] = field(
        default_factory=lambda: [0, 500, 1000, 2000, 4000, 8000, 12000]
    )
    # STFT/cepstral
    n_fft: int = 1024
    hop_length: int = 256
    n_mfcc: int = 13
    n_mels: int = 40
    include_mfcc: bool = True
    include_lfcc: bool = True    # linear-frequency cepstral coefficients
    n_lfcc: int = 13
    n_linear_filters: int = 40
    # Wavelets
    wavelet: str = "db4"
    wavelet_level: int = 5
    include_wavelet_packet: bool = True
    wavelet_packet_level: int = 3
    # Transient counting inside a window
    transient_frame_s: float = 0.002
    transient_mad_k: float = 6.0
    # Temporal (causal, real-time compatible)
    moving_window_n: int = 5
    abnormal_z: float = 3.5            # robust z-score for "abnormal" windows
    abnormal_history_n: int = 200      # causal history used for the baseline
    coarse_spectrum_bins: int = 64     # bins for between-window spectral flux


@dataclass
class SpectrogramConfig:
    n_fft: int = 512
    hop_length: int = 128
    # Spectrogram dimensions fed to the 2D CNN. (freq_bins, time_frames).
    target_shape: List[int] = field(default_factory=lambda: [128, 128])
    db_floor: float = -120.0     # clip floor, dB re full scale^2
    f_max_hz: Optional[float] = None   # None -> effective bandwidth
    representation: str = "stft"       # "stft" (linear freq) or "mel"
    n_mels: int = 128
    save_images: bool = True
    max_images: int = 6


@dataclass
class SplitConfig:
    test_size: float = 0.25          # fraction of EXPERIMENTS (not windows)
    val_size: float = 0.2            # fraction of training experiments
    seed: int = 42
    # How to treat welds carrying several labels in single-label training.
    multilabel_policy: str = "exclude"   # "exclude" | "first"
    # Minimum numbers required before a supervised experiment is allowed.
    min_experiments_per_class: int = 4
    min_windows_per_class: int = 30
    min_classes: int = 2
    min_normal_experiments_for_anomaly: int = 6
    # Final models (train on everything, evaluate on a SEPARATE test set) need fewer groups,
    # because no groups are held out internally; below 2 the model knows one run series only.
    min_groups_final: int = 2
    cv_folds: int = 3
    # Refuse to train on a mix of synthetic and real recordings.
    allow_mixed_synthetic: bool = False
    # Training windows must be inside the welding phase.
    phase: str = "weld"


@dataclass
class FeatureSelectionConfig:
    variance_threshold: float = 1e-12
    # Optional univariate selection; fitted on training data only.
    k_best: Optional[int] = None


@dataclass
class DecisionTreeConfig:
    max_depth: Optional[int] = 5
    min_samples_split: int = 20
    min_samples_leaf: int = 10
    criterion: str = "gini"
    class_weight: Optional[str] = "balanced"


@dataclass
class RandomForestConfig:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 3
    max_features: str = "sqrt"
    class_weight: Optional[str] = "balanced"
    oob_score: bool = True
    tune: bool = True
    param_grid: Dict[str, List[Any]] = field(default_factory=lambda: {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [None, 10],
        "clf__min_samples_leaf": [1, 5],
    })
    n_jobs: int = 1


@dataclass
class XGBoostConfig:
    learning_rate: float = 0.1
    max_depth: int = 4
    n_estimators: int = 200
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    tune: bool = True
    param_grid: Dict[str, List[Any]] = field(default_factory=lambda: {
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [3, 5],
        "clf__n_estimators": [150, 300],
        "clf__subsample": [0.7, 1.0],
    })
    n_jobs: int = 1


@dataclass
class AnomalyConfig:
    n_estimators: int = 300
    max_samples: Any = "auto"
    contamination: str = "auto"
    # Threshold = this quantile of held-out NORMAL scores (-> target FPR).
    threshold_quantile: float = 0.99
    # Event logic
    min_consecutive_windows: int = 2
    max_gap_windows: int = 0
    seed: int = 42
    # Unlabelled recordings may contain defects; by default they are only
    # SCORED, never used to learn "normal".
    use_unlabelled_for_training: bool = False


@dataclass
class CNN1DConfig:
    # One entry per conv block.
    channels: List[int] = field(default_factory=lambda: [16, 32, 64, 64])
    kernel_sizes: List[int] = field(default_factory=lambda: [63, 31, 15, 7])
    pool_sizes: List[int] = field(default_factory=lambda: [8, 4, 4, 2])
    dense_units: List[int] = field(default_factory=lambda: [64])
    dropout: float = 0.3
    batch_norm: bool = True
    n_classes: Optional[int] = None    # None -> inferred from the data
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    seed: int = 42
    device: str = "auto"


@dataclass
class CNN2DConfig:
    channels: List[int] = field(default_factory=lambda: [16, 32, 64])
    kernel_size: int = 3
    pool_size: int = 2
    dense_units: List[int] = field(default_factory=lambda: [64])
    dropout: float = 0.3
    batch_norm: bool = True
    n_classes: Optional[int] = None
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    seed: int = 42
    device: str = "auto"


@dataclass
class ExplainConfig:
    permutation_repeats: int = 10
    shap_max_samples: int = 300
    shap_background: int = 100


@dataclass
class PathsConfig:
    root: Path = PROJECT_ROOT

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def cleaned(self) -> Path:
        return self.data / "cleaned"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def spectrograms(self) -> Path:
        return self.data / "spectrograms"

    @property
    def metadata_csv(self) -> Path:
        return self.data / "metadata.csv"

    @property
    def features_csv(self) -> Path:
        return self.processed / "features.csv"

    @property
    def windows_csv(self) -> Path:
        return self.processed / "windows.csv"

    @property
    def inspection_csv(self) -> Path:
        return self.processed / "recording_inspection.csv"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    def ensure(self) -> None:
        for p in (self.raw, self.cleaned, self.processed, self.spectrograms,
                  self.models, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    labels: List[str] = field(default_factory=lambda: list(DEFAULT_LABELS))
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    load: LoadConfig = field(default_factory=LoadConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    interference: InterferenceConfig = field(default_factory=InterferenceConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    spectrogram: SpectrogramConfig = field(default_factory=SpectrogramConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    decision_tree: DecisionTreeConfig = field(default_factory=DecisionTreeConfig)
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    cnn1d: CNN1DConfig = field(default_factory=CNN1DConfig)
    cnn2d: CNN2DConfig = field(default_factory=CNN2DConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["paths"] = {"root": str(self.paths.root)}
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        cfg = cls()
        _apply_overrides(cfg, data)
        return cfg

    @classmethod
    def from_file(cls, path: Optional[str | Path] = None) -> "Config":
        """Load defaults, overridden by a YAML/JSON file when given.

        (Not named ``load``: that is the name of the ``LoadConfig`` field.)
        """
        if path is None:
            return cls()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        text = path.read_text()
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            import yaml  # local import: only needed for YAML configs
            data = yaml.safe_load(text) or {}
        return cls.from_dict(data)

    def set(self, dotted: str, value: Any) -> None:
        """Set a nested value, e.g. ``cfg.set("segmentation.window_s", 0.25)``."""
        parts = dotted.split(".")
        obj: Any = self
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise KeyError(f"unknown config section {part!r} in {dotted!r}")
            obj = getattr(obj, part)
        if not hasattr(obj, parts[-1]):
            raise KeyError(f"unknown config key {parts[-1]!r} in {dotted!r}")
        setattr(obj, parts[-1], value)

    def validate(self) -> None:
        """Raise ValueError for settings that cannot work."""
        s = self.segmentation
        if s.window_s <= 0:
            raise ValueError("segmentation.window_s must be > 0")
        if not 0 <= s.overlap < 1:
            raise ValueError("segmentation.overlap must be in [0, 1)")
        if self.noise.method not in {
            "none", "spectral_gate", "spectral_subtraction", "wiener", "noisereduce"
        }:
            raise ValueError(f"Unknown noise.method: {self.noise.method!r}")
        if self.load.amplitude_scale not in {"none", "from_metadata"}:
            raise ValueError("load.amplitude_scale must be 'none' or 'from_metadata'")
        if self.features.source not in {"cleaned", "raw"}:
            raise ValueError("features.source must be 'cleaned' or 'raw'")
        if self.spectrogram.representation not in {"stft", "mel"}:
            raise ValueError("spectrogram.representation must be 'stft' or 'mel'")
        if self.split.multilabel_policy not in {"exclude", "first"}:
            raise ValueError("split.multilabel_policy must be 'exclude' or 'first'")
        if not 0 < self.split.test_size < 1:
            raise ValueError("split.test_size must be in (0, 1)")
        if not 0 < self.hardware.anti_alias_guard_fraction <= 1:
            raise ValueError("hardware.anti_alias_guard_fraction must be in (0, 1]")
        if (self.preprocess.target_sample_rate_hz is not None
                and self.preprocess.target_sample_rate_hz <= 0):
            raise ValueError("preprocess.target_sample_rate_hz must be > 0")
        if self.noise.bandpass_hz is not None and len(self.noise.bandpass_hz) != 2:
            raise ValueError("noise.bandpass_hz must be [low, high]")


def _apply_overrides(obj: Any, data: Dict[str, Any]) -> None:
    """Recursively copy `data` onto dataclass instance `obj` (strict keys)."""
    for key, value in data.items():
        if key == "root" and isinstance(obj, PathsConfig):
            obj.root = Path(value)
            continue
        if not hasattr(obj, key):
            raise KeyError(f"Unknown config key {key!r} for {type(obj).__name__}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _apply_overrides(current, value)
        else:
            setattr(obj, key, value)


def default_config() -> Config:
    """Convenience factory used across the code base."""
    return Config()
